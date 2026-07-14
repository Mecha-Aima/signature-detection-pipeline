"""
dags/retraining_pipeline_dag.py

Airflow DAG for the signature detection retraining pipeline.

WHY THIS DAG EXISTS ALONGSIDE THE README'S BACKGROUND-THREAD DESIGN
----------------------------------------------------------------------
The README describes a REACTIVE retraining path: app/core/pipeline.py spawns
scripts/train.py in a background thread the moment 1000 inferences are logged,
and immediately swaps in whatever comes out. That's simple, but it means a
single bad retrain (e.g. a batch of mislabeled inferences) goes straight to
production with no check.

This DAG adds an ORCHESTRATED path on a schedule, with one deliberate
difference from the README's description: a VALIDATION GATE. The new model
is only promoted to production if it actually beats the currently deployed
model's metrics. This is a standard MLOps safety practice, and a design
choice worth flagging explicitly to your mentor -- it's not just a
translation of pipeline.py's TODO comments into Airflow, it changes the
promotion contract on purpose.

You can run the reactive background-thread path and this DAG side by side:
whichever a project prefers can be the primary path, with the other as a
fallback or disabled entirely.

TASK FLOW
---------
check_inference_count
        |
decide_retrain (branch)
    /            \\
prepare_dataset   skip_retrain
    |
run_training
    |
validate_new_model (branch)
    /                \\
promote_model      discard_model
    |                   |
notify_api_reload       |
    \\_________  _______/
              done
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import requests
from airflow import DAG
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.operators.empty import EmptyOperator


PROJECT_ROOT = Path("/opt/airflow/project")
DATA_DIR = PROJECT_ROOT / "data" / "inferences"
HOLDOUT_DIR = PROJECT_ROOT / "data" / "holdout"
CURRENT_WEIGHTS = PROJECT_ROOT / "models" / "best_yolov9s.pt"
CURRENT_ONNX = PROJECT_ROOT / "models" / "best_yolov9s.onnx"
RETRAIN_THRESHOLD = 1
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "train.py"
WORK_DIR = PROJECT_ROOT / "runs" / "retrain"
# "app" is the FastAPI service's hostname on the shared Docker network -- both
# docker-compose.yml (the app) and docker-compose-airflow.yaml (this DAG) live
# in the same project root with no project-name override, so Compose puts them
# on the same default network and this hostname resolves.
API_RELOAD_URL = "http://app:8000/api/v1/admin/reload-model"

default_args = {
    "owner": "signature-detection-team",
    "retries": 1,
}

dag = DAG(
    "signature_detection_retraining",
    default_args=default_args,
    description="Check for enough new inferences, retrain the finetuned model, validate, and promote.",
    schedule="@hourly",
    start_date=datetime(2026, 7, 12),
    catchup=False,
    tags=["retraining", "signature-detection"],
)


def check_inference_count(**kwargs):
    images_dir = DATA_DIR / "images"
    count = len(list(images_dir.glob("*"))) if images_dir.exists() else 0
    kwargs["ti"].xcom_push(key="inference_count", value=count)
    print(f"Logged inferences: {count} (threshold: {RETRAIN_THRESHOLD})")


def decide_retrain(**kwargs):
    count = kwargs["ti"].xcom_pull(key="inference_count", task_ids="check_inference_count")
    return "skip_retrain" if count < RETRAIN_THRESHOLD else "run_training"


def run_training(**kwargs):
    
    cmd = [
        "modal", "run", str(PROJECT_ROOT / "scripts" / "modal_train.py"),
        "--data-dir", str(DATA_DIR),
        "--weights", str(CURRENT_WEIGHTS),
        "--no-skip-mlflow",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(PROJECT_ROOT))
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"Training script failed with exit code {result.returncode}")

    # scripts/modal_train.py prints a RESULT_JSON: line as its last line of output --
    # this is the contract between the script and any caller (this DAG, or
    # a human running it manually).
    result_line = next(
        (line for line in result.stdout.splitlines() if line.startswith("RESULT_JSON:")), None
    )
    if result_line is None:
        raise RuntimeError("Training script did not emit a RESULT_JSON line -- cannot proceed.")

    result_data = json.loads(result_line.removeprefix("RESULT_JSON:"))
    kwargs["ti"].xcom_push(key="training_result", value=result_data)
    print(f"Training complete: {result_data}")


def validate_new_model(**kwargs):
    """
    Promotion gate: only deploy the new model if its holdout mAP50-95 beats
    the currently deployed model's holdout mAP50-95.

    Both models are evaluated on the same frozen 500-image holdout set
    (scripts/build_holdout.py, stored in the Modal Volume at /holdout/ and
    locally at data/holdout/). This makes the comparison apples-to-apples:
    neither model has seen these images during training.

    The baseline metrics in runs/retrain/baseline_mAP.json are the real
    numbers from the original baseline model evaluated on the same protocol.
    On every successful promotion, the promoted model's holdout metrics
    overwrite the baseline file, so the gate always compares against the
    currently deployed model -- not a stale one-time snapshot.

    Fallback: if holdout_mAP50_95 is absent from training_result (e.g. the
    holdout set hasn't been uploaded to the Volume yet), this falls back to
    best_mAP50_95 with a loud warning. Run scripts/build_holdout.py to fix.
    """
    training_result = kwargs["ti"].xcom_pull(key="training_result", task_ids="run_training")

    # Prefer holdout metric; fall back to training-split mAP if holdout wasn't available.
    new_map = training_result.get("holdout_mAP50_95")
    if new_map is None:
        print(
            "WARNING: holdout_mAP50_95 not found in training_result -- holdout set may not "
            "be uploaded to the Modal Volume. Falling back to best_mAP50_95 (training-split val). "
            "Run scripts/build_holdout.py to fix this."
        )
        new_map = training_result["best_mAP50_95"]
        using_holdout = False
    else:
        using_holdout = True

    baseline_path = WORK_DIR / "baseline_mAP.json"
    if baseline_path.exists():
        baseline_data = json.loads(baseline_path.read_text())
        # Support both old schema (best_mAP50_95) and new schema (mAP50_95).
        baseline_map = baseline_data.get("mAP50_95") or baseline_data.get("best_mAP50_95", 0.0)
    else:
        # First run with no recorded baseline -- promote and record this as the new baseline.
        baseline_map = 0.0

    eval_label = "holdout" if using_holdout else "training-split val (fallback)"
    print(f"New model mAP50-95 ({eval_label}): {new_map:.4f} | Current baseline: {baseline_map:.4f}")

    if new_map > baseline_map:
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        # Write new baseline with full holdout metrics so future comparisons use
        # the promoted model's actual holdout performance.
        new_baseline = {
            "mAP50_95": new_map,
            "mAP50": training_result.get("holdout_mAP50") or training_result.get("best_mAP50"),
        }
        baseline_path.write_text(json.dumps(new_baseline, indent=2))
        return "promote_model"
    return "discard_model"


def promote_model(**kwargs):
    training_result = kwargs["ti"].xcom_pull(key="training_result", task_ids="run_training")
    new_pt = Path(training_result["new_pt_path"])
    new_onnx = Path(training_result["new_onnx_path"])

    CURRENT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(new_pt, CURRENT_WEIGHTS)
    shutil.copy2(new_onnx, CURRENT_ONNX)
    print(f"Promoted new model to {CURRENT_ONNX} and {CURRENT_WEIGHTS}")


def discard_model(**kwargs):
    training_result = kwargs["ti"].xcom_pull(key="training_result", task_ids="run_training")
    print(
        f"New model (run_id={training_result['run_id']}) did NOT beat the current baseline. "
        "Discarding -- currently deployed model remains unchanged."
    )


def notify_api_reload(**kwargs):
    """
    Calls the FastAPI app's admin endpoint (app/api/endpoints.py::reload_model)
    to clear its cached YOLOv9Predictor and reload the ONNX session from the
    weights promote_model just wrote to disk.
    """
    response = requests.post(API_RELOAD_URL, timeout=30)
    response.raise_for_status()
    print(f"Reloaded model via {API_RELOAD_URL}: {response.json()}")


def skip_retrain(**kwargs):
    print("Not enough new inferences yet -- skipping this cycle.")


check_task = PythonOperator(
    task_id="check_inference_count",
    python_callable=check_inference_count,
    dag=dag,
)

decide_task = BranchPythonOperator(
    task_id="decide_retrain",
    python_callable=decide_retrain,
    dag=dag,
)

skip_task = PythonOperator(
    task_id="skip_retrain",
    python_callable=skip_retrain,
    dag=dag,
)

train_task = PythonOperator(
    task_id="run_training",
    python_callable=run_training,
    dag=dag,
)

validate_task = BranchPythonOperator(
    task_id="validate_new_model",
    python_callable=validate_new_model,
    dag=dag,
)

promote_task = PythonOperator(
    task_id="promote_model",
    python_callable=promote_model,
    dag=dag,
)

discard_task = PythonOperator(
    task_id="discard_model",
    python_callable=discard_model,
    dag=dag,
)

notify_task = PythonOperator(
    task_id="notify_api_reload",
    python_callable=notify_api_reload,
    dag=dag,
)

done_task = EmptyOperator(
    task_id="done",
    trigger_rule="none_failed_min_one_success",
    dag=dag,
)

check_task >> decide_task
decide_task >> skip_task >> done_task
decide_task >> train_task >> validate_task
validate_task >> promote_task >> notify_task >> done_task
validate_task >> discard_task >> done_task
