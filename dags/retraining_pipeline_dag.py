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

This DAG is the only production retraining path. The FastAPI app logs
inferences but does not train. This DAG checks the logged data volume, runs
GPU training on Modal, validates against a holdout set, uploads promoted
weights to Hugging Face, then dispatches GitHub Actions to deploy the exact
model revision.

TASK FLOW
---------
check_inference_count
        |
decide_retrain (branch)
    /            \\
sync_current_weights   skip_retrain
    |
run_training
    |
validate_new_model (branch)
    /                \\
promote_model      discard_model
    |                   |
dispatch_deployment     |
    \\_________  _______/
              done
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import mlflow
import requests
from airflow import DAG
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.operators.empty import EmptyOperator
from huggingface_hub import HfApi, hf_hub_download


PROJECT_ROOT = Path("/opt/airflow/project")
DATA_DIR = PROJECT_ROOT / "data" / "inferences"
HOLDOUT_DIR = PROJECT_ROOT / "data" / "holdout"
CURRENT_WEIGHTS = PROJECT_ROOT / "runs" / "retrain" / "current_hf_weights.pt"
RETRAIN_THRESHOLD = 500
WORK_DIR = PROJECT_ROOT / "runs" / "retrain"
HF_REPO_ID = os.environ.get("HF_REPO_ID", "Netsol-Interns/signo-signature-detection-model")
HF_MODEL_FILE = os.environ.get("HF_MODEL_FILE", "best_yolov9s.onnx")
HF_WEIGHTS_FILE = os.environ.get("HF_WEIGHTS_FILE", "best_yolov9s.pt")
DOCKERHUB_REPOSITORY = os.environ.get("DOCKERHUB_REPOSITORY", "signo/signature-detection-pipeline")
APP_IMAGE_TAG = os.environ.get("APP_IMAGE_TAG", "prod")
GITHUB_API_URL = "https://api.github.com"

default_args = {
    "owner": "signature-detection-team",
    "retries": 1,
}

dag = DAG(
    "signature_detection_retraining",
    default_args=default_args,
    description="Check for enough new inferences, retrain the finetuned model, validate, and promote.",
    schedule="0 */6 * * *",   # Every 6 hours (00:00, 06:00, 12:00, 18:00)
    start_date=datetime(2026, 7, 12),
    catchup=False,
    tags=["retraining", "signature-detection"],
)


def check_inference_count(**kwargs):
    """
    Count inferences on the shared Modal Volume (written by the serving app)
    by invoking modal_train.py in count mode.
    """
    cmd = [
        "modal", "run", str(PROJECT_ROOT / "scripts" / "modal_train.py"),
        "--mode", "count",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(PROJECT_ROOT))
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"Count script failed with exit code {result.returncode}")

    count_line = next(
        (line for line in result.stdout.splitlines() if line.startswith("INFERENCE_COUNT:")), None
    )
    if count_line is None:
        raise RuntimeError("Count script did not emit an INFERENCE_COUNT line.")
    count = int(count_line.removeprefix("INFERENCE_COUNT:"))
    kwargs["ti"].xcom_push(key="inference_count", value=count)
    print(f"Logged inferences on Volume: {count} (threshold: {RETRAIN_THRESHOLD})")


def decide_retrain(**kwargs):
    count = kwargs["ti"].xcom_pull(key="inference_count", task_ids="check_inference_count")
    return "skip_retrain" if count < RETRAIN_THRESHOLD else "sync_current_weights"


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is required for the CI/CD retraining pipeline.")
    return value


def _configure_mlflow() -> None:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    experiment = os.environ.get("MLFLOW_EXPERIMENT")
    username = os.environ.get("DAGSHUB_USERNAME")
    token = os.environ.get("DAGSHUB_TOKEN")
    if not tracking_uri or not experiment:
        print("MLflow promotion logging skipped: MLFLOW_TRACKING_URI/MLFLOW_EXPERIMENT not set.")
        return
    if username and token:
        os.environ["MLFLOW_TRACKING_USERNAME"] = username
        os.environ["MLFLOW_TRACKING_PASSWORD"] = token
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)


def sync_current_weights(**kwargs):
    token = _require_env("HF_TOKEN")
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_WEIGHTS_FILE,
        repo_type="model",
        revision=os.environ.get("SIGNO_MODEL_REVISION") or "main",
        token=token,
        local_dir=WORK_DIR,
    )
    source = Path(downloaded_path)
    if source != CURRENT_WEIGHTS:
        CURRENT_WEIGHTS.write_bytes(source.read_bytes())
    kwargs["ti"].xcom_push(key="current_weights_path", value=str(CURRENT_WEIGHTS))
    print(f"Synced current HF weights to {CURRENT_WEIGHTS}")


def run_training(**kwargs):
    cmd = [
        "modal", "run", str(PROJECT_ROOT / "scripts" / "modal_train.py"),
        "--data-dir", str(DATA_DIR),
        "--weights", str(CURRENT_WEIGHTS),
        "--no-skip-mlflow",
        "--data-on-volume",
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

    token = _require_env("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=HF_REPO_ID, repo_type="model", private=True, exist_ok=True)
    commit_message = f"Promote retrained model {training_result['run_id']}"

    api.upload_file(
        path_or_fileobj=str(new_pt),
        path_in_repo=HF_WEIGHTS_FILE,
        repo_id=HF_REPO_ID,
        repo_type="model",
        token=token,
        commit_message=commit_message,
    )
    commit_info = api.upload_file(
        path_or_fileobj=str(new_onnx),
        path_in_repo=HF_MODEL_FILE,
        repo_id=HF_REPO_ID,
        repo_type="model",
        token=token,
        commit_message=commit_message,
    )
    model_revision = commit_info.oid
    kwargs["ti"].xcom_push(key="model_revision", value=model_revision)

    _configure_mlflow()
    if os.environ.get("MLFLOW_TRACKING_URI") and os.environ.get("MLFLOW_EXPERIMENT"):
        with mlflow.start_run(run_name="hf-model-promotion"):
            mlflow.log_param("promotion_source_run_id", training_result["run_id"])
            mlflow.log_param("hf_repo_id", HF_REPO_ID)
            mlflow.log_param("hf_revision", model_revision)
            mlflow.log_metric("promoted_holdout_mAP50_95", training_result.get("holdout_mAP50_95") or 0.0)
            mlflow.log_metric("promoted_holdout_mAP50", training_result.get("holdout_mAP50") or 0.0)

    print(f"Uploaded promoted weights to {HF_REPO_ID} at revision {model_revision}")


def discard_model(**kwargs):
    training_result = kwargs["ti"].xcom_pull(key="training_result", task_ids="run_training")
    print(
        f"New model (run_id={training_result['run_id']}) did NOT beat the current baseline. "
        "Discarding -- currently deployed model remains unchanged."
    )


def flush_inferences(**kwargs):
    """
    Delete all inference images and labels from the Volume after training,
    so the next retraining cycle only sees fresh data.
    """
    cmd = [
        "modal", "run", str(PROJECT_ROOT / "scripts" / "modal_train.py"),
        "--mode", "flush",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(PROJECT_ROOT))
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"Flush script failed with exit code {result.returncode}")
    print("Flushed inference data from Volume.")

def dispatch_deployment(**kwargs):
    model_revision = kwargs["ti"].xcom_pull(key="model_revision", task_ids="promote_model")
    if not model_revision:
        raise RuntimeError("promote_model did not publish a model_revision.")

    repository = _require_env("GITHUB_REPOSITORY")
    token = _require_env("GITHUB_DISPATCH_TOKEN")
    url = f"{GITHUB_API_URL}/repos/{repository}/dispatches"
    payload = {
        "event_type": "model_promoted",
        "client_payload": {
            "image_tag": APP_IMAGE_TAG,
            "model_revision": model_revision,
            "hf_repo_id": HF_REPO_ID,
            "source": "airflow",
        },
    }
    response = requests.post(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        json=payload,
        timeout=30,
    )
    response.raise_for_status()
    print(f"Dispatched GitHub deployment for model revision {model_revision}")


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

sync_weights_task = PythonOperator(
    task_id="sync_current_weights",
    python_callable=sync_current_weights,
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

dispatch_task = PythonOperator(
    task_id="dispatch_deployment",
    python_callable=dispatch_deployment,
    dag=dag,
)

flush_task = PythonOperator(
    task_id="flush_inferences",
    python_callable=flush_inferences,
    trigger_rule="none_failed_min_one_success",
    dag=dag,
)

done_task = EmptyOperator(
    task_id="done",
    trigger_rule="none_failed_min_one_success",
    dag=dag,
)

check_task >> decide_task
decide_task >> skip_task >> done_task
decide_task >> sync_weights_task >> train_task >> validate_task
validate_task >> promote_task >> dispatch_task >> flush_task >> done_task
validate_task >> discard_task >> flush_task
