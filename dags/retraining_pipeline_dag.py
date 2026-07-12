from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.operators.empty import EmptyOperator

DATA_DIR = Path("data/inferences")
CURRENT_WEIGHTS = Path("models/best_yolov9s.pt")
CURRENT_ONNX = Path("models/best_yolov9s.onnx")
RETRAIN_THRESHOLD = 1000
TRAIN_SCRIPT = Path("scripts/train.py")
WORK_DIR = Path("runs/retrain")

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
    return "run_training" if count >= RETRAIN_THRESHOLD else "skip_retrain"


def run_training(**kwargs):
    """
    Calls scripts/train.py with --deploy false -- this DAG owns the promotion
    decision (see validate_new_model), not the training script itself.
    """
    cmd = [
        "python", str(TRAIN_SCRIPT),
        "--data-dir", str(DATA_DIR),
        "--weights", str(CURRENT_WEIGHTS),
        "--work-dir", str(WORK_DIR),
        "--deploy", "false",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"Training script failed with exit code {result.returncode}")

    result_line = next(
        (line for line in result.stdout.splitlines() if line.startswith("RESULT_JSON:")), None
    )
    if result_line is None:
        raise RuntimeError("Training script did not emit a RESULT_JSON line -- cannot proceed.")

    result_data = json.loads(result_line.removeprefix("RESULT_JSON:"))
    kwargs["ti"].xcom_push(key="training_result", value=result_data)
    print(f"Training complete: {result_data}")


def validate_new_model(**kwargs):
    
    training_result = kwargs["ti"].xcom_pull(key="training_result", task_ids="run_training")
    new_map = training_result["best_mAP50_95"]

    baseline_path = WORK_DIR / "baseline_mAP.json"
    if baseline_path.exists():
        baseline_map = json.loads(baseline_path.read_text())["best_mAP50_95"]
    else:
        # First run with no recorded baseline -- promote and record this as the new baseline.
        baseline_map = 0.0

    print(f"New model mAP50-95: {new_map:.4f} | Current baseline: {baseline_map:.4f}")

    if new_map > baseline_map:
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps({"best_mAP50_95": new_map}))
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
    ASSUMPTION: FastAPI will expose an endpoint to reload its in-memory ONNX
    session after a new model file is written to disk (see app/core/model.py,
    currently a TODO stub). Mocked until that endpoint exists.
    """
    
    print("[MOCKED] Would call FastAPI to reload the ONNX session with the newly promoted model.")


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