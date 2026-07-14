import mlflow
from mlflow.tracking import MlflowClient
import shutil
from pathlib import Path

src_client = MlflowClient(tracking_uri="sqlite:///mlflow_export/mlflow.db")
dst_client = MlflowClient(tracking_uri="sqlite:///mlflow_runs/mlflow.db")

src_exp = src_client.get_experiment_by_name("signature-detection-yolov9s")
dst_exp = dst_client.get_experiment_by_name(src_exp.name)
dst_exp_id = dst_exp.experiment_id if dst_exp else dst_client.create_experiment(src_exp.name)

runs = src_client.search_runs(experiment_ids=[src_exp.experiment_id])

for run in runs:
    new_run = dst_client.create_run(experiment_id=dst_exp_id, run_name=run.info.run_name)
    run_id = new_run.info.run_id

    for k, v in run.data.params.items():
        dst_client.log_param(run_id, k, v)
    for k, v in run.data.metrics.items():
        dst_client.log_metric(run_id, k, v)
    for k, v in run.data.tags.items():
        if not k.startswith("mlflow."):
            dst_client.set_tag(run_id, k, v)

    src_artifact_dir = f"mlflow_export/mlartifacts/{run.info.run_id}/artifacts"
    dst_artifact_dir = dst_client.get_run(run_id).info.artifact_uri.replace("file://", "")

    if Path(src_artifact_dir).exists():
        shutil.copytree(src_artifact_dir, dst_artifact_dir, dirs_exist_ok=True)
    else:
        print(f"WARNING: no artifacts found for run {run.info.run_id}, skipping copy")

    dst_client.set_terminated(run_id, status=run.info.status)