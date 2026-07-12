# Retraining Pipeline DAG — Setup Notes

## Files in this delivery
- `scripts/train.py` — drop-in replacement for the existing stub in your repo
- `dags/retraining_pipeline_dag.py` — new file, place in a `dags/` folder Airflow watches

## Local setup (standalone Airflow, no AWS/K8s)
```bash
pip install apache-airflow apache-airflow-providers-standard
export AIRFLOW_HOME=~/airflow
airflow standalone
```
Copy `retraining_pipeline_dag.py` into `$AIRFLOW_HOME/dags/`. It'll appear in the Airflow UI within ~30 seconds.

## Test the DAG without waiting for the schedule
```bash
airflow dags test signature_detection_retraining 2026-07-12
```

## What's real vs. what's still a placeholder

| Piece | Status |
|---|---|
| `check_inference_count`, `decide_retrain` (branch) | Real — counts actual files in `data/inferences/images` |
| `run_training` → calls `scripts/train.py` | Real — the training script itself is fully implemented |
| `validate_new_model` (promotion gate) | Real logic, but baseline comparison currently uses a local JSON file, not MLflow's model registry stage. Flagged as a follow-up in the code comments — querying the registry correctly needs a decision on how "production" models get tagged, which isn't defined yet in your repo. |
| `promote_model` | Real — copies files to the deployment paths |
| `notify_api_reload` | **Mocked** — depends on `app/core/model.py` and `app/api/endpoints.py`, both still TODO stubs in your repo. Swap the `print()` for the real `requests.post()` call once that endpoint exists. |

## Known open question to raise with your mentor/team
Your repo currently has **two different MLflow runs** with checkpoints of different sizes — only one has a `.pt` file saved, and it's not confirmed to correspond to the currently-deployed `best_yolov9s.onnx`. `scripts/train.py` now always writes `.pt` to a stable path going forward, but the very first run of this pipeline needs a human to confirm which existing checkpoint is the "real" current one before pointing `--weights` at it.