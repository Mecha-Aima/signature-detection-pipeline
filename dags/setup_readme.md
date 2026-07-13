# Signature Detection Pipeline — Full Setup Guide

This covers everything needed to get the model, FastAPI service, and Airflow
retraining pipeline running from a clean machine. Written so it can be
followed start to finish without prior context.

**Stack:** YOLOv9s (via LibreYOLO, MIT license) → FastAPI serving → MLflow
tracking → Apache Airflow retraining orchestration, all containerized with
Docker.

---

## 0. Prerequisites

- **Docker Desktop** installed and running (Airflow does not run natively on
  Windows — this is a hard requirement, not a preference)
- **Python 3.11+** installed locally (for running scripts/tests outside containers)
- **Git**

Check Docker is actually running before anything else:
```powershell
docker ps
```
Should return an empty table with headers, no error. If it errors with
`failed to connect to the docker API`, open Docker Desktop and wait for it
to fully start before continuing.

---

## 1. Clone the repo and install Python dependencies

```powershell
git clone <repo-url>
cd signature-detection-pipeline
pip install -r requirements.txt
```

`requirements.txt` should include (add if missing):
```
libreyolo>=1.3.0
mlflow>=2.11.0
scikit-learn>=1.4.0
onnx>=1.16.0
```

**Model licensing note:** this project uses `LibreYOLO` (MIT license), not
Ultralytics YOLO (AGPL-3.0) — this was a deliberate requirement change from
the team, so training code should never import `ultralytics`.

---

## 2. Resolve which checkpoint is the "real" current model

The repo may have multiple MLflow runs with different checkpoints saved.
Before training anything, confirm which `.pt` file actually corresponds to
the currently deployed `models/best_yolov9s.onnx`:

```powershell
Get-Item models\best_yolov9s.onnx | Select-Object Length
Get-ChildItem mlflow_runs\mlartifacts -Recurse -Filter best.onnx | Select-Object FullName, Length
```

Whichever `mlartifacts/<run_id>/.../best.onnx` has the **same byte size** as
the deployed one is the correct run. Copy that run's `best.pt` to the stable
path the training script expects:

```powershell
Copy-Item mlflow_runs\mlartifacts\<CORRECT_RUN_ID>\artifacts\weights\best.pt models\best_yolov9s.pt
```

**Known open item:** if that run has no saved `.pt` (only ONNX), this needs
a human decision — either re-derive it or accept the closest available
checkpoint. Flag this to the team rather than guessing.

---

## 3. Run the FastAPI service (model serving)

```powershell
docker compose up --build -d
```
Starts the API (port 8000) and its own MLflow server (port 5000).

Confirm it's healthy:
```powershell
curl http://localhost:8000/api/v1/health
```

---

## 4. Set up Apache Airflow (separate Docker setup, for retraining orchestration)

Airflow needs its **own** docker-compose setup, kept in a separate folder
from the project itself.

```powershell
mkdir C:\Users\A\Documents\airflow-setup
cd C:\Users\A\Documents\airflow-setup
curl -o docker-compose-airflow.yaml "https://airflow.apache.org/docs/apache-airflow/stable/docker-compose.yaml"
New-Item -ItemType Directory -Force -Path "dags", "logs", "plugins", "config"
"AIRFLOW_UID=50000" | Out-File -FilePath .env -Encoding ascii
```

### 4.1 Mount the actual project into the Airflow containers

Airflow's DAG calls `scripts/train.py`, which needs the real project files
(data, models, scripts) — not just the `dags/` folder. Edit
`docker-compose-airflow.yaml`, under `x-airflow-common` → `volumes:`, add:

```yaml
    - C:/Users/A/Documents/GithubNew/signature-detection-pipeline:/opt/airflow/project
```

### 4.2 Copy the DAG file into Airflow's dags folder

**Important:** there are two different `dags/` folders on disk — your
project's (`signature-detection-pipeline\dags\`, for git) and Airflow's own
(`airflow-setup\dags\`, the one Docker actually watches). They do not
auto-sync. Always copy from project → airflow-setup after any DAG edit:

```powershell
Copy-Item "C:\Users\A\Documents\GithubNew\signature-detection-pipeline\dags\retraining_pipeline_dag.py" -Destination ".\dags\" -Force
```

### 4.3 Initialize and start Airflow

```powershell
docker compose -f docker-compose-airflow.yaml up airflow-init
docker compose -f docker-compose-airflow.yaml up -d
```
Wait 1–2 minutes for all services to report healthy:
```powershell
docker compose -f docker-compose-airflow.yaml ps
```

### 4.4 Bake the ML dependencies into a custom Airflow image

The official Airflow image is minimal and doesn't include this project's ML
libraries. **Do not** try to `pip install` them into the running container at
runtime (`docker exec ... pip install`) — this hits Docker's user-permission
model (the `airflow` user can't write to root-owned paths, and `--user`
installs land somewhere Python doesn't look) and doesn't survive a restart
anyway. Bake them into the image instead.

Create `Dockerfile.airflow` in the `airflow-setup` folder:
```dockerfile
FROM apache/airflow:3.3.0
COPY requirements-airflow-extra.txt /requirements-airflow-extra.txt
RUN pip install --no-cache-dir -r /requirements-airflow-extra.txt
```

Create `requirements-airflow-extra.txt` next to it:
```
pytest>=8.0.0
libreyolo>=1.3.0
mlflow>=2.11.0
scikit-learn>=1.4.0
onnx>=1.16.0
requests>=2.31.0
```

In `docker-compose-airflow.yaml`, under `x-airflow-common`, replace:
```yaml
image: ${AIRFLOW_IMAGE_NAME:-apache/airflow:3.3.0}
```
with:
```yaml
build:
  context: .
  dockerfile: Dockerfile.airflow
```

Then build and restart:
```powershell
docker compose -f docker-compose-airflow.yaml build
docker compose -f docker-compose-airflow.yaml down
docker compose -f docker-compose-airflow.yaml up -d
```
The build should visibly take a couple of minutes and show pip installing
packages. If it finishes in a few seconds with no install output, the build
didn't actually pick up the Dockerfile — recheck the `build:`/`dockerfile:`
edit above.

### 4.5 Open the Airflow UI

Go to **http://localhost:8080**
Login: `airflow` / `airflow`

Find `signature_detection_retraining` in the DAG list, toggle it **On**.

---

## 5. Test the pipeline without waiting for real data

By default the DAG only trains once 1000 new inferences are logged. To
verify the full pipeline works without waiting for real production data:

1. Temporarily lower the threshold in `retraining_pipeline_dag.py`:
   ```python
   RETRAIN_THRESHOLD = 3
   ```
2. Add a few sample images + label files to `data/inferences/images` and
   `data/inferences/labels`
3. Re-copy the edited DAG file into `airflow-setup\dags\` (Section 4.2)
4. In the Airflow UI, click **Trigger** on the DAG
5. Watch the Graph view — confirm it walks through
   `check_inference_count → decide_retrain → run_training → validate_new_model → promote_model/discard_model → notify_api_reload → done`
6. **Revert `RETRAIN_THRESHOLD` back to 1000** once confirmed working

---

## 6. Run the automated test suite

**Run tests through Docker, not your native Windows Python.** Airflow does
not run reliably on native Windows (see Section 0), so a locally installed
`apache-airflow` package will produce confusing import errors
(`ImportError: cannot import name 'ObjectStoragePath'`) that have nothing to
do with your actual test code. Also avoid clicking editor "Run Test" /
CodeLens buttons in VS Code — they default to your local Python interpreter
and hit the same problem.

```powershell
docker exec -u airflow airflow-setup-airflow-worker-1 python -m pytest /opt/airflow/project/tests/test_retraining_dag.py -v
```

If this says `No module named pytest`, the custom image from Section 4.4
either hasn't been built yet or wasn't actually picked up — rerun:
```powershell
cd C:\Users\A\Documents\airflow-setup
docker compose -f docker-compose-airflow.yaml build
docker compose -f docker-compose-airflow.yaml down
docker compose -f docker-compose-airflow.yaml up -d
```
then retry the pytest command.

Tests cover both DAG structure (parses correctly, right tasks, no cycles)
and task logic (branching, promotion/discard decisions). See
`tests/TEST_SUITE_README.md` for what each test verifies.

---

## 7. GPU training — known open item

`scripts/train.py` runs on whatever hardware calls it. The Airflow
container has **no GPU access by default**. Current options, not yet
finalized:
- Local GPU passthrough to Docker (if the training machine has an NVIDIA GPU)
- Modal.com (`scripts/modal_train.py` — GPU-in-the-cloud, callable from code)
- Kaggle API (reuse the existing proven Kaggle notebook, triggered programmatically)

This is a genuine architecture decision that needs a team conversation, not
a default — flagged here rather than silently assumed.

---

## 8. For anything beyond local testing

- Cloud-host Airflow (e.g. a free-tier VM on Oracle Cloud or GCP) instead of
  running on a laptop, so the pipeline runs independent of any one machine
- Resolve the MLflow model-registry "production" tagging — the current
  promotion gate (`validate_new_model`) uses a local JSON baseline file as
  an interim solution, not the MLflow registry
- Pin exact versions in `requirements-airflow-extra.txt` (currently uses
  `>=`) once the pipeline is stable, to avoid a future rebuild silently
  pulling in a breaking dependency update

---

## Troubleshooting quick reference

| Symptom | Fix |
|---|---|
| `docker` commands fail with "cannot connect to Docker API" | Docker Desktop isn't running — open it and wait |
| Airflow shows "1 Dag Import Error" | Click the error link in the UI for the exact traceback — often a version mismatch (e.g. `schedule_interval` renamed to `schedule` in Airflow 3.x) |
| `docker exec ... pip install` fails with "Permission denied" or installs but `python -m pytest` still says "No module named pytest" | Don't install at runtime at all — bake packages into a custom image (Section 4.4) |
| `pytest` run locally shows `ImportError: cannot import name 'ObjectStoragePath' from 'airflow.sdk'` | You're running on native Windows Python, not Docker — Airflow doesn't run reliably on native Windows. Use the `docker exec ... python -m pytest` command (Section 6), and don't use VS Code's inline "Run Test" CodeLens button, which defaults to the local interpreter |
| `docker compose build` finishes in a few seconds with no visible pip install output | The `dockerfile:`/`build:` edit in `docker-compose-airflow.yaml` wasn't saved correctly, or `Dockerfile.airflow` doesn't exist yet — verify both with `Get-Content` before rebuilding |
| Edited DAG file but no change appears in the UI | You likely edited the project's `dags\` folder, not `airflow-setup\dags\` — copy it over (Section 4.2) |
| `ModuleNotFoundError` when running Python one-liners on Windows | Use `python`, not `python3` |
| Airflow fails to even install/run natively on Windows | Expected — use the Docker setup in Section 4, not a native install |