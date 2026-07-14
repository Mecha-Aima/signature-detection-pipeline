# Signature Detection Retraining Pipeline — Setup & Verification Guide

This covers running the Airflow retraining pipeline end-to-end and confirming
it actually does something, from a clean checkout. Written to match what's
**currently in this repo** (not an idealized version of it) — where the repo
diverges from what you might expect, that's called out explicitly.

**How this fits together:** Airflow does not serve predictions and the
FastAPI app does not train models. They are two independent Docker Compose
stacks that share a host folder (`./models`) and one HTTP call. Airflow's
job is purely: watch for new labeled inferences → retrain on Modal's cloud
GPUs → validate the new model → if it's better, overwrite the `.onnx`/`.pt`
files the API loads from disk and tell the API to reload them. See
[dags/retraining_pipeline_dag.py](retraining_pipeline_dag.py) for the full
task-by-task logic.

---

## 0. Prerequisites

- **Docker Desktop**, installed and running. Airflow does not run natively
  on Windows — this is a hard requirement, not a preference.
- **Git**

Confirm Docker is actually up before anything else:
```powershell
docker ps
```
An empty table with headers = fine. `failed to connect to the docker API` =
open Docker Desktop and wait for it to finish starting.

You do **not** need a separate Airflow install or a second compose file
downloaded from anywhere. Everything Airflow needs
([Dockerfile.airflow](../Dockerfile.airflow),
[docker-compose-airflow.yaml](../docker-compose-airflow.yaml),
[requirements-airflow-extra.txt](../requirements-airflow-extra.txt)) already
lives in the project root, and the compose file mounts `./dags`, `./scripts`,
`./data`, `./models` directly — there is no separate "Airflow project folder"
to keep in sync, and no need to manually copy DAG files anywhere. Edit
`dags/retraining_pipeline_dag.py` in place and the running scheduler/worker
containers see the change immediately (subject to the dag-processor's normal
scan interval).

---

## 1. Create the `.env` file (project root)

`docker-compose-airflow.yaml` reads secrets from a `.env` file **in the
project root** (same folder as this file's parent, not inside `dags/`). It is
gitignored, so it won't already exist on a clean checkout. Create it with:

```
AIRFLOW_UID=50000
MODAL_TOKEN_ID=<your Modal token id>
MODAL_TOKEN_SECRET=<your Modal token secret>
MLFLOW_TRACKING_URI=https://dagshub.com/<user>/<repo>.mlflow
DAGSHUB_USERNAME=<your DagsHub username>
DAGSHUB_REPO=<your DagsHub repo name>
DAGSHUB_TOKEN=<your DagsHub token>
MLFLOW_EXPERIMENT=<experiment name to log runs under>
HF_TOKEN=<only needed if you run scripts/upload_to_hf.py manually>
```

Where these go and who actually reads them:

| Variable | Consumed by | Notes |
|---|---|---|
| `AIRFLOW_UID` | Airflow containers (file permissions) | Defaults to `50000` if unset |
| `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` | `scripts/modal_train.py`, called by the DAG's `run_training` task | Required for the DAG's retraining to work at all |
| `MLFLOW_TRACKING_URI`, `DAGSHUB_*`, `MLFLOW_EXPERIMENT` | Both training scripts **and** the FastAPI app | Shared *experiment logging* destination — this is not how the app gets its model, only where both sides log metrics |
| `HF_TOKEN`, `HF_REPO_ID` | `scripts/upload_to_hf.py` / `scripts/seed_from_hf_dataset.py` only | **Not** used anywhere in `app/` despite being passed into the app container's environment in `docker-compose.yml` — dead config for serving purposes, only matters if you run those scripts by hand |

Get Modal credentials from `modal token new` (requires a Modal.com account)
and DagsHub credentials from your DagsHub repo's Settings → Access Tokens.

---

## 2. Start the Airflow stack

From the project root:

```powershell
docker compose -f docker-compose-airflow.yaml up airflow-init
```
First run only. This builds the custom image from `Dockerfile.airflow`
(bakes in `pytest`, `modal`, `requests`, `python-dotenv` — see
[requirements-airflow-extra.txt](../requirements-airflow-extra.txt)), runs DB
migrations, and creates the `airflow`/`airflow` web user. It should exit 0.

```powershell
docker compose -f docker-compose-airflow.yaml up -d
```
Starts Postgres, Redis, the API server, scheduler, dag-processor, worker, and
triggerer (CeleryExecutor setup). Wait for everything to report healthy:

```powershell
docker compose -f docker-compose-airflow.yaml ps
```

Open **http://localhost:8080**, log in with `airflow` / `airflow`, find
`signature_detection_retraining` in the DAG list, and toggle it **On**.

### 2.1 Also start the FastAPI app

The DAG's last step calls the running API to reload the model
(`http://app:8000/api/v1/admin/reload-model` — see
[dags/retraining_pipeline_dag.py:66-70](retraining_pipeline_dag.py#L66)), and
both stacks share the `./models` folder. Start it from the same project root
so both stacks land on the same default Docker network:

```powershell
docker compose up --build -d
```

```powershell
curl http://localhost:8000/api/v1/health
```

If you only run the Airflow stack, the pipeline will still train, validate,
and overwrite the model files on disk — the `notify_api_reload` task will
just fail (and retry once, then fail the DAG run) because there's no `app`
container to reach.

---

## 3. What the DAG actually does

`signature_detection_retraining`, scheduled `@hourly`:

```
check_inference_count
        |
decide_retrain (branch)
    /            \
skip_retrain    run_training  (shells out to: modal run scripts/modal_train.py)
                    |
              validate_new_model (branch)
                 /              \
          promote_model      discard_model
                 |                  |
          notify_api_reload         |
                 \_________  ______/
                           done
```

- **check_inference_count** — counts files in `data/inferences/images/`.
- **decide_retrain** — skips if count is below `RETRAIN_THRESHOLD`.
- **run_training** — runs training on **Modal's cloud GPUs**, not inside the
  Airflow container (the Airflow image deliberately has no torch/mlflow/onnx
  packages — see the comment in
  [docker-compose-airflow.yaml:40-42](../docker-compose-airflow.yaml#L40)).
  Parses a `RESULT_JSON:` line from the script's stdout.
- **validate_new_model** — promotion gate: new model is promoted only if its
  `mAP50-95` beats a baseline. **Current limitation, by design, flagged in
  the code itself:** the baseline is a local JSON file
  (`runs/retrain/baseline_mAP.json`), not a query against the MLflow model
  registry's "production" stage/alias. See the docstring in
  [dags/retraining_pipeline_dag.py:128-140](retraining_pipeline_dag.py#L128).
- **promote_model** — copies the new `.pt`/`.onnx` over
  `models/best_yolov9s.pt` / `.onnx` on the shared volume.
- **notify_api_reload** — POSTs to the FastAPI app's admin endpoint, which
  clears its cached predictor and reloads from the same path
  ([app/api/endpoints.py:119-124](../app/api/endpoints.py#L119)).
- **discard_model** — logs and does nothing; the deployed model is untouched.

There is a separate, simpler **reactive** path that this DAG deliberately
does *not* replace: `app/core/pipeline.py` can spawn `scripts/train.py`
(CPU, local) directly from a background thread the moment enough inferences
land, with no validation gate. This DAG adds an orchestrated, gated
alternative — see the module docstring at the top of
[dags/retraining_pipeline_dag.py](retraining_pipeline_dag.py) for the
reasoning. Only run one of the two paths against the same data at a time, or
you'll get races over `data/inferences/`.

---

## 4. Heads up: this will fire on the very first scheduled run

Two things in the current repo state combine to make the pipeline trigger
immediately, not "eventually once enough data arrives":

1. **`RETRAIN_THRESHOLD = 1`** in
   [dags/retraining_pipeline_dag.py:63](retraining_pipeline_dag.py#L63) —
   any single logged inference is enough to trigger training.
2. **`data/inferences/images/` already has 300+ files checked into this
   repo.**

So the moment you unpause the DAG (or it hits its hourly schedule), it
**will** call out to Modal and spend real GPU-minutes. If you just want to
confirm the DAG *parses and wires up correctly* without spending Modal
credits, don't unpause it yet — inspect the Graph view and run
`docker exec ... python -m pytest ...` (Section 6) instead. Raise
`RETRAIN_THRESHOLD` to whatever your team's real threshold should be before
running this against production-like data volumes unattended.

---

## 5. Manually triggering a run

With the DAG unpaused, click **Trigger DAG** in the UI (▶ button next to
`signature_detection_retraining`), then watch the Graph view. Given the
current threshold and existing sample data (Section 4), it will go straight
to `run_training` rather than `skip_retrain`.

To follow a single task's logs: click the task's node → **Logs**.

---

## 6. Running the automated tests

Run tests **through the Airflow worker container**, not a local Python
install — Airflow does not run reliably on native Windows, and a local
`apache-airflow` install produces unrelated import errors.

```powershell
docker compose -f docker-compose-airflow.yaml ps
```
Find the worker container's name (default Compose naming is
`<project-folder-name>-airflow-worker-1`, e.g.
`signature-detection-pipeline-airflow-worker-1`), then:

```powershell
docker exec -u airflow <worker-container-name> python -m pytest /opt/airflow/project/tests/test_retraining_dag.py -v
```

This covers DAG structure (parses, right tasks, no cycles) and task logic
(branching, promotion/discard decisions) — see
[tests/test_retraining_dag.py](../tests/test_retraining_dag.py). It uses a
`FakeTI` stand-in for Airflow's TaskInstance so it doesn't need a real
metadata DB.

If this says `No module named pytest`, the image wasn't rebuilt after a
`Dockerfile.airflow`/`requirements-airflow-extra.txt` change:
```powershell
docker compose -f docker-compose-airflow.yaml build
docker compose -f docker-compose-airflow.yaml down
docker compose -f docker-compose-airflow.yaml up -d
```

---

## 7. Known open items / things worth double-checking

- **Promotion gate uses a local file, not the MLflow registry** (Section 3) —
  flagged in the DAG's own docstring as a deliberate interim choice, not an
  oversight to silently work around.
- **`RETRAIN_THRESHOLD = 1`** (Section 4) is either a leftover test value or
  an intentional current setting — confirm which with the team before
  relying on it for anything beyond manual testing.
- **`requirements.txt` lists `ultralytics` directly** (AGPL-3.0 license).
  If this project has a licensing requirement to avoid AGPL-licensed
  training code in favor of an MIT-licensed alternative, that's worth
  reconciling — don't assume one way or the other without checking with
  whoever owns that decision.
- **`HF_REPO_ID`/`HF_TOKEN` are wired into `docker-compose.yml`'s `app`
  service but never read by `app/`** — harmless today, but worth removing or
  actually using so the config isn't misleading.

---

## Troubleshooting quick reference

| Symptom | Fix |
|---|---|
| `docker` commands fail with "cannot connect to Docker API" | Docker Desktop isn't running — open it and wait |
| Airflow UI shows "1 Dag Import Error" | Click the error link in the UI for the exact traceback |
| `notify_api_reload` task fails | The `app` container isn't running, or you started it from a different folder / with a different Compose project name than the Airflow stack, so the `app` hostname doesn't resolve on the shared network — run both `docker compose up` commands from this same project root |
| `run_training` fails immediately | Check `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` are set in `.env` and valid (`modal token new`) |
| `docker exec ... pytest` says "No module named pytest" | Rebuild the Airflow image (Section 6) — it wasn't picked up |
| DAG fires training the moment you unpause it | Expected given current `RETRAIN_THRESHOLD` and existing sample data — see Section 4 |
| Edited the DAG file but the UI doesn't reflect it | Give the dag-processor a minute to rescan; there is no manual copy step needed since `./dags` is bind-mounted directly |
