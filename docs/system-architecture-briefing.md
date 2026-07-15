# Signature Detection Pipeline — System Architecture Briefing (Current State)

## TL;DR

This repository currently contains **two retraining paths running in parallel by design**:

1. **Reactive in-app retraining** (`app/core/pipeline.py`) triggered by inference volume (default 1000), running `scripts/train.py` in a background thread.
2. **Orchestrated Airflow retraining** (`dags/retraining_pipeline_dag.py`) scheduled hourly, calling `scripts/modal_train.py` on Modal GPU, then promoting only if a simple baseline comparison passes.

These paths do **not** enforce a single source of truth for promotion logic. The Airflow DAG has a promotion gate; the reactive path does not. The app serves ONNX inference from local disk and can be hot-reloaded via `/api/v1/admin/reload-model`.

---

## Scope and Sources Reviewed

This briefing is based on direct code inspection of:

- FastAPI app/runtime:
  - `app/main.py`
  - `app/api/endpoints.py`
  - `app/api/deps.py`
  - `app/config.py`
  - `app/core/model.py`
  - `app/core/pipeline.py`
  - `app/core/mlflow_rest.py`
- Training + deployment scripts:
  - `scripts/train.py`
  - `scripts/modal_train.py`
  - `scripts/deploy_modal.py`
- Orchestration and infra:
  - `dags/retraining_pipeline_dag.py`
  - `docker-compose.yml`
  - `docker-compose-airflow.yaml`
  - `Dockerfile`
  - `Dockerfile.airflow`
- Documentation and tests:
  - `README.md`
  - `dags/setup_readme.md`
  - `tests/test_retraining_dag.py`
  - `tests/test_api.py`
  - `tests/conftest.py`
  - `requirements.txt`, `requirements-airflow-extra.txt`, `requirements-dev.txt`

---

## System Flow Diagram (Visual)

```mermaid
flowchart TD
    U[Client / UI] -->|POST /api/v1/inference/image| API[FastAPI App]
    API --> DEP["Dependency Layer<br/>get_predictor + get_mlops_pipeline"]
    DEP --> PRED["YOLOv9Predictor<br/>ONNX Runtime CPU"]
    PRED --> RES[Inference Boxes]
    API --> LOG[MLOpsPipeline.log_inference]
    LOG --> DI[("data/inferences/images")]
    LOG --> DL[("data/inferences/labels")]

    %% Reactive in-app retraining path
    LOG --> RC{"count >= retrain_batch_size?<br/>default 1000"}
    RC -->|Yes| RTH[Background Thread]
    RTH --> TRN[scripts/train.py]
    TRN --> RPT[("runs/retrain + artifacts")]
    TRN --> MLOCAL[("models/best_yolov9s.pt/.onnx<br/>if --deploy true")]

    %% Airflow orchestrated path
    subgraph AF[Airflow DAG: signature_detection_retraining @hourly]
      A1[check_inference_count] --> A2{"decide_retrain<br/>threshold=1"}
      A2 -->|skip| A3[skip_retrain]
      A2 -->|train| A4["run_training<br/>modal run scripts/modal_train.py --no-skip-mlflow"]
      A4 --> A5{"validate_new_model<br/>compare best_mAP50_95 vs baseline_mAP.json"}
      A5 -->|better| A6[promote_model]
      A5 -->|worse| A7[discard_model]
      A6 --> A8["notify_api_reload<br/>POST /api/v1/admin/reload-model"]
    end

    DI --> A1
    DL --> A1

    %% Modal training internals
    A4 --> MVU["Upload data + current weights<br/>to Modal Volume"]
    MVU --> MGPU["Modal GPU Function (T4)<br/>train_on_modal"]
    MGPU --> MVD["Download best.pt / best.onnx<br/>to runs/retrain/latest_checkpoint.*"]
    MVD --> A5
    A6 --> MDEP[("models/best_yolov9s.pt/.onnx")]
    MDEP --> A8
    A8 --> CLR["get_predictor.cache_clear + reload from disk"]
    CLR --> PRED
```

---

## 1) Runtime Serving Architecture (FastAPI + ONNX Runtime)

## 1.1 App startup and dependency lifecycle

- `FastAPI(..., lifespan=lifespan)` warms predictor and pipeline singletons on startup (`app/main.py:12-22`).
- `get_predictor()` and `get_mlops_pipeline()` are cached via `@lru_cache()` (`app/api/deps.py:9-33`).
- Predictor is instantiated with:
  - `SIGNO_MODEL_PATH` (default `models/best_yolov9s.onnx`)
  - `SIGNO_MODAL_CPU_CORES` (default `2`)
  (`app/config.py:8-17`, `app/api/deps.py:16-22`).

## 1.2 Inference endpoint flow

- `POST /api/v1/inference/image`:
  1. Reads uploaded image into PIL.
  2. Calls `YOLOv9Predictor.predict(...)`.
  3. Calls `pipeline.log_inference(...)`.
  4. Returns boxes.
  (`app/api/endpoints.py:27-46`)

- Model execution details:
  - ONNX Runtime CPU provider only (`providers=["CPUExecutionProvider"]`).
  - Preprocess: resize+letterbox to 640.
  - Postprocess: heuristic parsing for multiple ONNX output shapes, confidence filtering, NMS.
  (`app/core/model.py:15-254`)

## 1.3 Model reload endpoint

- `POST /api/v1/admin/reload-model` does:
  - `get_predictor.cache_clear()`
  - immediate re-instantiation from disk
  (`app/api/endpoints.py:120-125`)

This is the integration point Airflow uses post-promotion.

---

## 2) Inference Logging and Reactive Retraining (In-App Path)

Class: `MLOpsPipeline` (`app/core/pipeline.py`)

## 2.1 Logging behavior

- Every inference image is saved to `data/inferences/images/<uuid>.jpg`.
- Detections are converted to YOLO txt rows at `data/inferences/labels/<uuid>.txt`.
(`app/core/pipeline.py:43-65`)

## 2.2 Trigger behavior

- Retraining threshold default: `retrain_batch_size=1000` (`app/core/pipeline.py:23`).
- If count >= threshold and not currently training, spawn daemon thread (`check_and_trigger_retraining`) (`app/core/pipeline.py:75-81`).
- Thread runs `python scripts/train.py --data-dir <inferences_dir>` (`app/core/pipeline.py:89-92`).

## 2.3 Error handling quality (reactive path)

- `subprocess.CalledProcessError` is swallowed (`pass`) (`app/core/pipeline.py:107-108`).
- Any other exception is swallowed (`pass`) (`app/core/pipeline.py:109-110`).
- Net effect: retraining failures become silent from API perspective except `is_training` reset.

---

## 3) Airflow Retraining Pipeline (Scheduled + Modal GPU)

File: `dags/retraining_pipeline_dag.py`

## 3.1 DAG flow actually implemented

Actual task graph:

`check_inference_count -> decide_retrain -> (skip_retrain | run_training -> validate_new_model -> (promote_model -> notify_api_reload | discard_model)) -> done`
(`dags/retraining_pipeline_dag.py:194-252`)

## 3.2 Key runtime constants

- `PROJECT_ROOT=/opt/airflow/project`
- `DATA_DIR=/opt/airflow/project/data/inferences`
- `CURRENT_WEIGHTS=/opt/airflow/project/models/best_yolov9s.pt`
- `CURRENT_ONNX=/opt/airflow/project/models/best_yolov9s.onnx`
- **`RETRAIN_THRESHOLD=1`**
- API reload URL: `http://app:8000/api/v1/admin/reload-model`
(`dags/retraining_pipeline_dag.py:59-70`)

## 3.3 Training step

- Executes:
  `modal run /opt/airflow/project/scripts/modal_train.py --data-dir ... --weights ... --no-skip-mlflow`
  (`dags/retraining_pipeline_dag.py:100-107`)

- Parses stdout `RESULT_JSON:` contract and pushes to XCom (`dags/retraining_pipeline_dag.py:114-125`).

## 3.4 Promotion gate currently implemented

- Compares the new model's `holdout_mAP50_95` (evaluated on the frozen 500-image holdout set) with the baseline in `runs/retrain/baseline_mAP.json`.
- If holdout evaluation is unavailable, it falls back to the training validation split's `best_mAP50_95` with a warning.
- If no baseline exists, baseline defaults to `0.0` and the first candidate promotes.
(`dags/retraining_pipeline_dag.py:128-187`)

## 3.5 Promotion + app refresh

- Copies promoted `.pt` and `.onnx` into `models/best_yolov9s.*` (`dags/retraining_pipeline_dag.py:160-168`).
- Calls app reload endpoint (`dags/retraining_pipeline_dag.py:179-187`).

---

## 4) Modal Training Pipeline (`scripts/modal_train.py`)

## 4.1 Data handoff pattern

- Uses Modal Volume `signature-detection-data` mounted at `/data`.
- Local entrypoint uploads:
  - inferences dir -> `/inferences`
  - current weights -> `/current_weights.pt`
  (`scripts/modal_train.py:58-60`, `300-304`)

- Remote GPU function (`gpu="T4"`) trains and writes:
  - `/data/output/best.pt`
  - `/data/output/best.onnx`
  (`scripts/modal_train.py:78`, `237-243`)

- Local entrypoint downloads to:
  - `runs/retrain/latest_checkpoint.pt`
  - `runs/retrain/latest_checkpoint.onnx`
  (`scripts/modal_train.py:313-324`)

## 4.2 MLflow behavior

- Local entrypoint default is `skip_mlflow=True` (`scripts/modal_train.py:253-255`).
- Airflow explicitly passes `--no-skip-mlflow`, so DAG path attempts logging (`dags/retraining_pipeline_dag.py:106`).
- Remote function imports shared helper (`mlflow_rest.py`) and logs params/metrics/artifacts when MLflow enabled (`scripts/modal_train.py:89`, `179-235`).

---

## 5) Local Training Script (`scripts/train.py`)

- Prepares dataset from logged inferences (train/val split, label cleaning) (`scripts/train.py:101-169`).
- Requires DagsHub/MLflow env vars before training (`scripts/train.py:197-205`).
- Trains from existing finetuned checkpoint (`scripts/train.py:212-229`).
- Exports ONNX and attempts MLflow model registration (`scripts/train.py:248-257`).
- Emits `RESULT_JSON:` output contract (`scripts/train.py:283`).
- Optional direct deployment (`--deploy true`) copies artifacts into serving model paths (`scripts/train.py:273-279`).

---

## 6) Deployment Topology

## 6.1 FastAPI app container (Dockerfile + compose)

- `Dockerfile` runtime copies only `app/` and `scripts/`, runs as non-root user (`Dockerfile:35-38`).
- Healthcheck hits `/api/v1/health` (`Dockerfile:42-43`).
- `docker-compose.yml` bind-mounts host directories:
  - `./app`, `./scripts`, `./data`, `./models`
  (`docker-compose.yml:12-16`)

Implication: promoted model files persist on host and are visible to app.

## 6.2 Airflow stack

- `docker-compose-airflow.yaml` mounts full project root at `/opt/airflow/project` (`docker-compose-airflow.yaml:52-55`).
- Airflow image (`Dockerfile.airflow`) installs extras from `requirements-airflow-extra.txt` (pytest, modal, requests, dotenv) (`Dockerfile.airflow:1-6`, `requirements-airflow-extra.txt:1-4`).

## 6.3 Cross-stack interaction model

- Airflow and app stacks are expected to share Docker network naming so `app` hostname resolves from Airflow (`dags/retraining_pipeline_dag.py:66-70` comment + URL usage).
- Artifact exchange is primarily via shared host-mounted `./models` and HTTP reload call.

---

## 7) Modal Deployment of the App (`scripts/deploy_modal.py`)

- Builds Modal image from local `Dockerfile` (`scripts/deploy_modal.py:10-14`).
- Creates Modal ASGI app function (`scripts/deploy_modal.py:25-33`).
- Includes runtime sys.path/module-unloading workaround for Modal preloaded libs (`scripts/deploy_modal.py:40-47`).

This deployment path is separate from Docker Compose local serving.

---

## 8) Verified Disparities / Inconsistencies (No Assumptions)

## A) README does not reflect live API behavior
- README documents `/api/v1/inference/pdf` as active (`README.md:97-127`).
- In code, route decorator is commented out, so endpoint is disabled (`app/api/endpoints.py:64-66`).
- Result: docs advertise endpoint that is not registered.

## B) DAG docstring task diagram includes nonexistent `prepare_dataset` task
- DAG module-level diagram shows `prepare_dataset` stage (`dags/retraining_pipeline_dag.py:32-34`).
- No such Airflow task is created in code (`dags/retraining_pipeline_dag.py:194-252`).

## C) Retraining thresholds differ drastically across paths
- Reactive path default threshold: 1000 (`app/core/pipeline.py:23`).
- Airflow threshold: 1 (`dags/retraining_pipeline_dag.py:63`).
- Operationally, Airflow can trigger almost immediately while app path waits much longer.

## D) Promotion policy was previously using fallback validation metrics (Fixed)
- Previously, the validation gate would fall back to training-split mAP metrics because of a LibreYOLO API error (`TypeError: ValidationConfig.__init__() got an unexpected keyword argument 'config'`) and a missing holdout dataset.
- This has been resolved: the holdout set is populated using `scripts/build_holdout.py`, and `scripts/modal_train.py` was updated to perform the evaluation with `model.val(data=..., split="test")` successfully.
- The promotion gate now enforces a proper hold-out based model-vs-baseline evaluation.

## E) Baseline source is local file, not MLflow model registry state
- Gate baseline from `runs/retrain/baseline_mAP.json` (`dags/retraining_pipeline_dag.py:144-156`).
- DAG docstring itself flags this as interim and not production-grade registry-driven selection (`dags/retraining_pipeline_dag.py:133-139`).

## F) Reactive retraining failures are silently swallowed
- `pipeline.py` catches and suppresses subprocess and generic exceptions without logging or surfacing (`app/core/pipeline.py:107-110`).

## G) Test expectations do not match current DAG implementation (notify_api_reload)
- Tests expect success message containing `"FastAPI reloaded model"` and failure to be non-raising warning (`tests/test_retraining_dag.py:201`, `204-217`).
- Actual DAG does `response.raise_for_status()` and prints `"Reloaded model via ..."` (`dags/retraining_pipeline_dag.py:185-187`), so those tests are inconsistent with implementation behavior.

## H) Test/dependency mismatch around PDF (`fitz`)
- `tests/conftest.py` imports `fitz` at module import time (`tests/conftest.py:4`).
- `requirements.txt` and `requirements-dev.txt` inspected do not list PyMuPDF/fitz.
- This can break test runs in environments where `fitz` is not already present.

## I) Config variables present in app compose but not consumed by app runtime
- `docker-compose.yml` sets `HF_REPO_ID`, `HF_MODEL_FILE`, `HF_TOKEN` (`docker-compose.yml:21-24`).
- Runtime settings class does include HF fields (`app/config.py:10-11`), but inspected app serving flow (`app/main.py`, `app/api/*`, `app/core/model.py`, `app/core/pipeline.py`) does not use them for model loading or inference.
- Effective serving model source remains filesystem path (`SIGNO_MODEL_PATH`).

---

## 9) End-to-End Interaction Summary (Current, Verified)

1. FastAPI starts and loads ONNX predictor singleton.
2. Image inference endpoint runs ONNX prediction and logs image/labels to `data/inferences`.
3. Retraining can start either:
   - reactively in app thread (`train.py`), or
   - on Airflow schedule via Modal GPU (`modal_train.py`).
4. Airflow path:
   - runs Modal training,
   - parses metrics/artifact paths,
   - compares mAP against local baseline file,
   - copies new artifacts if better,
   - calls app reload endpoint to refresh predictor.
5. App serves new ONNX model after reload call.

---

## 10) Practical Risks for New Contributors

- Competing retraining mechanisms can produce unclear ownership of “official” promotion workflow.
- Promotion gate quality is currently weaker than a proper hold-out + champion/challenger evaluation.
- Documentation/tests are partially stale against real runtime behavior.
- Airflow↔app connectivity assumes compose/network conventions; running stacks differently can break reload step.

---

## 11) Recommended Next Technical Priorities (Directly from Current Gaps)

1. Implement hold-out evaluation and explicit baseline-vs-candidate comparison before promotion (replace local baseline JSON gate logic).
2. Decide one primary retraining path (reactive vs Airflow) and deconflict/disable the other in production.
3. Reconcile tests with DAG `notify_api_reload` behavior (or adjust code to intended behavior, then align tests).
4. Update root README to match actual endpoints and architecture.
5. Add explicit dependency policy for PDF path/tests (either include PyMuPDF or remove hard import in shared test fixtures).
6. Replace/augment baseline file logic with MLflow registry/query-backed production baseline selection.

---

## Appendix: Quick File Map for New Engineers

- Serving API entrypoint: `app/main.py`
- API routes: `app/api/endpoints.py`
- Dependency injection singletons: `app/api/deps.py`
- ONNX predictor: `app/core/model.py`
- Inference logging + reactive retrain trigger: `app/core/pipeline.py`
- MLflow helper: `app/core/mlflow_rest.py`
- Local retraining script: `scripts/train.py`
- Modal retraining script: `scripts/modal_train.py`
- Modal app deploy script: `scripts/deploy_modal.py`
- Airflow DAG: `dags/retraining_pipeline_dag.py`
- Local app compose: `docker-compose.yml`
- Airflow compose: `docker-compose-airflow.yaml`
- App image: `Dockerfile`
- Airflow image: `Dockerfile.airflow`