# Signature Detection Pipeline — System Architecture Briefing (Current State)

## TL;DR

This repository implements a production-grade, cloud-based MLOps loop for a signature detection model:

1. **Serving**: The FastAPI app runs as a serverless ASGI application on **Modal**, loading and caching the active model revision directly from a private **Hugging Face** repository. Inferences are logged directly to a persistent **Modal Volume**.
2. **Orchestration**: An **Airflow 3.3.0** CeleryExecutor stack checks inference volume every 6 hours. If the count reaches 500, it downloads the current champion weights from Hugging Face as a baseline, runs training on a **Modal GPU (T4)**, validates the model against a frozen holdout set, and uploads promoted weights back to Hugging Face.
3. **Continuous Deployment**: Successful promotions trigger a **GitHub Actions** repository dispatch workflow (`deploy.yml`) that hot-repackages and redeploys the serving app to Modal with the new model revision.

The legacy in-app reactive retraining path is disabled/stubbed out (`check_and_trigger_retraining` in `app/core/pipeline.py`).

---

## Scope and Sources Reviewed

This briefing is based on direct code inspection of:

- **FastAPI app / Runtime**:
  - [app/main.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/app/main.py)
  - [app/api/endpoints.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/app/api/endpoints.py)
  - [app/api/deps.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/app/api/deps.py)
  - [app/config.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/app/config.py)
  - [app/core/model.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/app/core/model.py)
  - [app/core/model_resolver.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/app/core/model_resolver.py)
  - [app/core/pipeline.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/app/core/pipeline.py)
  - [app/core/mlflow_rest.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/app/core/mlflow_rest.py)
- **Training + Deployment Scripts**:
  - [scripts/train.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/scripts/train.py)
  - [scripts/modal_train.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/scripts/modal_train.py)
  - [scripts/deploy_modal.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/scripts/deploy_modal.py)
- **Orchestration and Infrastructure**:
  - [dags/retraining_pipeline_dag.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/dags/retraining_pipeline_dag.py)
  - [docker-compose.yml](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/docker-compose.yml)
  - [docker-compose-airflow.yaml](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/docker-compose-airflow.yaml)
  - [Dockerfile](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/Dockerfile)
  - [Dockerfile.airflow](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/Dockerfile.airflow)
- **CI/CD & Configuration**:
  - [.github/workflows/deploy.yml](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/.github/workflows/deploy.yml)
  - [README.md](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/README.md)
  - [dags/setup_readme.md](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/dags/setup_readme.md)
  - [tests/test_retraining_dag.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/tests/test_retraining_dag.py)

---

## System Flow Diagram (Visual)

```mermaid
flowchart TD
    %% Serving Flow
    U[Client / UI] -->|POST /api/v1/inference/image| API[FastAPI App on Modal]
    API --> DEP["Dependency Layer<br/>get_predictor + get_mlops_pipeline"]
    DEP --> MR["model_resolver.resolve_model_path"]
    MR -->|Download revision if changed| HF[Hugging Face Hub]
    DEP --> PRED["YOLOv9Predictor<br/>ONNX Runtime CPU"]
    PRED --> RES[Inference Boxes]
    API --> LOG[MLOpsPipeline.log_inference]
    LOG --> VOL[("Modal Volume<br/>signature-detection-data")]

    %% Airflow Orchestration Flow
    subgraph AF[Airflow DAG: signature_detection_retraining @ 6-hourly]
      A1[check_inference_count] --> A2{"decide_retrain<br/>threshold=500"}
      A2 -->|skip| A3[skip_retrain]
      A2 -->|train| A4["sync_current_weights<br/>Download baseline weights from HF"]
      A4 --> A5["run_training<br/>modal run scripts/modal_train.py"]
      A5 --> A6{"validate_new_model<br/>compare holdout_mAP50_95 vs baseline"}
      A6 -->|better| A7[promote_model]
      A6 -->|worse| A8[discard_model]
      A7 --> A9["dispatch_deployment<br/>Trigger GitHub Dispatch"]
      A9 --> A10[flush_inferences]
      A8 --> A10[flush_inferences]
      A10 --> A11[done]
      A3 --> A11
    end

    VOL --> A1
    
    %% Modal Remote Training Execution
    A5 --> MGPU["Modal GPU Function (T4)<br/>train_on_modal"]
    MGPU --> ML["Log metrics to DagsHub MLflow"]
    MGPU --> VOL

    %% Promotion and Deployment
    A7 -->|Upload .pt / .onnx| HF
    A7 -->|Log promotion metadata| ML
    A9 -->|event_type: model_promoted| GHA["GitHub Actions Workflow<br/>deploy.yml"]
    GHA -->|modal deploy -m scripts.deploy_modal| API
```

---

## 1) Runtime Serving Architecture (FastAPI + ONNX Runtime on Modal)

### 1.1 App Startup and Dependency Lifecycle
- The FastAPI application is configured to run as a serverless ASGI application on **Modal** via [scripts/deploy_modal.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/scripts/deploy_modal.py).
- Dependency injection singletons `get_predictor()` and `get_mlops_pipeline()` are cached via `@lru_cache()` ([app/api/deps.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/app/api/deps.py)).
- At startup, the model path is dynamically resolved by `resolve_model_path()` ([app/core/model_resolver.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/app/core/model_resolver.py)). If a specific `SIGNO_MODEL_REVISION` is provided (or if the local model file is missing), it fetches the corresponding `.onnx` model weights from the Hugging Face private repository (`HF_REPO_ID`) and caches them in the volume-backed `/app/models` directory.

### 1.2 Inference Endpoint Flow
- `POST /api/v1/inference/image`:
  1. Reads uploaded image into a PIL Image object.
  2. Invokes `YOLOv9Predictor.predict(...)`, which runs ONNX Runtime on CPU (`providers=["CPUExecutionProvider"]`), resizing input to 640 before parsing detections (NMS filtering).
  3. Invokes `pipeline.log_inference(...)`, which saves the source image and normalized YOLO labels into the mounted Modal Volume path.
  4. Returns bounding box detections as a JSON response.
- **PDF Endpoint**: The concurrent PDF inference endpoint (`/api/v1/inference/pdf`) is currently commented out in the code (`app/api/endpoints.py`) to keep the serving image slim and avoid dependencies on PyMuPDF (`fitz`).

---

## 2) Inference Logging and Cloud Storage (Modal Volume)

- Serving is configured with the `MLOpsPipeline` class ([app/core/pipeline.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/app/core/pipeline.py)).
- Ground-truth inference data is logged to:
  - Source Images: `/data/inferences/images/<uuid>.jpg`
  - Normalized Bounding Box Labels: `/data/inferences/labels/<uuid>.txt`
- The path `/data` maps directly to the Modal persistent volume `signature-detection-data` mounted during app deployment. This ensures logged inferences persist across container scales and are accessible by the Airflow orchestrated pipeline.
- The legacy reactive in-app retraining trigger (`check_and_trigger_retraining`) is stubbed out and disabled in production serving.

---

## 3) Airflow Retraining Pipeline (Scheduled + Modal GPU)

The production retraining loop is orchestrated by Airflow 3.3.0 in [dags/retraining_pipeline_dag.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/dags/retraining_pipeline_dag.py).

### 3.1 Task Graph Flow
`check_inference_count -> decide_retrain -> (skip_retrain | sync_current_weights -> run_training -> validate_new_model -> (promote_model -> dispatch_deployment | discard_model) -> flush_inferences) -> done`

### 3.2 Scheduled Run Configuration
- **Schedule**: Every 6 hours (`0 */6 * * *`).
- **Retrain Threshold**: `RETRAIN_THRESHOLD = 500`. Training runs only if at least 500 inferences are accumulated on the Modal Volume.
- **DagsHub MLflow Experiment**: Retraining and validation parameters/metrics are logged under the experiment name `signature-detection-yolov9s-retrain`.

### 3.3 Training Execution
- The `run_training` task shells out to `modal run scripts/modal_train.py` with parameters `--data-on-volume` and `--no-skip-mlflow`.
- Training offloads to a Modal NVIDIA T4 GPU instance, reading dataset files and pre-trained weights directly from the Modal Volume.
- After training, the best checkpoint is exported to ONNX format, and holdout evaluation is executed. Results are logged back to the Modal Volume and stdout as a `RESULT_JSON` contract.

### 3.4 Holdout Validation Gate
- Compares the candidate model's performance on a frozen, unseen 500-image holdout set (populated by `scripts/build_holdout.py`, mounted at `/holdout/` on the Modal Volume) against baseline performance recorded in `runs/retrain/baseline_mAP.json`.
- The evaluation compares `holdout_mAP50_95`. If the candidate beats the baseline, it proceeds to promotion, updating the local baseline JSON with the new score for future comparisons.

### 3.5 Model Promotion & GitHub Dispatch
- **promote_model**: Uploads the new `.pt` and `.onnx` models to the private Hugging Face repository, obtaining a unique commit hash (`model_revision`). It also logs promotion metadata to the DagsHub MLflow server.
- **dispatch_deployment**: Dispatches a `model_promoted` repository event payload to GitHub via the GitHub API, passing the new `model_revision`.
- **flush_inferences**: Clears all images and labels in the Modal Volume's `inferences/` directory so the next retraining cycle begins with entirely fresh data.

---

## 4) Modal Training Pipeline (`scripts/modal_train.py`)

- Defines a `modal.Image` Debian environment, installing OpenCV dependencies, `libreyolo`, `mlflow`, and custom utilities.
- Implements remote functions for counting inferences, training models, and flushing inference directories on the Modal Volume.
- Integrates with DagsHub MLflow using the `mlflow_rest.py` client utility wrapper.
- Performs holdout set evaluation remotely by loading `/data/holdout/data.yaml` and calling `model.val(split="test")`.

---

## 5) Deployment Topology & CI/CD Pipeline

### 5.1 Local Serving Containerization
- **Dockerfile**: Implements a multi-stage build. Stage 1 compiles dependencies into a virtual environment. Stage 2 (runtime) copies only FastAPI app serving code and runs under a non-root `appuser` (UID 1001) for security.
- **docker-compose.yml**: Runs the container locally, exposing port 8000. It mounts `./app`, `./data`, and `./models` for local development.

### 5.2 Airflow Containerization
- **docker-compose-airflow.yaml**: Provisions an Airflow 3.3.0 stack running CeleryExecutor with Postgres and Redis.
- **Dockerfile.airflow**: Extends the Apache Airflow base image, installing testing and scripting tools (`pytest`, `modal`, `requests`, `python-dotenv`). It binds the project root to `/opt/airflow/project` so the worker container can invoke Modal scripts locally.
- **SimpleAuthManager**: Configured by default. The admin password is auto-generated at launch and readable within the api-server logs or `/opt/airflow/simple_auth_manager_passwords.json.generated`.

### 5.3 GitHub Actions Workflow (`deploy.yml`)
- Listens for `push` on `main` OR `repository_dispatch` (types `model_promoted`, `hf_model_updated`).
- **Path A (Code Push)**: Builds and pushes the serving Docker image to Docker Hub, then deploys to Modal setting `SIGNO_MODEL_REVISION` to the latest production variable.
- **Path B (Retrained Model Promotion)**: Receives the dispatch event containing the new `model_revision`. Bypasses Docker image build (reusing the `prod` tag) and deploys to Modal directly, supplying the new `model_revision`. This forces the Modal ASGI instances to download and cache the newly promoted model from Hugging Face on startup/restart.

---

## 6) Reconciled and Resolved Disparities

The following historical issues and setup inconsistencies have been addressed:
- **PDF Inference Mismatch**: The `/inference/pdf` endpoint is explicitly noted as disabled in code (commented out in `endpoints.py`) to maintain a lean image. PyMuPDF is not bundled in `requirements.txt` or `requirements-dev.txt` to avoid bloating runtime serving.
- **Promotion Gate Metrics**: Fallback metrics have been resolved. A frozen holdout set is populated using `scripts/build_holdout.py`, and `modal_train.py` successfully evaluates performance using the holdout set (`split="test"`).
- **DAG Reload Connection**: Airflow no longer sends direct HTTP requests to the FastAPI local server endpoint (`notify_api_reload`). All serving redeployments are handled asynchronously via Git Repository Dispatch and the GitHub Actions pipeline, removing cross-network compose dependencies.
- **Config Consumption**: Serving containers now actively consume `HF_REPO_ID`, `HF_MODEL_FILE`, `HF_TOKEN`, and `SIGNO_MODEL_REVISION` during model loading.
- **Conftest.py Cleanup**: Unused `fitz` PyMuPDF imports in the shared test fixtures have been removed, ensuring unit tests run smoothly without extra dependency overhead.