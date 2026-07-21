# Signo — Signature Detection Pipeline

An end-to-end, production-ready MLOps pipeline for serving a single-class YOLOv9s signature detector model (`assinatura`). Built with FastAPI, containerized with Docker, and deployed serverless on **Modal**. Retraining is automated via **Apache Airflow** on GPU cloud runners, integrated with **DagsHub (MLflow)** for tracking and **Hugging Face** for model versioning and registry.

---

## Architecture Overview

```
                      +-------------------+
                      |   FastAPI App     |
                      | (Serverless/Modal)|
                      +--------+----------+
                               |
               POST /api/v1/inference/image
                               |
                        [ONNX Inference]
                         (ONNX Runtime)
                               |
                     +---------+---------+
                     |                   |
                     v                   v
            [Inference Results]   [Save to Volume]
                  (JSON)           (YOLO Format)
                                         |
                                         v
                              [(Modal Volume: /data)]
                                         |
                                         | (Every 6 hours)
                                         v
                              +--------------------+
                              |  Airflow Scheduler |
                              |  (Local/Compose)   |
                              +----------+---------+
                                         |
                                (Count >= 500)
                                         v
                              [Remote GPU Training]
                                 (Modal T4 GPU)
                                         |
                                         v
                              [Holdout Evaluation]
                              (Compare vs Baseline)
                                         |
                                    (If Better)
                                         v
                              [Upload to Hugging Face]
                                (Model versioning)
                                         |
                                         v
                             [Trigger GitHub Actions]
                               (Repository Dispatch)
                                         |
                                         v
                              [Modal ASGI Hot-Reload]
                              (Serves new model revision)
```

---

## Directory Structure

*   `app/`: FastAPI application code.
    *   `api/`: Route handlers and endpoint definitions (e.g., [endpoints.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/app/api/endpoints.py)).
    *   `core/`: Core predictor wrappers ([model.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/app/core/model.py)), model downloader ([model_resolver.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/app/core/model_resolver.py)), and MLOps logging ([pipeline.py](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/app/core/pipeline.py)).
*   `dags/`: Airflow orchestration workspace.
    *   `retraining_pipeline_dag.py`: The production scheduled retraining DAG.
    *   `setup_readme.md`: Setup guide for running Airflow locally.
*   `data/`: Local development data directory (e.g. `data/inferences` and `data/holdout`).
*   `models/`: ONNX/PyTorch model cache directory.
*   `scripts/`: Automation scripts.
    *   `deploy_modal.py`: Deploys the FastAPI serverless app to Modal.
    *   `modal_train.py`: Standard training wrapper executed on remote Modal GPU.
    *   `build_holdout.py`: Populates the frozen 500-image holdout evaluation set.
    *   `train.py`: Local CPU-only training script (primarily for debugging).
*   `tests/`: Unit and integration test suites (DAG structure, API serving).

---

## API Documentation

### 1. Health Status
*   **Method**: `GET`
*   **Path**: `/api/v1/health`
*   **Response**: Returns pipeline state, logged inferences count, and active retraining flags.

### 2. Single Image Inference
*   **Method**: `POST`
*   **Path**: `/api/v1/inference/image`
*   **Headers**: `Content-Type: multipart/form-data`
*   **Parameters**: `confidence_threshold` (float, default `0.5`)
*   **Response Contract**:
    ```json
    {
      "filename": "invoice_scanned.png",
      "boxes": [
        {
          "xyxy": [120, 450, 310, 520],
          "conf": 0.965,
          "cls": 0,
          "label": "assinatura"
        }
      ]
    }
    ```

### 3. PDF Inference
> [!NOTE]
> The PDF inference endpoint (`/api/v1/inference/pdf`) is disabled in the production serving runtime to keep the Docker image slim and avoid PyMuPDF (`fitz`) dependencies.

---

## MLOps Automated Retraining Loop

1.  **Inference Logging**: The serving FastAPI app saves incoming inference images and normalized labels directly to a mounted persistent **Modal Volume** (`signature-detection-data`) at `/data/inferences`.
2.  **Scheduling & Check**: Every 6 hours, the Airflow DAG checks if at least 500 new inferences have accumulated.
3.  **Baseline Synchronization**: The DAG downloads the current champion weights (`best_yolov9s.pt`) from Hugging Face as the pre-trained starting point for retraining.
4.  **Cloud GPU Training**: Training is triggered remotely on a Modal NVIDIA T4 GPU instance (`modal_train.py`). Parameters and final train metrics are logged to **DagsHub (MLflow)**.
5.  **Holdout Evaluation**: The newly trained model is evaluated on a frozen, unseen 500-image holdout set (`data/holdout/`).
6.  **Promotion Gate**: The holdout evaluation score (`holdout_mAP50_95`) is compared against the baseline recorded in `runs/retrain/baseline_mAP.json`. If the new model outperforms the baseline:
    - The new weights and ONNX model are uploaded to the Hugging Face repository under a new commit revision.
    - The local `baseline_mAP.json` is updated with the new score.
7.  **Continuous Deployment (CD)**: The DAG dispatches a GitHub repository dispatch event (`model_promoted`), triggering the Git workflow (`deploy.yml`). The workflow deploys the new model revision to Modal serverless serving.
8.  **Data Flush**: After training (promoted or discarded), all logged inferences are flushed from the Modal Volume so the next cycle trains on clean data.

---

## Getting Started

### Local Setup (Development)
1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
2.  Configure environment variables in a `.env` file (see [dags/setup_readme.md](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/dags/setup_readme.md) for required keys).
3.  Run FastAPI app:
    ```bash
    uvicorn app.main:app --reload
    ```

### Production Deployment to Modal
To manually deploy the serverless serving app directly to Modal:
```bash
modal deploy -m scripts.deploy_modal
```

### Running Airflow Locally
Airflow orchestrates the retraining pipeline locally using Docker Compose:
```bash
docker compose -f docker-compose-airflow.yaml up -d
```
Refer to [dags/setup_readme.md](file:///Users/aimenmalik/development/Projects/signature-detection-pipeline/dags/setup_readme.md) for full setup instructions.

---

## Running Verification

### Local API/Code Tests
Run test suites using:
```bash
python -m pytest
```

### Airflow Retraining DAG Tests
Run the DAG-specific tests inside the Airflow worker container to match the exact runtime environment:
```bash
docker exec -u airflow <worker-container-name> python -m pytest /opt/airflow/project/tests/test_retraining_dag.py -v
```