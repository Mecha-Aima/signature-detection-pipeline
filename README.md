# Signo — Signature Detection Pipeline

An end-to-end, production-ready MLOps pipeline for serving a single-class YOLOv9s signature detector model (`assinatura`). Built with FastAPI, containerized with Docker, and deployed serverless on **Modal**. Retraining is automated via **Apache Airflow** on GPU cloud runners, integrated with **DagsHub (MLflow)** for tracking and **Hugging Face** for model versioning and registry.

**Demo:** [watch the walkthrough](VIDEO_LINK)

---

## Model and Data

*   **Model**: YOLOv9s trained to find one class, `assinatura` (signature), exported to ONNX and served with ONNX Runtime on CPU. The model card reports mAP@50 of 98.90% and mAP@50-95 of 82.51%.
*   **Dataset**: derived from the `val/` split of [assinaturas-yolo-sintetico-v2](https://www.kaggle.com/datasets/josefreitasalvesneto/assinaturas-yolo-sintetico-v2) by José Freitas Alves Neto on Kaggle (Apache-2.0): synthetic document pages with signatures, in YOLO format. It is re-hosted on Hugging Face so each training run can pin a dataset version.

---

## Architecture Overview

```
                      +-------------------+
                      |   FastAPI App     |
                      | (Serverless/Modal)|
                      +--------+----------+
                               |
        POST /api/v1/inference/image | /pdf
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
    *   `api/`: Route handlers and endpoint definitions (e.g., [endpoints.py](app/api/endpoints.py)).
    *   `core/`: Core predictor wrappers ([model.py](app/core/model.py)), model downloader ([model_resolver.py](app/core/model_resolver.py)), and MLOps logging ([pipeline.py](app/core/pipeline.py)).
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
*   **Method**: `POST`
*   **Path**: `/api/v1/inference/pdf`
*   **Headers**: `Content-Type: multipart/form-data`
*   **Parameters**: `confidence_threshold` (float, default `0.5`), `dpi` (int, 72–300, default `150`)
*   **Behavior**: each page is rasterized with PyMuPDF and run through the detector, up to 4 pages in parallel.
*   **Response Contract**:
    ```json
    {
      "filename": "contract.pdf",
      "pages": [
        {"page_num": 1, "boxes": []},
        {"page_num": 2, "boxes": [{"xyxy": [88, 610, 260, 668], "conf": 0.91, "cls": 0, "label": "assinatura"}]}
      ]
    }
    ```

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
2.  Configure environment variables in a `.env` file:
    *   `HF_TOKEN`: read token for the model repo, needed only when `models/best_yolov9s.onnx` isn't present locally (the app then downloads it).
    *   `MLFLOW_TRACKING_URI`, `DAGSHUB_USERNAME`, `DAGSHUB_REPO`, `DAGSHUB_TOKEN`, `MLFLOW_EXPERIMENT`: MLflow tracking on DagsHub.
    *   Airflow's own keys are in [dags/setup_readme.md](dags/setup_readme.md).
3.  Run FastAPI app and open http://localhost:8000 for the upload UI or http://localhost:8000/docs for the API:
    ```bash
    uvicorn app.main:app --reload
    ```

### Production Deployment to Modal
Every push to `main` that touches the app, the Dockerfile or the deploy script builds the image and deploys it through GitHub Actions (`.github/workflows/deploy.yml`). To deploy by hand:
```bash
DOCKERHUB_REPOSITORY=<user>/<repo> modal deploy -m scripts.deploy_modal
```
The deploy pulls the serving image from Docker Hub and passes the app only the variables it reads (listed in `APP_ENV` in `scripts/deploy_modal.py`), never the whole `.env`.

### Running Airflow Locally
Airflow orchestrates the retraining pipeline locally using Docker Compose:
```bash
docker compose -f docker-compose-airflow.yaml up -d
```
Refer to [dags/setup_readme.md](dags/setup_readme.md) for full setup instructions.

---

## Running Verification

### Local API/Code Tests
Run test suites using (the DAG test runs inside Airflow, see below):
```bash
python -m pip install -r requirements-dev.txt
python -m pytest --ignore=tests/test_retraining_dag.py
```

### Airflow Retraining DAG Tests
Run the DAG-specific tests inside the Airflow worker container to match the exact runtime environment:
```bash
docker exec -u airflow <worker-container-name> python -m pytest /opt/airflow/project/tests/test_retraining_dag.py -v
```