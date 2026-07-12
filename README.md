# Signo — Signature Detection Pipeline

An end-to-end, production-ready MLOps pipeline for serving a single-class YOLOv9s signature detector model (`assinatura`) using FastAPI and Docker, integrated with automatic inference logging and batch retraining.

---

## Architecture Overview

```
                      +------------------+
                      |    FastAPI Web   |
                      |   Application    |
                      +--------+---------+
                               |
            +------------------+------------------+
            |                                     |
    POST /inference/image                  POST /inference/pdf
            |                                     |
    [Preprocess Image]                      [Rasterize Pages]
            |                                (Concurrent Threads)
            |                                     |
            +------------------+------------------+
                               |
                               v
                       [YOLOv9 Inference]
                         (ONNX Runtime)
                               |
                               v
                    [Extract Predictions]
                               |
                               +------------------+
                               |                  |
                               v                  v
                       [Inference Results]   [Save to Log]
                            (JSON)           (YOLO Format)
                                                  |
                                                  v
                                         [Check Count >= 1000]
                                                  |
                                                  v
                                         [Trigger Retrain]
                                            (Background)
                                                  |
                                                  v
                                          [Log to MLflow]
```

---

## Directory Structure

This project follows a professional MLOps application structure:

*   `app/`: Main FastAPI codebase.
    *   `api/`: Route handlers and endpoint definitions.
    *   `core/`: Model inference wrapper, PDF concurrent processing engine, and the MLOps pipeline coordinator.
    *   `static/`: Light user interface files for client demonstration and manual testing.
*   `data/`: Persistent local storage directories.
    *   `inferences/`: Contains logged images and ground-truth predictions in YOLO format for retraining.
*   `models/`: ONNX weights cache directory.
*   `experiments/`: Directory for epoch records, loss graphs, and metrics CSVs.
*   `mlflow_runs/`: Local MLflow SQLite database and saved model run artifacts.
*   `scripts/`: Automation scripts.
    *   `train.py`: Asynchronous training trigger and weights swap routine.
    *   `simulate_traffic.py`: Utility tool to send parallel endpoint requests to test retraining.
*   `tests/`: Unit and integration test suites using Pytest.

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
*   **Parameters**: `confidence_threshold` (float, range `[0.0, 1.0]`, default `0.5`)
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
*   **Parameters**:
    *   `confidence_threshold` (float, default `0.5`)
    *   `dpi` (int, range `[72, 300]`, default `150`)
*   **Processing**: Uses PyMuPDF (`fitz`) to rasterize pages concurrently via a Python `ThreadPoolExecutor` before running YOLOv9 predictions.
*   **Response**:
    ```json
    {
      "filename": "lease_agreement.pdf",
      "pages": [
        {
          "page_num": 1,
          "boxes": []
        },
        {
          "page_num": 2,
          "boxes": [
            {
              "xyxy": [450, 800, 680, 890],
              "conf": 0.912,
              "cls": 0,
              "label": "assinatura"
            }
          ]
        }
      ]
    }
    ```

---

## MLOps Automated Retraining Loop

1.  Every successful inference run logs the source image to `data/inferences/images/` and the predictions (converted to standard normalized YOLO bounding box annotations: `0 <center_x> <center_y> <width> <height>`) to `data/inferences/labels/`.
2.  Once `1000` unique inferences are accumulated, the pipeline starts a background execution of `scripts/train.py`.
3.  `scripts/train.py` partitions the accumulated dataset, executes model retraining, logs parameters/artifacts to the MLflow tracking registry, exports new ONNX weights, and copies them to the deployment directory (`models/best_yolov9s.onnx`).
4.  Once the model swap succeeds, the new ONNX session is dynamically reloaded by the API services.

---

## Getting Started

### Local Setup (Development)
1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
2.  Run FastAPI app:
    ```bash
    uvicorn app.main:app --reload
    ```
3.  Open UI client at `http://localhost:8000/`.

### Deployment via Docker Compose (Production)
Run the application along with the MLflow tracking server using:
```bash
docker compose up --build
```
*   **FastAPI Endpoint**: `http://localhost:8000/`
*   **MLflow Dashboard**: `http://localhost:5000/`

---

## Running Verification

Run test suites using:
```bash
python -m pytest
```