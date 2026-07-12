# app/config.py
#
# TODO: Define settings configuration using Pydantic BaseSettings and SettingsConfigDict:
# 1. SIGNO_MODEL_PATH: Path to the YOLOv9s ONNX model.
# 2. SIGNO_MAX_UPLOAD_MB: Maximum file upload limit in MB (default 50).
# 3. SIGNO_DEFAULT_CONFIDENCE_THRESHOLD: Standard confidence filter threshold (default 0.5).
# 4. SIGNO_DEFAULT_DPI: DPI for PDF rasterization (default 150).
# 5. SIGNO_MODAL_CPU_CORES: Number of CPU threads/cores for ONNX inference session (default 2).
# 6. DATA_DIR: Target folder for saving inference image and label files for retraining.
# 7. MLFLOW_TRACKING_URI: URI to log runs to the local MLflow tracking server.
#
# Hint:
# from pydantic_settings import BaseSettings
# class Settings(BaseSettings):
#     ...
