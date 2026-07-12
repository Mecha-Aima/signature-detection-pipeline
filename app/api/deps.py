# app/api/deps.py
#
# TODO: Implement FastAPI Dependency Injection providers:
# 1. get_predictor: Cache and inject the singleton instance of the YOLOv9Predictor.
#    Must ensure the ONNX model is not re-instantiated on every endpoint request.
# 2. get_mlops_pipeline: Cache and inject the singleton instance of the MLOpsPipeline.
#
# Hint:
# from functools import lru_cache
# @lru_cache()
# def get_predictor():
#     ...
from functools import lru_cache
from pathlib import Path

from app.config import Settings
from app.core.model import YOLOv9Predictor
from app.core.pipeline import MLOpsPipeline


@lru_cache()
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


@lru_cache()
def get_predictor() -> YOLOv9Predictor:
    """Return a singleton YOLOv9 predictor instance for the API."""
    settings = get_settings()
    return YOLOv9Predictor(
        model_path=settings.SIGNO_MODEL_PATH,
        cpu_cores=settings.SIGNO_MODAL_CPU_CORES,
    )


@lru_cache()
def get_mlops_pipeline() -> MLOpsPipeline:
    """Return a singleton MLOps pipeline instance for inference logging."""
    settings = get_settings()
    inferences_dir = Path(settings.DATA_DIR) / "inferences"
    return MLOpsPipeline(
        inferences_dir=inferences_dir,
        mlflow_uri=settings.MLFLOW_TRACKING_URI,
        experiment_name="signo",
    )