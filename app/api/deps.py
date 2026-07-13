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
import logging
from functools import lru_cache
from pathlib import Path

from app.config import Settings
from app.core.model import YOLOv9Predictor
from app.core.pipeline import MLOpsPipeline

logger = logging.getLogger("app.api.deps")


@lru_cache()
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


@lru_cache()
def get_predictor() -> YOLOv9Predictor:
    """Return a singleton YOLOv9 predictor instance for the API."""
    settings = get_settings()
    model_path = settings.SIGNO_MODEL_PATH

    if settings.HF_REPO_ID:
        try:
            print(
                f"INFO:     Attempting to download model '{settings.HF_MODEL_FILE}' from Hugging Face repo '{settings.HF_REPO_ID}'...",
                flush=True,
            )
            from huggingface_hub import hf_hub_download
            
            # Resolve directory for downloading the model
            local_dir = model_path.parent
            local_dir.mkdir(parents=True, exist_ok=True)
            
            # Download model from Hugging Face Hub
            downloaded_path = hf_hub_download(
                repo_id=settings.HF_REPO_ID,
                filename=settings.HF_MODEL_FILE,
                local_dir=str(local_dir),
            )
            model_path = Path(downloaded_path)
            print(f"INFO:     Successfully loaded model from Hugging Face: {model_path}", flush=True)
        except Exception as e:
            print(
                f"WARNING:  Download from Hugging Face failed: {e}. Checking for local model fallback at {model_path}",
                flush=True,
            )
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Model path {model_path} does not exist and download from Hugging Face "
                    f"failed (Repo: {settings.HF_REPO_ID}, File: {settings.HF_MODEL_FILE}): {e}"
                )

    return YOLOv9Predictor(
        model_path=model_path,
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