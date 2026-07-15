from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    SIGNO_MODEL_PATH: Path = Path("models/best_yolov9s.onnx")
    HF_REPO_ID: str | None = "Netsol-Interns/signo-signature-detection-model"
    HF_MODEL_FILE: str = "best_yolov9s.onnx"
    HF_TOKEN: str | None = None
    SIGNO_MODEL_REVISION: str | None = None
    SIGNO_MODEL_CACHE_DIR: Path = Path("models")
    SIGNO_MAX_UPLOAD_MB: int = 50
    SIGNO_DEFAULT_CONFIDENCE_THRESHOLD: float = 0.5
    SIGNO_DEFAULT_DPI: int = 150
    SIGNO_MODAL_CPU_CORES: int = 2
    DATA_DIR: Path = Path("data")
    MLFLOW_TRACKING_URI: str = f"sqlite:///{PROJECT_ROOT}/mlflow_runs/mlflow.db"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
