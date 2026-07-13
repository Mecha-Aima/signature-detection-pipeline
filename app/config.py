from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    SIGNO_MODEL_PATH: Path = Path("models/best_yolov9s.onnx")
    SIGNO_MAX_UPLOAD_MB: int = 50
    SIGNO_DEFAULT_CONFIDENCE_THRESHOLD: float = 0.5
    SIGNO_DEFAULT_DPI: int = 150
    SIGNO_MODAL_CPU_CORES: int = 2
    DATA_DIR: Path = Path("data")
    MLFLOW_TRACKING_URI: str = "file:///tmp/mlruns"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )
