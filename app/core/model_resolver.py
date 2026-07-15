from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download

from app.config import Settings


def resolve_model_path(settings: Settings) -> Path:
    """Return a local ONNX path, downloading the requested HF revision if needed."""
    local_model = Path(settings.SIGNO_MODEL_PATH)
    should_download = bool(settings.HF_REPO_ID) and (
        bool(settings.SIGNO_MODEL_REVISION) or not local_model.exists()
    )

    if not should_download:
        return local_model

    cache_dir = Path(settings.SIGNO_MODEL_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    downloaded_path = hf_hub_download(
        repo_id=settings.HF_REPO_ID,
        filename=settings.HF_MODEL_FILE,
        revision=settings.SIGNO_MODEL_REVISION or "main",
        token=settings.HF_TOKEN or None,
        local_dir=cache_dir,
    )
    return Path(downloaded_path)
