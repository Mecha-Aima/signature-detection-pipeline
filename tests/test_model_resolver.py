from pathlib import Path

from app.config import Settings
from app.core.model_resolver import resolve_model_path


def test_resolve_model_path_downloads_exact_revision(monkeypatch, tmp_path):
    calls = {}
    downloaded = tmp_path / "cache" / "best_yolov9s.onnx"
    downloaded.parent.mkdir()
    downloaded.write_bytes(b"onnx")

    def fake_download(**kwargs):
        calls.update(kwargs)
        return str(downloaded)

    monkeypatch.setattr("app.core.model_resolver.hf_hub_download", fake_download)
    settings = Settings(
        SIGNO_MODEL_PATH=tmp_path / "missing.onnx",
        HF_REPO_ID="owner/model",
        HF_MODEL_FILE="best_yolov9s.onnx",
        HF_TOKEN="hf-token",
        SIGNO_MODEL_REVISION="abc123",
        SIGNO_MODEL_CACHE_DIR=tmp_path / "cache",
    )

    resolved = resolve_model_path(settings)

    assert resolved == downloaded
    assert calls["repo_id"] == "owner/model"
    assert calls["filename"] == "best_yolov9s.onnx"
    assert calls["revision"] == "abc123"
    assert calls["token"] == "hf-token"


def test_resolve_model_path_uses_existing_local_file(tmp_path):
    local_model = tmp_path / "model.onnx"
    local_model.write_bytes(b"onnx")
    settings = Settings(SIGNO_MODEL_PATH=local_model, HF_REPO_ID=None)

    assert resolve_model_path(settings) == local_model
