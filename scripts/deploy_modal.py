import os

from dotenv import load_dotenv
load_dotenv()

import modal

model_revision = os.environ.get("SIGNO_MODEL_REVISION") or os.environ.get("MODEL_REVISION")

dockerhub_repository = os.environ["DOCKERHUB_REPOSITORY"]
image_tag = os.environ.get("IMAGE_TAG", "prod")

# Pull the pre-built serving image from Docker Hub
image = (
    modal.Image.from_registry(f"{dockerhub_repository}:{image_tag}")
    .env({
        "PYTHONPATH": "/home/appuser/.local/lib/python3.11/site-packages",
        "SIGNO_MODEL_REVISION": model_revision or "",
        "HF_REPO_ID": os.environ.get("HF_REPO_ID", "Netsol-Interns/signo-signature-detection-model"),
        "HF_MODEL_FILE": os.environ.get("HF_MODEL_FILE", "best_yolov9s.onnx"),
        "SIGNO_MODEL_CACHE_DIR": "/app/models",
        "DATA_DIR": "/data",
    })
)

app = modal.App("signature-detection-pipeline")

# Shared Volume for inference data persistence. The serving app writes
# logged inferences here; Airflow counts them and training reads them.
# Modal's background commits persist writes automatically — no explicit
# commit() calls needed in the serving app.
data_volume = modal.Volume.from_name("signature-detection-data", create_if_missing=True)

# Only what the serving app reads; load_dotenv() above has already merged .env into os.environ.
APP_ENV = [
    "HF_TOKEN",
    "MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT",
    "DAGSHUB_USERNAME", "DAGSHUB_REPO", "DAGSHUB_TOKEN",
    "SIGNO_MAX_UPLOAD_MB", "SIGNO_DEFAULT_CONFIDENCE_THRESHOLD", "SIGNO_DEFAULT_DPI", "SIGNO_MODAL_CPU_CORES",
]
secrets = [modal.Secret.from_dict({k: os.environ[k] for k in APP_ENV if os.environ.get(k)})]

@app.function(
    image=image,
    secrets=secrets,
    cpu=2.0,
    memory=1536,
    scaledown_window=180,
    volumes={"/data": data_volume},
)
@modal.asgi_app()
def fastapi_app():
    import sys
    # Add appuser's site-packages to path because Modal executes as root
    appuser_site = "/home/appuser/.local/lib/python3.11/site-packages"
    if appuser_site not in sys.path:
        sys.path.insert(0, appuser_site)

    # Unload typing_extensions and pydantic modules to resolve conflicts with Modal's pre-loaded libs
    if "typing_extensions" in sys.modules:
        import typing_extensions
        if not hasattr(typing_extensions, "Sentinel"):
            for m in list(sys.modules.keys()):
                if m == "typing_extensions" or m.startswith("pydantic") or m.startswith("fastapi"):
                    sys.modules.pop(m, None)

    # Add /app to path so the application package can be imported
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    from app.main import app as web_app
    return web_app