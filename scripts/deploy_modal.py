import os
from pathlib import Path
import modal

# Resolve paths relative to this script
project_root = Path(__file__).resolve().parents[1]
dotenv_path = project_root / ".env"
dockerfile_path = project_root / "Dockerfile"

# Build the remote container environment from the local Dockerfile
image = (
    modal.Image.from_dockerfile(dockerfile_path)
    .env({"PYTHONPATH": "/home/appuser/.local/lib/python3.11/site-packages"})
)

app = modal.App("signature-detection-pipeline")

secrets = []
if dotenv_path.exists():
    secrets.append(modal.Secret.from_dotenv(path=project_root))
else:
    # Fallback to local environment variables if .env file is not present
    secrets.append(modal.Secret.from_dict(dict(os.environ)))

@app.function(
    image=image,
    secrets=secrets,
    cpu=2.0,
    memory=1536,
    scaledown_window=180,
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
