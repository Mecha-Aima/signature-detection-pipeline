from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.deps import get_mlops_pipeline, get_predictor
from app.api.endpoints import router as api_router

app = FastAPI(title="Signo Signature Detection Pipeline")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)

static_dir = Path(__file__).resolve().parents[0] / "static"
app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")


@app.on_event("startup")
def startup_event() -> None:
    # Warm up dependencies so the ONNX model session is created once.
    predictor = get_predictor()
    _ = predictor.session
    _ = get_mlops_pipeline()


@app.on_event("shutdown")
def shutdown_event() -> None:
    # Nothing specific to clean up currently, but hook exists for future resources.
    pass


app.include_router(api_router)
