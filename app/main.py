from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.deps import get_mlops_pipeline, get_predictor
from app.api.endpoints import router as api_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up dependencies so the ONNX model session is created once.
    predictor_factory = app.dependency_overrides.get(get_predictor, get_predictor)
    pipeline_factory = app.dependency_overrides.get(get_mlops_pipeline, get_mlops_pipeline)
    predictor = predictor_factory()
    _ = getattr(predictor, "session", None)
    _ = pipeline_factory()
    yield


app = FastAPI(title="Signo Signature Detection Pipeline", lifespan=lifespan)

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
