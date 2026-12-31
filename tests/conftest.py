import fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.api.deps import get_predictor, get_mlops_pipeline
from app.core.pipeline import MLOpsPipeline

class MockYOLOv9Predictor:
    def __init__(self, model_path=None, cpu_cores=None):
        pass

    def predict(self, image: Image.Image, confidence_threshold: float) -> list[dict]:
        return [
            {
                "xyxy": [10.0, 20.0, 100.0, 200.0],
                "conf": 0.95,
                "cls": 0,
                "label": "assinatura",
            }
        ]

@pytest.fixture
def mock_predictor():
    return MockYOLOv9Predictor()

@pytest.fixture
def mock_pipeline(tmp_path):
    # Use a temporary folder for inferences logging to keep test runs clean
    return MLOpsPipeline(
        inferences_dir=tmp_path,
        retrain_batch_size=10,
        mlflow_uri="",  # Disable MLflow tracking during tests
        experiment_name="test_signo",
    )

@pytest.fixture
def client(mock_predictor, mock_pipeline):
    # Override dependencies
    app.dependency_overrides[get_predictor] = lambda: mock_predictor
    app.dependency_overrides[get_mlops_pipeline] = lambda: mock_pipeline
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()

@pytest.fixture
def mock_image():
    # Return a 100x100 white PIL Image
    return Image.new("RGB", (100, 100), color="white")



@pytest.fixture
def mock_pdf():
    # Create a 2-page dummy PDF using PyMuPDF (fitz)
    doc = fitz.open()
    for _ in range(2):
        page = doc.new_page(width=200, height=200)
        rect = fitz.Rect(50, 50, 150, 150)
        page.draw_rect(rect, color=(1, 0, 0), fill=(0, 1, 0))
    pdf_bytes = doc.write()
    doc.close()
    return pdf_bytes
