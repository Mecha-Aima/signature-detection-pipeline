import io
import pytest

def test_health_check(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "logged_inferences" in data
    assert "is_retraining_in_progress" in data

def test_image_inference_success(client, mock_image):
    img_bytes = io.BytesIO()
    mock_image.save(img_bytes, format="JPEG")
    img_bytes.seek(0)

    files = {"file": ("test.jpg", img_bytes, "image/jpeg")}
    response = client.post("/api/v1/inference/image?confidence_threshold=0.5", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "test.jpg"
    assert "boxes" in data
    assert isinstance(data["boxes"], list)
    assert len(data["boxes"]) == 1
    assert data["boxes"][0]["label"] == "assinatura"

def test_pdf_inference_success(client, mock_pdf):
    files = {"file": ("test.pdf", mock_pdf, "application/pdf")}
    response = client.post("/api/v1/inference/pdf?confidence_threshold=0.5&dpi=150", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "test.pdf"
    assert "pages" in data
    assert len(data["pages"]) == 2
    for page in data["pages"]:
        assert "page_num" in page
        assert "boxes" in page
        assert isinstance(page["boxes"], list)
        assert len(page["boxes"]) == 1
        assert page["boxes"][0]["label"] == "assinatura"

def test_validation_errors(client):
    files = {"file": ("test.txt", b"hello world", "text/plain")}
    response = client.post("/api/v1/inference/pdf", files=files)
    assert response.status_code == 400
