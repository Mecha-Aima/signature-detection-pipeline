from concurrent.futures import ThreadPoolExecutor, as_completed
import io

import fitz
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from PIL import Image

from app.api.deps import get_mlops_pipeline, get_predictor
from app.core.pipeline import MLOpsPipeline
from app.core.model import YOLOv9Predictor

router = APIRouter(prefix="/api/v1")

SIGNATURE_LABEL = "assinatura"
SIGNATURE_CLASS_INDEX = 0
MAX_PDF_WORKERS = 4


@router.get("/health")
def health_check(pipeline: MLOpsPipeline = Depends(get_mlops_pipeline)) -> dict:
    is_training = getattr(pipeline, "is_training", False)
    status = "healthy" if pipeline else "error"
    return {
        "status": status,
        "logged_inferences": pipeline.count_logged_inferences(),
        "is_retraining_in_progress": bool(is_training),
    }


@router.post("/inference/image")
async def inference_image(
    file: UploadFile = File(...),
    confidence_threshold: float = Query(0.5, ge=0.0, le=1.0),
    predictor: YOLOv9Predictor = Depends(get_predictor),
    pipeline: MLOpsPipeline = Depends(get_mlops_pipeline),
) -> dict:
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Unable to open uploaded image") from exc

    detections = predictor.predict(image, confidence_threshold=confidence_threshold)
    pipeline.log_inference(image, detections)

    return {
        "filename": file.filename,
        "boxes": detections,
    }


def _render_pdf_page(page_number: int, pdf_bytes: bytes, dpi: int) -> tuple[int, Image.Image]:
    with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
        page = document.load_page(page_number)
        matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
        pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB, alpha=False)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        return page_number + 1, image


@router.post("/inference/pdf")
async def inference_pdf(
    file: UploadFile = File(...),
    confidence_threshold: float = Query(0.5, ge=0.0, le=1.0),
    dpi: int = Query(150, ge=72, le=300),
    predictor: YOLOv9Predictor = Depends(get_predictor),
    pipeline: MLOpsPipeline = Depends(get_mlops_pipeline),
) -> dict:
    if not file.filename.lower().endswith(".pdf") and file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Uploaded file must be a PDF")

    try:
        pdf_bytes = await file.read()
        with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
            page_count = document.page_count
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Unable to read uploaded PDF") from exc

    pages = []
    worker_count = min(MAX_PDF_WORKERS, max(1, page_count))

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(_render_pdf_page, page_number, pdf_bytes, dpi): page_number
            for page_number in range(page_count)
        }

        for future in as_completed(futures):
            try:
                page_num, image = future.result()
            except Exception as exc:
                raise HTTPException(status_code=500, detail="Failed to rasterize PDF page") from exc

            detections = predictor.predict(image, confidence_threshold=confidence_threshold)
            pipeline.log_inference(image, detections)
            pages.append({"page_num": page_num, "boxes": detections})

    pages.sort(key=lambda item: item["page_num"])

    return {
        "filename": file.filename,
        "pages": pages,
    }

@router.post("/admin/reload-model")
def reload_model() -> dict:
  
    get_predictor.cache_clear()
    predictor = get_predictor()  # forces a fresh YOLOv9Predictor load from the current file on disk
    return {"status": "reloaded", "model_path": str(predictor.model_path)}

