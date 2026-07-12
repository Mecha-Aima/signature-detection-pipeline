import io

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from PIL import Image

from app.api.deps import get_mlops_pipeline, get_predictor
from app.core.pipeline import MLOpsPipeline
from app.core.model import YOLOv9Predictor
from app.core.pdf import process_pdf_to_images_concurrently

router = APIRouter(prefix="/api/v1")

SIGNATURE_LABEL = "assinatura"
SIGNATURE_CLASS_INDEX = 0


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
        images = process_pdf_to_images_concurrently(pdf_bytes, dpi=dpi)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Unable to read/rasterize uploaded PDF") from exc

    pages = []
    for page_num_zero_indexed, image in enumerate(images):
        detections = predictor.predict(image, confidence_threshold=confidence_threshold)
        pipeline.log_inference(image, detections)
        pages.append({"page_num": page_num_zero_indexed + 1, "boxes": detections})

    return {
        "filename": file.filename,
        "pages": pages,
    }
