import io

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from PIL import Image

from app.api.deps import get_mlops_pipeline, get_predictor
from app.core.pipeline import MLOpsPipeline
from app.core.model import YOLOv9Predictor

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


def _process_page_pipeline(
    page_num: int,
    pdf_bytes: bytes,
    dpi: int,
    predictor: YOLOv9Predictor,
    pipeline: MLOpsPipeline,
    confidence_threshold: float,
) -> dict:
    from app.core.pdf import rasterize_page_to_pil
    image = rasterize_page_to_pil(pdf_bytes, page_num, dpi)
    detections = predictor.predict(image, confidence_threshold=confidence_threshold)
    pipeline.log_inference(image, detections)
    return {"page_num": page_num + 1, "boxes": detections}


# PDF endpoint disabled to keep runtime image lean; keep implementation for future use.
# @router.post("/inference/pdf")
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
        import fitz
        with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
            page_count = document.page_count
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Unable to read uploaded PDF") from exc

    if page_count == 0:
        return {
            "filename": file.filename,
            "pages": [],
        }

    from concurrent.futures import ThreadPoolExecutor, as_completed
    max_workers = min(4, page_count)
    pages = []

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    _process_page_pipeline,
                    page_num,
                    pdf_bytes,
                    dpi,
                    predictor,
                    pipeline,
                    confidence_threshold,
                )
                for page_num in range(page_count)
            ]
            for future in as_completed(futures):
                pages.append(future.result())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed during concurrent PDF processing: {exc}") from exc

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

