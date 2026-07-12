# app/api/endpoints.py
#
# TODO: Implement REST API Endpoints:
#
# 1. GET /health:
#    - Health check returning JSON with status ("healthy", "error").
#    - Include pipeline metadata (total logged inferences, whether retraining is in progress).
#
# 2. POST /inference/image:
#    - Payload: Multipart/form-data upload file (image).
#    - Parameters: confidence_threshold (float, default 0.5).
#    - Steps:
#      - Open and preprocess the uploaded image.
#      - Run signature detection using the YOLOv9 ONNX session.
#      - Parse outputs to return signature detections (xyxy corners, confidence score, class index, class name 'assinatura').
#      - Log the image and predictions into the MLOpsPipeline workspace for retraining.
#      - Return JSON matching the contract: {"filename": str, "boxes": [{"xyxy": [x1, y1, x2, y2], "conf": float, "cls": 0, "label": "assinatura"}]}
#
# 3. POST /inference/pdf:
#    - Payload: Multipart/form-data upload file (pdf).
#    - Parameters: confidence_threshold (float), dpi (int, default 150).
#    - Steps:
#      - Read PDF bytes.
#      - Rasterize all pages concurrently using PyMuPDF and ThreadPoolExecutor.
#      - Iterate pages and run the ONNX model to detect signatures.
#      - Log each page image and its detections into the MLOpsPipeline workspace.
#      - Return JSON grouping results by page: {"filename": str, "pages": [{"page_num": int, "boxes": [...]}]}
#
# Hint:
# from fastapi import APIRouter
# router = APIRouter()
