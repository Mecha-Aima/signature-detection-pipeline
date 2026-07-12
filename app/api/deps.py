# app/api/deps.py
#
# TODO: Implement FastAPI Dependency Injection providers:
# 1. get_predictor: Cache and inject the singleton instance of the YOLOv9Predictor.
#    Must ensure the ONNX model is not re-instantiated on every endpoint request.
# 2. get_mlops_pipeline: Cache and inject the singleton instance of the MLOpsPipeline.
#
# Hint:
# from functools import lru_cache
# @lru_cache()
# def get_predictor():
#     ...
