from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import onnxruntime
from PIL import Image

SIGNATURE_CLASS_INDEX = 0
SIGNATURE_LABEL = "assinatura"
TARGET_SIZE = 640


class YOLOv9Predictor:
    def __init__(self, model_path: str, cpu_cores: int = 2):
        self.model_path = Path(model_path)
        session_options = onnxruntime.SessionOptions()
        session_options.intra_op_num_threads = cpu_cores
        session_options.inter_op_num_threads = cpu_cores
        session_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = onnxruntime.InferenceSession(
            str(self.model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]

    def preprocess(self, image: Image.Image) -> Tuple[np.ndarray, Tuple[int, int]]:
        image = image.convert("RGB")
        original_width, original_height = image.size

        ratio = min(TARGET_SIZE / original_width, TARGET_SIZE / original_height)
        resized_width = int(round(original_width * ratio))
        resized_height = int(round(original_height * ratio))

        resized_image = image.resize((resized_width, resized_height), Image.BILINEAR)
        letterboxed = Image.new("RGB", (TARGET_SIZE, TARGET_SIZE), (114, 114, 114))
        pad_x = (TARGET_SIZE - resized_width) // 2
        pad_y = (TARGET_SIZE - resized_height) // 2
        letterboxed.paste(resized_image, (pad_x, pad_y))

        tensor = np.asarray(letterboxed, dtype=np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        return tensor, (original_width, original_height)

    def postprocess(
        self,
        outputs: list,
        original_size: tuple[int, int],
        confidence_threshold: float,
    ) -> list[dict]:
        raw_output = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        if isinstance(raw_output, (list, tuple)):
            raw_output = raw_output[0]

        raw = np.asarray(raw_output)
        if raw.ndim == 3 and raw.shape[0] == 1:
            raw = raw[0]

        if raw.ndim == 2 and raw.shape[0] <= 6 and raw.shape[1] > 1000:
            raw = raw.transpose(1, 0)

        if raw.size == 0 or raw.ndim != 2 or raw.shape[1] < 5:
            return []

        boxes = raw[:, :4].astype(np.float32)
        scores = None
        classes = np.zeros((raw.shape[0],), dtype=int)

        def _sigmoid(x: np.ndarray) -> np.ndarray:
            return 1.0 / (1.0 + np.exp(-x))

        def _softmax(x: np.ndarray) -> np.ndarray:
            x_max = np.max(x, axis=1, keepdims=True)
            e_x = np.exp(x - x_max)
            return e_x / (np.sum(e_x, axis=1, keepdims=True) + 1e-8)

        # Heuristic parsing of common YOLO ONNX outputs
        if raw.shape[1] >= 6:
            # Possible formats:
            # [x, y, w, h, obj_score, cls_score] OR
            # [x1, y1, x2, y2, score, cls]
            # or [x, y, w, h, obj, ...class_logits]
            xyxy_format = False

            if raw.shape[1] == 6 and np.all(raw[:, 2] > raw[:, 0]) and np.all(raw[:, 3] > raw[:, 1]):
                # Could be xyxy with a score at col 4
                candidate_scores = raw[:, 4]
                # if candidate_scores look like probabilities, accept
                if np.nanmax(candidate_scores) <= 1.0:
                    boxes = raw[:, :4]
                    scores = candidate_scores
                    # interpret col 5 as class index if integer-like
                    col5 = raw[:, 5]
                    if np.all(np.isfinite(col5)) and np.allclose(col5, col5.astype(int)):
                        classes = col5.astype(int)
                    xyxy_format = True

            if scores is None:
                # General case: treat col4 as objectness and the rest as class scores/logits
                objectness = raw[:, 4]
                if raw.shape[1] == 6:
                    # single class score or class index
                    col5 = raw[:, 5]
                    if np.allclose(col5, col5.astype(int)):
                        # col5 is class index
                        classes = col5.astype(int)
                        # objectness may already be a probability
                        if np.nanmax(objectness) > 1.0:
                            objectness = _sigmoid(objectness)
                        scores = objectness
                    else:
                        # col5 is a class score/logit
                        class_score = col5
                        if np.nanmax(objectness) > 1.0:
                            objectness = _sigmoid(objectness)
                        if np.nanmax(class_score) > 1.0:
                            class_score = _sigmoid(class_score)
                        scores = objectness * class_score
                        classes = np.zeros(raw.shape[0], dtype=int)
                else:
                    # multiple class logits
                    class_scores = raw[:, 5:]
                    # convert logits to probabilities if values exceed 1.0
                    if np.nanmax(class_scores) > 1.0:
                        class_probs = _softmax(class_scores)
                    else:
                        class_probs = class_scores
                    best_cls = np.argmax(class_probs, axis=1)
                    best_scores = class_probs[np.arange(class_probs.shape[0]), best_cls]
                    if np.nanmax(objectness) > 1.0:
                        objectness = _sigmoid(objectness)
                    scores = objectness * best_scores
                    classes = best_cls
        elif raw.shape[1] == 5:
            # [x1, y1, x2, y2, score] (the model outputs xyxy coordinates)
            xyxy_format = True
            scores = raw[:, 4]
        else:
            return []

        if scores is None:
            return []

        # Ensure scores are in [0,1]
        if np.nanmax(scores) > 1.0 or np.nanmin(scores) < 0.0:
            scores = 1.0 / (1.0 + np.exp(-scores))

        valid_idx = scores >= confidence_threshold
        boxes = boxes[valid_idx]
        scores = scores[valid_idx]
        classes = classes[valid_idx]

        if boxes.size == 0:
            return []

        if not xyxy_format:
            boxes = self._xywh_to_xyxy(boxes)

        boxes = self._scale_boxes(boxes, original_size)
        keep_indices = self._non_max_suppression(boxes, scores)

        detections = []
        for index in keep_indices:
            x1, y1, x2, y2 = boxes[index]
            detections.append(
                {
                    "xyxy": [
                        float(max(0.0, x1)),
                        float(max(0.0, y1)),
                        float(max(0.0, x2)),
                        float(max(0.0, y2)),
                    ],
                    "conf": float(scores[index]),
                    "cls": int(classes[index]) if classes is not None else SIGNATURE_CLASS_INDEX,
                    "label": SIGNATURE_LABEL,
                }
            )

        return detections

    def predict(self, image: Image.Image, confidence_threshold: float) -> list[dict]:
        tensor, original_size = self.preprocess(image)
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        return self.postprocess(outputs, original_size, confidence_threshold)

    @staticmethod
    def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
        x_center = boxes[:, 0]
        y_center = boxes[:, 1]
        width = boxes[:, 2]
        height = boxes[:, 3]
        x1 = x_center - width / 2.0
        y1 = y_center - height / 2.0
        x2 = x_center + width / 2.0
        y2 = y_center + height / 2.0
        return np.stack([x1, y1, x2, y2], axis=1)

    @staticmethod
    def _scale_boxes(boxes: np.ndarray, original_size: tuple[int, int]) -> np.ndarray:
        orig_w, orig_h = original_size
        ratio = min(TARGET_SIZE / orig_w, TARGET_SIZE / orig_h)
        pad_x = (TARGET_SIZE - orig_w * ratio) / 2.0
        pad_y = (TARGET_SIZE - orig_h * ratio) / 2.0

        if np.max(boxes) <= 1.0:
            boxes = boxes * TARGET_SIZE

        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / ratio
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / ratio

        boxes[:, 0] = np.clip(boxes[:, 0], 0.0, orig_w)
        boxes[:, 1] = np.clip(boxes[:, 1], 0.0, orig_h)
        boxes[:, 2] = np.clip(boxes[:, 2], 0.0, orig_w)
        boxes[:, 3] = np.clip(boxes[:, 3], 0.0, orig_h)
        return boxes

    @staticmethod
    def _non_max_suppression(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> list[int]:
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]

        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []

        while order.size > 0:
            index = int(order[0])
            keep.append(index)
            if order.size == 1:
                break

            xx1 = np.maximum(x1[index], x1[order[1:]])
            yy1 = np.maximum(y1[index], y1[order[1:]])
            xx2 = np.minimum(x2[index], x2[order[1:]])
            yy2 = np.minimum(y2[index], y2[order[1:]])

            inter_w = np.maximum(0.0, xx2 - xx1)
            inter_h = np.maximum(0.0, yy2 - yy1)
            inter_area = inter_w * inter_h

            union_area = areas[index] + areas[order[1:]] - inter_area
            ious = np.zeros_like(inter_area)
            valid_union = union_area > 0
            ious[valid_union] = inter_area[valid_union] / union_area[valid_union]

            order = order[1:][ious <= iou_threshold]

        return keep
