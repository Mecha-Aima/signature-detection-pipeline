---
license: gpl-3.0
tags:
- object-detection
- onnx
- yolov9
- signature-detection
datasets:
- aimen-ameer/signature-detection-dataset
metrics:
- precision
- recall
- mAP50
- mAP50-95
---

# YOLOv9s Signature Detection Model

This is a YOLOv9s object detection model fine-tuned for detecting handwritten signatures in documents. It has been exported to ONNX format for efficient CPU/GPU inference.

## Model Description

- **Model Type:** YOLOv9s (ONNX format)
- **Task:** Object Detection (Single class: `assinatura` / signature)
- **Dataset:** [aimen-ameer/signature-detection-dataset](https://huggingface.co/datasets/aimen-ameer/signature-detection-dataset)
- **Language(s):** English, Portuguese (class label `assinatura`)

## Performance & Evaluation

The model was trained for 30 epochs. Below is the performance summary of the best epoch (Epoch 30):

| Metric | Value |
| --- | --- |
| **Precision** | 82.34% |
| **Recall** | 85.19% |
| **mAP@50** | 98.87% |
| **mAP@50-95** | 82.34% |

### Training History

| Epoch | Train Box Loss | Train Cls Loss | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 1.0200 | 0.5127 | 77.16% | 81.24% | 98.45% | 77.16% |
| 20 | 0.7452 | 0.3533 | 81.07% | 84.25% | 98.82% | 81.07% |
| 30 | 0.5890 | 0.2713 | 82.34% | 85.19% | 98.87% | 82.34% |

## Inference Speed

Evaluation runs on a CPU environment (standard benchmarking):
- **Preprocess Speed:** ~1.75 ms / image
- **Inference Speed:** ~12.11 ms / image
- **Postprocess Speed:** ~6.87 ms / image
- **Total Pipeline Latency:** ~22.11 ms / image

## How to Use

You can load and run this model using the `onnxruntime` library in Python:

```python
import onnxruntime
import numpy as np
from PIL import Image

# Initialize runtime session
session = onnxruntime.InferenceSession(
    "best_yolov9s.onnx", 
    providers=["CPUExecutionProvider"]
)

# Model expects input shape (1, 3, 640, 640) normalized to [0.0, 1.0]
# Input name is typically 'images', and outputs are 'output0'
input_name = session.get_inputs()[0].name
output_names = [out.name for out in session.get_outputs()]

# Run inference
# outputs = session.run(output_names, {input_name: preprocessed_image_tensor})
```
