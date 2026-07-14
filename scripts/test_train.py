from libreyolo import LibreYOLO

model = LibreYOLO("models/best_yolov9s.pt")

results = model.train(
    data="runs/retrain_dataset/dataset.yaml",
    epochs=1,
    batch=2,
    imgsz=640,
    project="runs/train",
    name="debug",
    exist_ok=True,
)

print("\nTraining Results:")
print(results)

onnx_path = model.export(format="onnx")

print("\nExported ONNX:")
print(onnx_path)