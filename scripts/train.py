# scripts/train.py
#
# TODO: Implement YOLOv9 model retraining pipeline script:
#
# Script Workflow:
# 1. Parse command-line arguments (e.g. data directory path, epochs, batch size, learning rate).
# 2. Configure MLflow:
#    - Set experiment and start a new run: `mlflow.start_run()`.
#    - Log hyperparameters (epochs, learning rate, confidence thresholds, image count).
# 3. Prepare data:
#    - Generate YOLO-compliant datasets using logged inferences (splitting into train/val).
#    - Create data configuration YAML file for Ultralytics YOLO training.
# 4. Trigger training:
#    - Initialize YOLO model with baseline weights.
#    - Start training: `model.train(data="dataset.yaml", epochs=epochs, ...)`
# 5. Export weights:
#    - Export the newly trained best weights to ONNX format.
# 6. Log metrics and artifacts to MLflow:
#    - Log final metrics (precision, recall, mAP50, mAP50-95).
#    - Log final ONNX file as an artifact: `mlflow.log_artifact(onnx_path)`.
# 7. Update active model:
#    - Move/copy the new ONNX model file to the primary deployment path (`models/best_yolov9s.onnx`).
# 8. Clean up temporary training files and cache.
import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

import mlflow
import yaml
from sklearn.model_selection import train_test_split
from libreyolo import LibreYOLO


SEED = 42
random.seed(SEED)


def parse_args():
    p = argparse.ArgumentParser(description="Retrain the signature detection model on logged inferences.")
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("DATA_DIR", "data/inferences")),
                    help="Directory containing images/ and labels/ subfolders of logged inferences.")
    p.add_argument("--weights", type=Path, default=Path("models/best_yolov9s.pt"),
                    help="Path to the CURRENT fine-tuned checkpoint to continue training from. "
                         "Do NOT point this at vanilla LibreYOLO9s.pt.")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--epochs", type=int, default=15,
                    help="Fewer epochs than the original 30-epoch finetune -- this is a continuation, "
                         "not a from-scratch run, so it converges faster.")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr0", type=float, default=0.001,
                    help="Lower than the original finetune's 0.01 -- see module docstring.")
    p.add_argument("--optimizer", type=str, default="SGD")
    p.add_argument("--work-dir", type=Path, default=Path("runs/retrain"))
    p.add_argument("--deploy-onnx-path", type=Path, default=Path("models/best_yolov9s.onnx"))
    p.add_argument("--deploy-pt-path", type=Path, default=Path("models/best_yolov9s.pt"))
    p.add_argument("--mlflow-uri", type=str, default=os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    p.add_argument("--experiment-name", type=str, default="signature-detection-yolov9s-retrain")
    p.add_argument("--deploy", type=str, default="false", choices=["true", "false"],
                    help="If true, this script swaps the new model into the deployment path itself. "
                         "If false (default), it only trains/exports/logs and prints the new checkpoint "
                         "paths -- the caller (e.g. the Airflow DAG) decides whether to promote it.")
    return p.parse_args()


def prepare_dataset(data_dir: Path, work_dir: Path) -> Path:
    """Split logged inferences into train/val for this retrain cycle and write data.yaml."""
    images_dir = data_dir / "images"
    labels_dir = data_dir / "labels"

    if not images_dir.exists() or not any(images_dir.iterdir()):
        raise RuntimeError(
            f"No logged inference images found in {images_dir}. "
            "This script expects app/core/pipeline.py's log_inference() to have "
            "already populated this directory."
        )

    image_paths = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
    stems = [p.stem for p in image_paths]

    is_positive = [(labels_dir / f"{s}.txt").exists() and (labels_dir / f"{s}.txt").stat().st_size > 0
                   for s in stems]

    train_stems, val_stems = train_test_split(
        stems, test_size=0.2, stratify=is_positive if sum(is_positive) > 1 else None, random_state=SEED,
    )

    dataset_dir = work_dir / "dataset"
    for split_name, split_stems in [("train", train_stems), ("val", val_stems)]:
        img_out = dataset_dir / "images" / split_name
        lbl_out = dataset_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for stem in split_stems:
            src_img = next(images_dir.glob(f"{stem}.*"))
            shutil.copy2(src_img, img_out / src_img.name)
            src_lbl = labels_dir / f"{stem}.txt"
            if src_lbl.exists():
                shutil.copy2(src_lbl, lbl_out / f"{stem}.txt")
            else:
                (lbl_out / f"{stem}.txt").touch()  

    data_yaml_path = dataset_dir / "data.yaml"
    with open(data_yaml_path, "w") as f:
        yaml.safe_dump({
            "path": str(dataset_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "names": {0: "assinatura"},
        }, f)

    print(f"Dataset prepared: {len(train_stems)} train, {len(val_stems)} val -> {data_yaml_path}")
    return data_yaml_path


def main():
    args = parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {args.weights}. Refusing to fall back to vanilla weights -- "
            "this script is only for continuing an existing fine-tune. If this is genuinely the "
            "first-ever training run, use the original notebook workflow instead, then place the "
            f"resulting checkpoint at {args.weights} before running this script again."
        )

    args.work_dir.mkdir(parents=True, exist_ok=True)

    data_yaml_path = prepare_dataset(args.data_dir, args.work_dir)

    params = {
        "base_checkpoint": str(args.weights),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "lr0": args.lr0,
        "optimizer": args.optimizer,
        "seed": SEED,
        "run_type": "continued_finetune",
    }

    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment(args.experiment_name)

    with mlflow.start_run(run_name="yolov9s-retrain") as run:
        mlflow.log_params(params)

        model = LibreYOLO(str(args.weights))  # <-- continues from the finetuned checkpoint, not vanilla
        results = model.train(
            data=str(data_yaml_path),
            imgsz=args.imgsz,
            epochs=args.epochs,
            batch=args.batch,
            lr0=args.lr0,
            optimizer=args.optimizer,
            seed=SEED,
            workers=4,
            project=str(args.work_dir / "runs"),
            name="yolov9s_retrain",
        )

        mlflow.log_metrics({
            "final_loss": results["final_loss"],
            "best_mAP50": results["best_mAP50"],
            "best_mAP50_95": results["best_mAP50_95"],
            "best_epoch": results["best_epoch"],
        })

        best_ckpt = Path(results["best_checkpoint"])
        mlflow.log_artifact(str(best_ckpt), artifact_path="weights")

        onnx_path = Path(model.export(format="onnx"))
        mlflow.log_artifact(str(onnx_path), artifact_path="weights")

        run_id = run.info.run_id
        metrics_summary = {
            "run_id": run_id,
            "best_mAP50": results["best_mAP50"],
            "best_mAP50_95": results["best_mAP50_95"],
            "new_pt_path": str(best_ckpt),
            "new_onnx_path": str(onnx_path),
        }

   
    next_cycle_pt = args.work_dir / "latest_checkpoint.pt"
    shutil.copy2(best_ckpt, next_cycle_pt)
    metrics_summary["next_cycle_checkpoint"] = str(next_cycle_pt)

    if args.deploy == "true":
        args.deploy_pt_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_ckpt, args.deploy_pt_path)
        shutil.copy2(onnx_path, args.deploy_onnx_path)
        metrics_summary["deployed"] = True
        print(f"Deployed directly: {args.deploy_onnx_path}")
    else:
        metrics_summary["deployed"] = False
        print("Training complete. Not deployed -- caller must promote explicitly.")

    print("RESULT_JSON:" + json.dumps(metrics_summary))


if __name__ == "__main__":
    main()
