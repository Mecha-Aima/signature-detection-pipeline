import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

from app.core.mlflow_rest import (
    configure_mlflow,
    start_run,
    log_params,
    log_metrics,
    log_artifact,
    register_model,
    end_run,
)
import yaml
from sklearn.model_selection import train_test_split

try:
    from libreyolo import LibreYOLO
except ImportError:
    print(
        "ERROR: libreyolo is not installed. Run: pip install libreyolo scikit-learn requests",
        file=sys.stderr,
    )
    sys.exit(1)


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
    p.add_argument("--mlflow-uri", type=str, default=os.environ.get("MLFLOW_TRACKING_URI"),
                    help="DagsHub MLflow URI, e.g. https://dagshub.com/<username>/<repo>.mlflow")
    p.add_argument("--experiment-name", type=str, default="signature-detection-yolov9s-retrain")
    p.add_argument("--deploy", type=str, default="false", choices=["true", "false"],
                    help="If true, this script swaps the new model into the deployment path itself. "
                         "If false (default), it only trains/exports/logs and prints the new checkpoint "
                         "paths -- the caller (e.g. the Airflow DAG) decides whether to promote it.")
    return p.parse_args()


def _clean_label_lines(label_path: Path, num_classes: int = 1) -> list[str] | None:
    """Validate and clean one label file's lines WITHOUT touching the file on
    disk -- label_path is the original logged-inference label (the
    source of truth), and callers are responsible for writing the returned
    lines to their own working copy. Returns None if every line was garbage
    (image should be excluded entirely); returns [] for a genuine negative
    example (missing/empty file)."""

    if not label_path.exists():
        return []  # missing file = negative example, valid

    raw_lines = label_path.read_text().strip().splitlines()
    if not raw_lines:
        return []  # empty file = negative example, valid

    valid_lines = []
    for line in raw_lines:
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls, xc, yc, bw, bh = int(parts[0]), *map(float, parts[1:5])
        except ValueError:
            continue
        if not (0 <= cls < num_classes):
            continue
        if bw <= 0 or bh <= 0:
            continue
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
            continue
        valid_lines.append(line)

    if not valid_lines and raw_lines:
        return None  # every line was garbage -- exclude this image entirely

    return valid_lines


def prepare_dataset(data_dir: Path, work_dir: Path) -> Path:

    images_dir = data_dir / "images"
    labels_dir = data_dir / "labels"

    if not images_dir.exists() or not any(images_dir.iterdir()):
        raise RuntimeError(
            f"No logged inference images found in {images_dir}. "
            "This script expects app/core/pipeline.py's log_inference() to have "
            "already populated this directory."
        )

    all_image_paths = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))

    # Clean into memory only -- never mutate labels_dir, which is the
    # original logged-inference data. Earlier code wrote cleaned lines back
    # onto the source file directly, so any run of this script permanently
    # rewrote (and could silently lose data from) data/inferences/labels/*.txt.
    cleaned_labels: dict[str, list[str]] = {}
    skipped = []
    for p in all_image_paths:
        cleaned = _clean_label_lines(labels_dir / f"{p.stem}.txt")
        if cleaned is None:
            skipped.append(p.name)
        else:
            cleaned_labels[p.stem] = cleaned

    if skipped:
        print(f"WARNING: skipped {len(skipped)} image(s) with malformed labels: {skipped}")

    image_paths = [p for p in all_image_paths if p.stem in cleaned_labels]

    if not image_paths:
        raise RuntimeError(
            f"All {len(all_image_paths)} image(s) in {images_dir} had malformed labels -- "
            "nothing valid to train on. Check the label files for corrupted class indices "
            "or degenerate (zero-size) boxes."
        )

    stems = [p.stem for p in image_paths]

    is_positive = [len(cleaned_labels[s]) > 0 for s in stems]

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
            (lbl_out / f"{stem}.txt").write_text("\n".join(cleaned_labels[stem]))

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
    mlflow_username = os.environ.get("DAGSHUB_USERNAME")
    mlflow_repo = os.environ.get("DAGSHUB_REPO")
    mlflow_token = os.environ.get("DAGSHUB_TOKEN")
    if not mlflow_username or not mlflow_repo or not mlflow_token:
        raise RuntimeError(
            "DAGSHUB_USERNAME / DAGSHUB_REPO / DAGSHUB_TOKEN not found in environment. "
            "Generate a token at dagshub.com > Settings > Tokens and add all three to .env."
        )
    os.environ["MLFLOW_EXPERIMENT"] = args.experiment_name

    configure_mlflow()
    active_run = start_run(run_name="yolov9s-retrain")
    run_id = active_run.info.run_id
    log_params(params)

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
        # LibreYOLO defaults to validating only every 10 epochs. Runs
        # configured with fewer epochs than that (e.g. a quick smoke test)
        # would otherwise never validate at all, silently reporting a
        # meaningless best_mAP50_95 of 0.0 instead of a real score.
        eval_interval=min(10, args.epochs),
    )

    if not results.get("best_checkpoint"):
        raise RuntimeError(
            f"Training completed but no checkpoint was ever validated (best_checkpoint is "
            f"unset). This means best_mAP50_95={results.get('best_mAP50_95')} is not a real "
            f"score -- validation never ran. Full results: {results}."
        )

    log_metrics({
        "final_loss": results["final_loss"],
        "best_mAP50": results["best_mAP50"],
        "best_mAP50_95": results["best_mAP50_95"],
        "best_epoch": results["best_epoch"],
    })
    print("Training Results:", results)
    best_ckpt = Path(results["best_checkpoint"])
    log_artifact(best_ckpt, artifact_path="weights")

    onnx_path = None
    try:
        onnx_path = Path(model.export(format="onnx"))
        log_artifact(onnx_path, artifact_path="weights")
        register_model(
            model_uri=f"runs:/{run_id}/model",
            model_name="signature-detection-yolov9",
        )
    except Exception as exc:
        print(f"WARNING: ONNX export/registration failed, continuing with .pt only: {exc}", file=sys.stderr)
    finally:
        end_run()

    metrics_summary = {
        "run_id": run_id,
        "best_mAP50": results["best_mAP50"],
        "best_mAP50_95": results["best_mAP50_95"],
        "new_pt_path": str(best_ckpt),
        "new_onnx_path": str(onnx_path) if onnx_path else None,
    }

    next_cycle_pt = args.work_dir / "latest_checkpoint.pt"
    shutil.copy2(best_ckpt, next_cycle_pt)
    metrics_summary["next_cycle_checkpoint"] = str(next_cycle_pt)

    if args.deploy == "true":
        args.deploy_pt_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_ckpt, args.deploy_pt_path)
        if onnx_path is not None:
            shutil.copy2(onnx_path, args.deploy_onnx_path)
        metrics_summary["deployed"] = True
        print(f"Deployed directly: {args.deploy_onnx_path}")
    else:
        metrics_summary["deployed"] = False
        print("Training complete. Not deployed -- caller must promote explicitly.")
    print("RESULT_JSON:" + json.dumps(metrics_summary))


if __name__ == "__main__":
    main()