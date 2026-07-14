"""
scripts/modal_train.py

Same retraining logic as scripts/train.py, but the actual training step runs
on a Modal GPU instead of locally/in the Airflow container (which has no GPU).

WHY A SEPARATE FILE INSTEAD OF JUST DECORATING train.py
-----------------------------------------------------------
Modal needs to know exactly what code and dependencies to ship to its remote
container (via the modal.Image definition below). Keeping this separate from
train.py avoids tangling "runs locally" and "runs on Modal" logic together in
one file, and keeps train.py usable standalone (e.g. for local CPU testing)
without requiring a Modal account.

HOW DATA GETS TO THE GPU
-----------------------------
Your local data/models aren't visible to Modal's cloud. This uses a Modal
Volume (persistent cloud storage) as the handoff point:
  1. upload_to_volume()   -- run locally, pushes data/inferences and the
                              current checkpoint up to the Modal Volume
  2. train_on_modal()     -- runs on Modal's GPU, reads from the Volume,
                              trains, writes results back to the Volume
  3. download_from_volume() -- run locally, pulls the new checkpoint back
                                down to your machine

USAGE (called by the Airflow DAG as a subprocess, or run manually)
---------------------------------------------------------------------
    modal run scripts/modal_train.py --data-dir data/inferences \\
        --weights models/best_yolov9s.pt

This single command does upload -> remote train -> download, and prints
the same RESULT_JSON: line that scripts/train.py does, so the DAG's parsing
logic in run_training() does not need to change.
"""

import json
import os
import shutil
from pathlib import Path

# Load .env so MODAL_TOKEN_ID/MODAL_TOKEN_SECRET are in the environment
# before the Modal client authenticates. Requires: pip install python-dotenv
#
# NOTE: this module is also imported INSIDE Modal's remote container when
# train_on_modal() runs on the GPU -- that remote environment has no .env
# file and authenticates differently (via Modal's own token system, already
# handled by the `modal` CLI before it ever reaches the remote side). So the
# token presence check below must live inside main() only, not at module
# level, or it fails remotely every time even when everything is correctly
# configured locally.
from dotenv import load_dotenv
load_dotenv()

import modal

app = modal.App("signature-detection-retrain")

volume = modal.Volume.from_name("signature-detection-data", create_if_missing=True)
VOLUME_PATH = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    # libreyolo depends on opencv (cv2), which needs these system-level
    # graphics libraries even for headless/non-GUI use. debian_slim doesn't
    # include them by default, so cv2's import fails with
    # "libGL.so.1: cannot open shared object file" without this.
    .apt_install("libgl1", "libglib2.0-0")
    # No mlflow / mlflow-skinny package at all -- see scripts/mlflow_rest.py,
    # which talks to the existing MLflow server via plain `requests` calls
    # to its REST API instead. `requests` is the only tracking-related
    # dependency this image needs.
    .pip_install("libreyolo", "scikit-learn", "onnx", "pyyaml", "requests", "python-dotenv")
    .add_local_file(Path(__file__).parent / "mlflow_rest.py", "/root/mlflow_rest.py")
)


@app.function(image=image, gpu="T4", volumes={VOLUME_PATH: volume}, timeout=3600)
def train_on_modal(epochs: int, batch: int, lr0: float, imgsz: int, mlflow_uri: str = None,
                    mlflow_username: str = None, mlflow_token: str = None,
                    skip_mlflow: bool = True) -> dict:
    """
    Runs on Modal's GPU. Reads data/checkpoint from the Volume (already
    uploaded by upload_to_volume), trains, writes results back to the Volume.
    """
    import random
    import sys
    sys.path.insert(0, "/root")
    from mlflow_rest import MlflowRestClient
    from sklearn.model_selection import train_test_split
    from libreyolo import LibreYOLO
    import yaml

    SEED = 42
    random.seed(SEED)

    data_dir = Path(VOLUME_PATH) / "inferences"
    weights_path = Path(VOLUME_PATH) / "current_weights.pt"
    work_dir = Path("/tmp/retrain")
    work_dir.mkdir(parents=True, exist_ok=True)

    images_dir = data_dir / "images"
    labels_dir = data_dir / "labels"

    def _validate_and_clean_label(label_path: Path, num_classes: int = 1) -> bool:
        """See scripts/train.py's version of this function for full rationale --
        catches malformed labels (bad class index, zero-size box) before they
        reach training and crash CUDA with an opaque device-side assert."""
        if not label_path.exists():
            return True
        raw_lines = label_path.read_text().strip().splitlines()
        if not raw_lines:
            return True
        valid_lines = []
        for line in raw_lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                cls, xc, yc, bw, bh = int(parts[0]), *map(float, parts[1:5])
            except ValueError:
                continue
            if not (0 <= cls < num_classes) or bw <= 0 or bh <= 0:
                continue
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
                continue
            valid_lines.append(line)
        if not valid_lines and raw_lines:
            return False
        label_path.write_text("\n".join(valid_lines))
        return True

    all_image_paths = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
    image_paths = []
    skipped = []
    for p in all_image_paths:
        if _validate_and_clean_label(labels_dir / f"{p.stem}.txt"):
            image_paths.append(p)
        else:
            skipped.append(p.name)
    if skipped:
        print(f"WARNING: skipped {len(skipped)} image(s) with malformed labels: {skipped}")
    if not image_paths:
        raise RuntimeError(
            f"All {len(all_image_paths)} image(s) had malformed labels -- nothing valid to train on."
        )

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

    if skip_mlflow:
        print("SKIPPING MLflow logging (--skip-mlflow set) -- validating training pipeline only.")
        run_id = "no-mlflow-test-run"
    else:
        mlflow_client = MlflowRestClient(mlflow_uri, username=mlflow_username, token=mlflow_token)
        experiment_id = mlflow_client.get_or_create_experiment("signature-detection-yolov9s-retrain")
        run_id = mlflow_client.start_run(experiment_id, run_name="yolov9s-retrain-modal")

        mlflow_client.log_params(run_id, {
            "base_checkpoint": str(weights_path), "epochs": epochs, "batch": batch,
            "lr0": lr0, "imgsz": imgsz, "seed": SEED, "run_type": "continued_finetune_modal",
        })

    model = LibreYOLO(str(weights_path))
    results = model.train(
        data=str(data_yaml_path), imgsz=imgsz, epochs=epochs, batch=batch,
        lr0=lr0, optimizer="SGD", seed=SEED, workers=4,
        project=str(work_dir / "runs"), name="yolov9s_retrain",
    )

    if not skip_mlflow:
        mlflow_client.log_metrics(run_id, {
            "final_loss": results["final_loss"],
            "best_mAP50": results["best_mAP50"],
            "best_mAP50_95": results["best_mAP50_95"],
        })

    if not results.get("best_checkpoint"):
        # With very small/quick test runs (few images, few epochs), LibreYOLO
        # may never record a "best" checkpoint if validation never improved
        # or ran at all. Fall back to whatever it did save, and fail loudly
        # with the actual keys present if there's truly nothing to use --
        # better than a bare "NoneType" TypeError.
        print(f"WARNING: 'best_checkpoint' was None. Full results keys: {list(results.keys())}")
        fallback = results.get("last_checkpoint") or results.get("checkpoint")
        if not fallback:
            raise RuntimeError(
                f"No usable checkpoint returned by training. Full results: {results}. "
                "This can happen with very small test datasets/few epochs -- try more images "
                "or more epochs for a real run."
            )
        best_ckpt = Path(fallback)
    else:
        best_ckpt = Path(results["best_checkpoint"])
    onnx_path = Path(model.export(format="onnx"))

    if not skip_mlflow:
        mlflow_client.log_artifact(run_id, str(best_ckpt), artifact_path="weights")
        mlflow_client.log_artifact(run_id, str(onnx_path), artifact_path="weights")
        mlflow_client.end_run(run_id, status="FINISHED")
    else:
        print("SKIPPING artifact/metric upload to MLflow (--skip-mlflow set).")

    # Write results back to the Volume so the local machine can pull them down
    out_pt = Path(VOLUME_PATH) / "output" / "best.pt"
    out_onnx = Path(VOLUME_PATH) / "output" / "best.onnx"
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_ckpt, out_pt)
    shutil.copy2(onnx_path, out_onnx)
    volume.commit()

    return {
        "run_id": run_id,
        "best_mAP50": results["best_mAP50"],
        "best_mAP50_95": results["best_mAP50_95"],
    }


@app.local_entrypoint()
def main(data_dir: str = "data/inferences", weights: str = "models/best_yolov9s.pt",
         epochs: int = 15, batch: int = 8, lr0: float = 0.001, imgsz: int = 960,
         mlflow_uri: str = None, skip_mlflow: bool = True):
    """
    Runs locally: uploads data + checkpoint to the Volume, calls the remote
    GPU function, then downloads the results back down.

    MLflow/DagsHub logging is OFF by default right now (skip_mlflow=True)
    while the DagsHub REST API integration is still being debugged (see
    mlflow_rest.py). Pass --no-skip-mlflow once that's confirmed working
    to re-enable tracking.
    """
    if not os.environ.get("MODAL_TOKEN_ID") or not os.environ.get("MODAL_TOKEN_SECRET"):
        raise RuntimeError(
            "MODAL_TOKEN_ID / MODAL_TOKEN_SECRET not found in environment. "
            "Create a .env file with both values in the project root (see SETUP_README.md)."
        )

    if skip_mlflow:
        print("--skip-mlflow set: bypassing all MLflow/DagsHub logging for this run.")
        mlflow_uri = mlflow_uri or "unused"
        mlflow_username = None
        mlflow_token = None
    else:
        # DagsHub provides a free hosted MLflow server per repo (see SETUP_README.md).
        # Reads from .env so nobody hardcodes credentials in this file.
        mlflow_uri = mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI")
        mlflow_username = os.environ.get("DAGSHUB_USERNAME")
        mlflow_token = os.environ.get("DAGSHUB_TOKEN")

        if not mlflow_uri:
            raise RuntimeError(
                "MLFLOW_TRACKING_URI not found in environment. Set it to your DagsHub MLflow URI "
                "(https://dagshub.com/<username>/<repo>.mlflow) in .env -- see SETUP_README.md."
            )
        if not mlflow_username or not mlflow_token:
            raise RuntimeError(
                "DAGSHUB_USERNAME / DAGSHUB_TOKEN not found in environment. "
                "Generate a token at dagshub.com > Settings > Tokens and add both to .env."
            )

    local_data = Path(data_dir)
    local_weights = Path(weights)

    if not local_weights.exists():
        raise FileNotFoundError(f"Checkpoint not found at {local_weights}")

    print(f"Uploading {local_data} and {local_weights} to Modal Volume...")
    with volume.batch_upload(force=True) as batch_up:
        batch_up.put_directory(str(local_data), "/inferences")
        batch_up.put_file(str(local_weights), "/current_weights.pt")

    print("Running training on Modal GPU (this may take a while)...")
    result = train_on_modal.remote(
        epochs=epochs, batch=batch, lr0=lr0, imgsz=imgsz,
        mlflow_uri=mlflow_uri, mlflow_username=mlflow_username, mlflow_token=mlflow_token,
        skip_mlflow=skip_mlflow,
    )

    print("Downloading results back to local machine...")
    local_out_dir = Path("runs/retrain")
    local_out_dir.mkdir(parents=True, exist_ok=True)
    for remote_name, local_name in [("output/best.pt", "latest_checkpoint.pt"),
                                     ("output/best.onnx", "latest_checkpoint.onnx")]:
        local_path = local_out_dir / local_name
        with open(local_path, "wb") as f:
            for chunk in volume.read_file(remote_name):
                f.write(chunk)

    result["new_pt_path"] = str(local_out_dir / "latest_checkpoint.pt")
    result["new_onnx_path"] = str(local_out_dir / "latest_checkpoint.onnx")
    result["deployed"] = False

    # Same contract as train.py -- the DAG's run_training() parses this line
    print("RESULT_JSON:" + json.dumps(result))