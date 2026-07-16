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
    # Ships app/core/mlflow_rest.py -- the same helper module scripts/train.py
    # uses for its local runs -- into the remote image as mlflow_rest.py, so
    # both training paths log to MLflow the same way. That module wraps the
    # real `mlflow` client, so it (not just `requests`) needs to be installed
    # remotely too.
    .pip_install("libreyolo", "scikit-learn", "onnx", "pyyaml", "requests", "python-dotenv", "mlflow")
    .add_local_file(Path(__file__).parent.parent / "app" / "core" / "mlflow_rest.py", "/root/mlflow_rest.py")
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
    from mlflow_rest import configure_mlflow, start_run, log_params, log_metrics, log_artifact, end_run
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

    def _clean_label_lines(label_path: Path, num_classes: int = 1) -> list | None:
        """See scripts/train.py's version of this function for full rationale --
        catches malformed labels (bad class index, zero-size box) before they
        reach training and crash CUDA with an opaque device-side assert.
        Does NOT touch label_path -- callers write the returned lines to
        their own working copy, so the Volume's logged-inference labels are
        never mutated in place."""
        if not label_path.exists():
            return []
        raw_lines = label_path.read_text().strip().splitlines()
        if not raw_lines:
            return []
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
            return None
        return valid_lines

    all_image_paths = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
    cleaned_labels = {}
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
            f"All {len(all_image_paths)} image(s) had malformed labels -- nothing valid to train on."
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

    if skip_mlflow:
        print("SKIPPING MLflow logging (--skip-mlflow set) -- validating training pipeline only.")
        run_id = "no-mlflow-test-run"
    else:
        os.environ["MLFLOW_TRACKING_URI"] = mlflow_uri
        os.environ["DAGSHUB_USERNAME"] = mlflow_username
        os.environ["DAGSHUB_TOKEN"] = mlflow_token
        os.environ["MLFLOW_EXPERIMENT"] = "signature-detection-yolov9s-retrain"
        configure_mlflow()
        active_run = start_run(run_name="yolov9s-retrain-modal")
        run_id = active_run.info.run_id

        log_params({
            "base_checkpoint": str(weights_path), "epochs": epochs, "batch": batch,
            "lr0": lr0, "imgsz": imgsz, "seed": SEED, "run_type": "continued_finetune_modal",
        })

    model = LibreYOLO(str(weights_path))
    results = model.train(
        data=str(data_yaml_path), imgsz=imgsz, epochs=epochs, batch=batch,
        lr0=lr0, optimizer="SGD", seed=SEED, workers=4,
        project=str(work_dir / "runs"), name="yolov9s_retrain",
        # LibreYOLO defaults to validating only every 10 epochs. Runs
        # configured with fewer epochs than that would otherwise never
        # validate at all, silently reporting a meaningless best_mAP50_95
        # of 0.0 instead of a real score.
        eval_interval=min(10, epochs),
    )

    if not results.get("best_checkpoint"):
        # best_checkpoint stays unset only if validation never ran (or never
        # improved). Either way, best_mAP50_95 here is not a trustworthy
        # score -- fail loudly instead of silently falling back to the last
        # checkpoint and reporting a fabricated 0.0 that the DAG's
        # validate_new_model() gate would then discard for the wrong reason.
        raise RuntimeError(
            f"Training completed but no checkpoint was ever validated (best_checkpoint is "
            f"unset). This means best_mAP50_95={results.get('best_mAP50_95')} is not a real "
            f"score -- validation never ran. Full results: {results}."
        )

    if not skip_mlflow:
        log_metrics({
            "final_loss": results["final_loss"],
            "best_mAP50": results["best_mAP50"],
            "best_mAP50_95": results["best_mAP50_95"],
        })

    best_ckpt = Path(results["best_checkpoint"])
    onnx_path = Path(model.export(format="onnx"))

    # --- Holdout evaluation ---
    # Evaluate the newly trained model on the frozen holdout set (uploaded to the
    # Modal Volume at /holdout/ by scripts/build_holdout.py). This produces metrics
    # on the same fixed eval set as the baseline in runs/retrain/baseline_mAP.json,
    # so the DAG's promotion gate compares apples to apples.
    holdout_yaml = Path(VOLUME_PATH) / "holdout" / "data.yaml"
    holdout_mAP50_95 = None
    holdout_mAP50 = None
    if holdout_yaml.exists():
        print("Running holdout evaluation...")
        holdout_results = model.val(data=str(holdout_yaml), split="test")
        holdout_mAP50_95 = holdout_results.get("mAP50_95") or holdout_results.get("metrics/mAP50-95(B)")
        holdout_mAP50 = holdout_results.get("mAP50") or holdout_results.get("metrics/mAP50(B)")
        print(f"Holdout eval: mAP50-95={holdout_mAP50_95:.4f}  mAP50={holdout_mAP50:.4f}")
    else:
        print(
            f"WARNING: Holdout data.yaml not found at {holdout_yaml}. "
            "Run scripts/build_holdout.py to upload the holdout set. "
            "Falling back to training-split mAP for this run."
        )

    if not skip_mlflow:
        log_artifact(best_ckpt, artifact_path="weights")
        log_artifact(onnx_path, artifact_path="weights")
        if holdout_mAP50_95 is not None:
            log_metrics({
                "holdout_mAP50_95": holdout_mAP50_95,
                "holdout_mAP50": holdout_mAP50,
            })
        end_run(status="FINISHED")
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
        "holdout_mAP50_95": holdout_mAP50_95,
        "holdout_mAP50": holdout_mAP50,
    }


@app.function(image=image, volumes={VOLUME_PATH: volume}, timeout=120)
def count_inferences() -> int:
    """Count inference images on the Volume (written by the serving app)."""
    volume.reload()
    images_dir = Path(VOLUME_PATH) / "inferences" / "images"
    if not images_dir.exists():
        return 0
    return len(list(images_dir.glob("*")))


@app.function(image=image, volumes={VOLUME_PATH: volume}, timeout=120)
def flush_inferences() -> int:
    """Delete all inference images and labels from the Volume after training."""
    volume.reload()
    images_dir = Path(VOLUME_PATH) / "inferences" / "images"
    labels_dir = Path(VOLUME_PATH) / "inferences" / "labels"
    count = 0
    for d in [images_dir, labels_dir]:
        if d.exists():
            count += len(list(d.glob("*")))
            shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
    volume.commit()
    return count


@app.local_entrypoint()
def main(data_dir: str = "data/inferences", weights: str = "models/best_yolov9s.pt",
         epochs: int = 20, batch: int = 8, lr0: float = 0.001, imgsz: int = 960,
         mlflow_uri: str = None, skip_mlflow: bool = True,
         mode: str = "train", data_on_volume: bool = False):
    """
    Runs locally: uploads data + checkpoint to the Volume, calls the remote
    GPU function, then downloads the results back down.

    Modes:
      train (default): upload data + weights, train, download results.
      count:           count inferences already on the Volume (no upload).
      flush:           delete all inferences from the Volume.

    When data_on_volume=True (train mode), skip uploading inference data —
    it's already on the Volume from the serving app. Weights are still uploaded.
    """
    if not os.environ.get("MODAL_TOKEN_ID") or not os.environ.get("MODAL_TOKEN_SECRET"):
        raise RuntimeError(
            "MODAL_TOKEN_ID / MODAL_TOKEN_SECRET not found in environment. "
            "Create a .env file with both values in the project root (see SETUP_README.md)."
        )

    if mode == "count":
        count = count_inferences.remote()
        print(f"INFERENCE_COUNT:{count}")
        return

    if mode == "flush":
        flushed = flush_inferences.remote()
        print(f"FLUSHED:{flushed}")
        return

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

    local_holdout = Path("data/holdout")
    if data_on_volume:
        print("Data already on Volume — uploading weights only...")
        with volume.batch_upload(force=True) as batch_up:
            batch_up.put_file(str(local_weights), "/current_weights.pt")
            if local_holdout.exists():
                batch_up.put_directory(str(local_holdout), "/holdout")
            else:
                print(
                    f"WARNING: {local_holdout} not found -- holdout eval will be skipped. "
                    "Run scripts/build_holdout.py first."
                )
    else:
        print(f"Uploading {local_data} and {local_weights} to Modal Volume...")
        with volume.batch_upload(force=True) as batch_up:
            batch_up.put_directory(str(local_data), "/inferences")
            batch_up.put_file(str(local_weights), "/current_weights.pt")
            if local_holdout.exists():
                batch_up.put_directory(str(local_holdout), "/holdout")
            else:
                print(
                    f"WARNING: {local_holdout} not found -- holdout eval will be skipped. "
                    "Run scripts/build_holdout.py first."
                )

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

    # Same contract as train.py -- the DAG's run_training() parses this line.
    # holdout_mAP50_95 and holdout_mAP50 are included when holdout eval ran;
    # both will be None if the holdout set wasn't present in the Volume.
    print("RESULT_JSON:" + json.dumps(result))