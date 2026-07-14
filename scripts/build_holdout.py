"""
scripts/build_holdout.py

One-time setup: downloads 500 images+labels from the test/ split of the
HF-hosted Netsol-Interns/signature-detection-dataset, saves them to
data/holdout/, writes a data.yaml, and uploads the holdout to the Modal
Volume at /holdout/ so train_on_modal() can evaluate against it after
every retraining run.

Run this ONCE before the first Airflow DAG cycle that uses holdout evaluation.
The Modal Volume persists the holdout between runs, so this only needs to be
re-run if the holdout set needs to change (which should be never -- the whole
point of a frozen holdout is that it doesn't change).

Usage:
    python scripts/build_holdout.py

Requirements: HF_TOKEN and MODAL_TOKEN_ID/MODAL_TOKEN_SECRET in .env
"""
import argparse
import os
import random
import shutil
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from huggingface_hub import HfApi, hf_hub_download
import yaml

REPO_ID = "Netsol-Interns/signature-detection-dataset"
HOLDOUT_COUNT = 500
SEED = 42
SPLIT = "test"


def parse_args():
    p = argparse.ArgumentParser(description="Build the frozen holdout eval set from HF test split.")
    p.add_argument("--count", type=int, default=HOLDOUT_COUNT,
                   help="Number of image/label pairs to sample (default: 500).")
    p.add_argument("--output-dir", type=Path, default=Path("data/holdout"),
                   help="Local directory to store the holdout set.")
    p.add_argument("--skip-modal-upload", action="store_true",
                   help="Skip uploading to Modal Volume (useful for local testing).")
    return p.parse_args()


def download_holdout(output_dir: Path, count: int) -> None:
    """Download count image/label pairs from HF test split to output_dir."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not found in environment -- add it to .env.")

    api = HfApi(token=token)
    print(f"Listing files in {REPO_ID} ({SPLIT} split)...")
    all_files = api.list_repo_files(repo_id=REPO_ID, repo_type="dataset")

    image_prefix = f"images/{SPLIT}/"
    label_prefix = f"labels/{SPLIT}/"
    image_files = {Path(f).stem: f for f in all_files if f.startswith(image_prefix)}
    label_files = {Path(f).stem: f for f in all_files if f.startswith(label_prefix)}

    paired_stems = sorted(set(image_files) & set(label_files))
    if not paired_stems:
        raise RuntimeError(
            f"No paired image/label files found under {image_prefix} / {label_prefix}. "
            "Check repo structure and HF_TOKEN permissions."
        )

    random.seed(SEED)
    sample_stems = random.sample(paired_stems, min(count, len(paired_stems)))
    print(
        f"Sampling {len(sample_stems)} of {len(paired_stems)} available {SPLIT}-split "
        f"pairs (seed={SEED}, reproducible)."
    )

    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    positive = 0
    total_boxes = 0
    for i, stem in enumerate(sample_stems, 1):
        src_img_hf = image_files[stem]
        src_lbl_hf = label_files[stem]

        # Preserve original filename so the holdout is traceable to the source dataset.
        img_ext = Path(src_img_hf).suffix
        dest_img = images_dir / f"{stem}{img_ext}"
        dest_lbl = labels_dir / f"{stem}.txt"

        if not dest_img.exists():
            img_path = hf_hub_download(
                repo_id=REPO_ID, repo_type="dataset", filename=src_img_hf, token=token
            )
            shutil.copy2(img_path, dest_img)

        if not dest_lbl.exists():
            lbl_path = hf_hub_download(
                repo_id=REPO_ID, repo_type="dataset", filename=src_lbl_hf, token=token
            )
            label_text = Path(lbl_path).read_text().strip()
            dest_lbl.write_text(label_text)
        else:
            label_text = dest_lbl.read_text().strip()

        if label_text:
            positive += 1
            total_boxes += len(label_text.splitlines())

        if i % 50 == 0 or i == len(sample_stems):
            print(f"  {i}/{len(sample_stems)} downloaded...")

    print(
        f"\nHoldout set ready: {len(sample_stems)} pairs in {output_dir} "
        f"({positive} positive, {len(sample_stems) - positive} negative, "
        f"{total_boxes} total boxes)."
    )


def write_data_yaml(output_dir: Path) -> None:
    """Write a data.yaml that LibreYOLO's ValidationConfig can read via split='test'."""
    data_yaml = {
        # 'path' is the dataset root; 'test' is the subdir of images relative to it.
        "path": ".",
        "test": "images",
        "names": {0: "assinatura"},
    }
    yaml_path = output_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.safe_dump(data_yaml, f)
    print(f"Wrote {yaml_path}")


def upload_to_modal_volume(output_dir: Path) -> None:
    """Upload the holdout directory to the Modal Volume at /holdout/."""
    import modal
    volume = modal.Volume.from_name("signature-detection-data", create_if_missing=True)

    if not os.environ.get("MODAL_TOKEN_ID") or not os.environ.get("MODAL_TOKEN_SECRET"):
        raise RuntimeError(
            "MODAL_TOKEN_ID / MODAL_TOKEN_SECRET not found in environment. "
            "Add both to .env before uploading to Modal Volume."
        )

    print(f"Uploading {output_dir} to Modal Volume at /holdout/ ...")
    with volume.batch_upload(force=True) as batch:
        batch.put_directory(str(output_dir), "/holdout")
    print("Upload complete. Holdout is now persisted in Modal Volume at /holdout/.")


def main():
    args = parse_args()
    output_dir = args.output_dir

    # Idempotent: skip download if already complete.
    images_dir = output_dir / "images"
    existing = list(images_dir.glob("*")) if images_dir.exists() else []
    if len(existing) >= args.count:
        print(
            f"Holdout already exists at {output_dir} ({len(existing)} images). "
            "Skipping download. Delete the directory to re-download."
        )
    else:
        download_holdout(output_dir, args.count)

    write_data_yaml(output_dir)

    if not args.skip_modal_upload:
        upload_to_modal_volume(output_dir)
    else:
        print("--skip-modal-upload set: skipping Modal Volume upload.")


if __name__ == "__main__":
    main()
