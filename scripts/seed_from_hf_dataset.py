"""
scripts/seed_from_hf_dataset.py

One-off utility: pulls a sample of images+labels from the HF-hosted
Netsol-Interns/signature-detection-dataset (test split) and adds them to
data/inferences/ in the same uuid-named, YOLO-label format that
app/core/pipeline.py's log_inference() produces -- so the retraining
pipeline treats them exactly like real logged inferences.

Why: data/inferences/ only had ~12 real logged images, too few for a
statistically meaningful validation split (a 2-3 image val set makes
best_mAP50_95 collapse to a noisy near-zero regardless of model quality).
This seeds a much larger, already-labeled batch from a known-good dataset
so the retraining pipeline can be validated end-to-end with real numbers.

The source dataset's label format (class_id always 0, normalized
center_x/center_y/width/height) already exactly matches this project's
convention, so labels are copied through unmodified -- only renamed to the
uuid the paired image gets.

Usage:
    python scripts/seed_from_hf_dataset.py --count 150
"""
import argparse
import os
import random
import uuid
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

REPO_ID = "Netsol-Interns/signature-detection-dataset"
SEED = 42


def parse_args():
    p = argparse.ArgumentParser(description="Seed data/inferences/ with images+labels from the HF test split.")
    p.add_argument("--count", type=int, default=150)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--data-dir", type=Path, default=Path("data/inferences"))
    return p.parse_args()


def main():
    args = parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not found in environment -- add it to .env.")

    api = HfApi(token=token)
    print(f"Listing files in {REPO_ID} (repo_type=dataset)...")
    all_files = api.list_repo_files(repo_id=REPO_ID, repo_type="dataset")

    image_prefix = f"images/{args.split}/"
    label_prefix = f"labels/{args.split}/"
    image_files = {Path(f).stem: f for f in all_files if f.startswith(image_prefix)}
    label_files = {Path(f).stem: f for f in all_files if f.startswith(label_prefix)}

    stems = sorted(set(image_files) & set(label_files))
    if not stems:
        raise RuntimeError(f"No paired image/label files found under {image_prefix} / {label_prefix}.")

    random.seed(SEED)
    sample_stems = random.sample(stems, min(args.count, len(stems)))
    print(f"Sampling {len(sample_stems)} of {len(stems)} available {args.split}-split pairs (seed={SEED}).")

    images_dir = args.data_dir / "images"
    labels_dir = args.data_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    positive = 0
    total_boxes = 0
    for i, stem in enumerate(sample_stems, 1):
        img_path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=image_files[stem], token=token)
        lbl_path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=label_files[stem], token=token)

        file_id = uuid.uuid4().hex
        with Image.open(img_path) as image:
            image.convert("RGB").save(images_dir / f"{file_id}.jpg", format="JPEG")

        label_text = Path(lbl_path).read_text().strip()
        (labels_dir / f"{file_id}.txt").write_text(label_text)

        if label_text:
            positive += 1
            total_boxes += len(label_text.splitlines())

        if i % 25 == 0 or i == len(sample_stems):
            print(f"  {i}/{len(sample_stems)} done...")

    print(
        f"Seeded {len(sample_stems)} image/label pairs into {args.data_dir} "
        f"({positive} positive, {len(sample_stems) - positive} negative, {total_boxes} total boxes)."
    )


if __name__ == "__main__":
    main()
