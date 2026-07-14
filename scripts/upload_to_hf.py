#!/usr/bin/env python3
"""
Script to upload model weights to the Hugging Face Hub.
Uses modern, non-deprecated APIs from the `huggingface_hub` library.
Uses hardcoded defaults for Netsol-Interns/signo-signature-detection-model.
"""

import os
import sys
from pathlib import Path

try:
    from huggingface_hub import HfApi
except ImportError:
    print("Error: `huggingface_hub` is not installed.")
    print("Please install it using: pip install huggingface_hub")
    sys.exit(1)


def load_token_from_env_file():
    # Attempt to load HF_TOKEN from .env file in the project root
    token = os.getenv("HF_TOKEN")
    if not token:
        env_path = Path(__file__).resolve().parents[1] / ".env"
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("HF_TOKEN="):
                    token = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    return token


def main():
    repo_id = "Netsol-Interns/signo-signature-detection-model"
    local_file_path = "models/best_yolov9s.onnx"
    path_in_repo = "best_yolov9s.onnx"
    private = True

    local_file = Path(local_file_path)
    if not local_file.exists():
        print(f"Error: Local model file not found at: {local_file.absolute()}")
        sys.exit(1)

    token = load_token_from_env_file()
    if not token:
        print("Warning: HF_TOKEN not found in environment or .env file.")
        print("Will attempt upload using cached Hugging Face CLI credentials...")

    print("Initializing Hugging Face API...")
    api = HfApi(token=token)

    # Check if the repository exists; if not, create it as private
    try:
        print(f"Checking if repository '{repo_id}' exists...")
        repo_exists = api.repo_exists(repo_id=repo_id, repo_type="model")
    except Exception as e:
        print(f"Note: Could not verify if repository exists ({e}). Proceeding to create/upload...")
        repo_exists = False

    if not repo_exists:
        try:
            print(f"Repository not found. Creating private repository '{repo_id}'...")
            api.create_repo(
                repo_id=repo_id,
                private=private,
                repo_type="model",
                exist_ok=True
            )
            print("Repository created successfully.")
        except Exception as e:
            print(f"Error creating repository: {e}")
            print("Please ensure your token has WRITE permissions.")
            sys.exit(1)
    else:
        print(f"Repository '{repo_id}' already exists.")

    # Upload the model file
    print(f"Uploading '{local_file}' to '{repo_id}/{path_in_repo}'...")
    try:
        upload_url = api.upload_file(
            path_or_fileobj=str(local_file),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="model",
        )
        print("Model file uploaded successfully.")
        print(f"Accessible at: {upload_url}")
    except Exception as e:
        print(f"\nError uploading model file: {e}")
        print("Please check your network connection and token write permissions.")
        sys.exit(1)

    # Upload the README.md model card if it exists
    readme_file = local_file.parent / "README.md"
    if readme_file.exists():
        print(f"Uploading Model Card '{readme_file}' as 'README.md' to '{repo_id}'...")
        try:
            readme_url = api.upload_file(
                path_or_fileobj=str(readme_file),
                path_in_repo="README.md",
                repo_id=repo_id,
                repo_type="model",
            )
            print("Model Card uploaded successfully.")
            print(f"Accessible at: {readme_url}")
        except Exception as e:
            print(f"Warning: Could not upload Model Card README.md: {e}")

    print("\nSuccess! All uploads completed.")


if __name__ == "__main__":
    main()
