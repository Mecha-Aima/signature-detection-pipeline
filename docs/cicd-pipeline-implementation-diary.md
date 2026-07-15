# CI/CD Pipeline Implementation Diary

## Phase 1 - Serving Image And Runtime Model Loading

- Added a Hugging Face backed model resolver for FastAPI inference.
- `get_predictor()` now resolves the requested `SIGNO_MODEL_REVISION` and downloads `HF_MODEL_FILE` at runtime when needed.
- Removed background retraining from `MLOpsPipeline`; the app now logs inference data only.
- Updated the Dockerfile so the serving image copies `app/` only and leaves training/deploy scripts out of the runtime image.

Next: implement the Airflow promotion path, GitHub Actions deployment convergence, and the Hugging Face webhook relay.

## Phase 2 - Airflow Promotion Path

- Set the scheduled retraining threshold to 150 logged images.
- Added `sync_current_weights`, which downloads the current `.pt` checkpoint from Hugging Face before Modal GPU training.
- Changed successful promotion to upload `.pt` and `.onnx` weights to Hugging Face, capture the commit SHA, log promotion metadata to MLflow, and dispatch GitHub Actions.
- Removed the production reload model step from the DAG; deployment now converges through GitHub Actions instead of local file copy plus API reload.

Next: add the GitHub Actions convergence workflow and the Hugging Face webhook relay for manual model updates.

## Phase 3 - GitHub Actions Deployment Convergence

- Added `.github/workflows/deploy.yml` as the single deploy workflow.
- Path A builds and pushes the lean runtime image to Docker Hub with commit SHA and `prod` tags, then deploys Modal.
- Path B and Path C enter through `repository_dispatch` and deploy the requested `image_tag` plus exact `model_revision`.
- Updated `scripts/deploy_modal.py` to deploy from Docker Hub instead of rebuilding the app image from the local Dockerfile.

Next: add the Hugging Face webhook relay and test coverage for the new model/deploy contracts.

## Phase 4 - Hugging Face Webhook Relay

- Added `scripts/hf_webhook_relay.py` as a separate Modal ASGI app.
- The relay validates `X-Webhook-Secret`, accepts only `repo.content` updates, extracts the `refs/heads/main` commit SHA, and dispatches GitHub Actions with `event_type=hf_model_updated`.
- The relay intentionally contains no deploy logic; deployment remains centralized in `.github/workflows/deploy.yml`.

Next: add focused tests and run static/unit verification.

## Phase 5 - Local Compose And Tests

- Removed the `scripts/` bind mount from the app compose service to match the lean serving image.
- Added tests for HF model resolution, disabled app-side retraining, Airflow HF upload/dispatch behavior, and Hugging Face webhook payload filtering.

Next: run the verification suite and fix any implementation mismatches.

## Phase 6 - Verification

- Focused tests passed for API smoke behavior, HF model resolution, app-side inference logging, Airflow promotion dispatch, and Hugging Face webhook filtering.
- Static checks passed for Python compilation, YAML parsing, workflow trigger constraints, Docker runtime target, and forbidden serving dependencies.
- Docker runtime image build passed with target `runtime`.
- Built image inspection confirmed `/app/scripts` is absent and `/app/models` is empty.
- Added `pytest.ini` so the standard test suite collects `tests/` only and does not import training-only scripts from the lean app environment.
