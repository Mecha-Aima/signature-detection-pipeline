# CI/CD + MLOps Pipeline Spec

## Summary

Implement the proposed three-path CI/CD design, adapted to this repo’s actual state:

- Path A: `main` code changes build the lean FastAPI image, push it to Docker Hub, then deploy Modal automatically.
- Path B: Airflow remains the only retraining path, runs `scripts/modal_train.py` on Modal GPU, logs to MLflow, uploads promoted weights to Hugging Face, then dispatches GitHub Actions deployment.
- Path C: Hugging Face model repo updates trigger a small authenticated webhook relay, which dispatches the same GitHub Actions deployment.
- The app image remains CPU inference only and does not include model weights, Airflow, MLflow, training packages, or retraining scripts.
- MLflow is used for experiment tracking and promotion audit metadata; Hugging Face is the runtime model source of truth.

Implementation should also create `docs/cicd-pipeline-implementation-diary.md` and update it after each phase.

## Key Changes

- Add `.github/workflows/deploy.yml` as the single convergence workflow:
  - `push` on `main` for app/Dockerfile/workflow changes.
  - `repository_dispatch` for `model_promoted` and `hf_model_updated`.
  - No `workflow_dispatch`, to satisfy the no-manual-trigger constraint.
  - Build/push Docker Hub image using Docker login/build-push actions per GitHub’s Docker publishing guidance.
  - Run `modal deploy -m scripts.deploy_modal` using Modal tokens, following Modal’s GitHub Actions CD pattern.
  - Inputs: `image_tag`, `model_revision`; Path B/C may use stable app tag `prod` while Path A uses commit SHA.

- Refactor serving model loading:
  - Add HF-backed model resolver used by `get_predictor()`.
  - Download `HF_MODEL_FILE` from `HF_REPO_ID` at full `SIGNO_MODEL_REVISION` via `hf_hub_download(revision=...)`.
  - Store downloaded runtime weights in `/app/models` or HF cache at container startup, never in the Docker image.
  - Keep ONNX Runtime CPU provider unchanged.

- Keep the app image lean:
  - Stop copying all `scripts/` into the app image unless one script is strictly required for serving.
  - Disable/remove reactive in-app retraining from `app/core/pipeline.py`; it should log inferences only.
  - Do not add `mlflow`, `libreyolo`, Airflow, CUDA, or training deps to `requirements.txt`.

- Update Airflow Path B:
  - Set production threshold to `150`.
  - Add a pre-training sync step that downloads current `.pt` weights from Hugging Face, rather than relying on checked-in or image-bundled weights.
  - After `validate_new_model` passes, upload both `.onnx` and `.pt` to Hugging Face using `HfApi.upload_file`, capture the returned commit SHA, log `hf_revision`, holdout metrics, and promotion status to MLflow, then call GitHub `repository_dispatch`.
  - Remove production behavior that copies local model files and calls `/admin/reload-model`; production deploy happens only through GitHub Actions.

- Add Path C webhook relay:
  - Implement a tiny Modal-hosted or serverless relay, separate from the app image.
  - Verify Hugging Face `X-Webhook-Secret`.
  - Accept only model repo `repo.content` updates on `refs/heads/main`.
  - Extract `repo.headSha` or `updatedRefs[].newSha`, then call GitHub `repository_dispatch` with `event_type=hf_model_updated`.
  - The relay contains no deploy logic.

## Secrets And Config

Existing `.env` covers `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `HF_TOKEN`, `HF_REPO_ID`, `HF_MODEL_FILE`, `MLFLOW_TRACKING_URI`, and DagsHub/MLflow credentials.

Add these secrets/config values:

- GitHub Actions secrets: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `HF_TOKEN`.
- Airflow/relay secrets: `GITHUB_DISPATCH_TOKEN`, `GITHUB_REPOSITORY`, `HF_WEBHOOK_SECRET`.
- Shared config: `DOCKERHUB_REPOSITORY`, optional `MODAL_ENVIRONMENT`, default app image tag alias `prod`.

Use a fine-grained GitHub token with repository Contents write permission for `repository_dispatch`, matching GitHub’s dispatch API requirements.

## Test Plan

- Unit tests:
  - HF model resolver downloads by full revision and avoids network via monkeypatch.
  - `get_predictor()` uses resolved local path.
  - `MLOpsPipeline.log_inference()` no longer starts `scripts/train.py`.
  - Airflow branches: below threshold skips, at threshold trains, failed validation does not upload/dispatch, successful validation uploads and dispatches.
  - HF webhook relay rejects missing/wrong secret and unrelated repo events.

- Workflow/static checks:
  - Validate GitHub Actions YAML syntax.
  - Confirm no `workflow_dispatch` trigger exists.
  - Confirm Docker build uses `Dockerfile` runtime target and excludes model files.
  - Confirm `requirements.txt` does not gain MLflow/Airflow/training dependencies.

- Integration checks:
  - Build app Docker image and inspect that `models/best_yolov9s.*` is absent.
  - Run mocked Path A workflow logic locally where possible: image tag resolution and Modal env contract.
  - Run mocked Path B DAG task chain without Modal/GPU by patching subprocess, HF upload, MLflow, and GitHub dispatch.
  - Run webhook relay request fixture using Hugging Face payload shape.

## Assumptions And References

- Hugging Face remains the model source of truth; MLflow tracks metrics/artifacts/promotion metadata but does not serve models.
- The app serves ONNX on CPU; Modal GPU is used only by `scripts/modal_train.py`.
- One-time external setup is acceptable for creating the Hugging Face webhook URL; after that, Path C is automatic.
- GitHub `repository_dispatch` supports external event-triggered workflows and custom payloads: [GitHub repository dispatch docs](https://docs.github.com/en/rest/repos/repos#create-a-repository-dispatch-event).
- Docker Hub publishing should use Docker login/build-push actions with secrets: [GitHub Docker publishing docs](https://docs.github.com/en/actions/tutorials/publish-packages/publish-docker-images).
- Hugging Face webhooks send JSON POST payloads with `repo.headSha`, `updatedRefs`, and optional `X-Webhook-Secret`: [HF webhooks docs](https://huggingface.co/docs/hub/en/webhooks).
- HF downloads support exact commit revisions through `hf_hub_download(..., revision=...)`: [HF download docs](https://huggingface.co/docs/huggingface_hub/en/guides/download).
- Modal supports GitHub Actions deployment with Modal tokens and `modal deploy`: [Modal CD docs](https://modal.com/docs/guide/continuous-deployment).
- MLflow should continue logging runs, parameters, metrics, and artifacts for auditability: [MLflow tracking docs](https://mlflow.org/docs/latest/ml/tracking/).
