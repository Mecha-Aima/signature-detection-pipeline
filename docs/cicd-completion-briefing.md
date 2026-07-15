# CI/CD Pipeline Completion Briefing

> **Date**: 2026-07-15  
> **Status**: ✅ Complete — all code verified, tests passing, external setup done  
> **Commit**: feat: complete CI/CD pipeline with HF model source, Airflow promotion, and GitHub Actions deployment

---

## TL;DR

The end-to-end CI/CD pipeline is fully implemented and verified. All 20 tests pass, all static checks pass, the Docker runtime image builds clean (no scripts, no model weights), the Modal webhook relay is deployed and returning 401 on unauthenticated requests, and all external infrastructure (Hugging Face, GitHub, Docker Hub, Modal, Airflow, MLflow) is configured. The only remaining action is committing and pushing to `main`, which will trigger the first Path A deployment.

---

## Three-Path Pipeline Overview

| Path | Trigger | Flow |
|------|---------|------|
| **A — Code push** | `push` to `main` (app/Dockerfile/workflow changes) | Build & push Docker image to Docker Hub → deploy to Modal with `PRODUCTION_MODEL_REVISION` |
| **B — Airflow retraining** | `@hourly` schedule, threshold 150 inferences | Sync `.pt` from HF → Modal GPU training → validate on holdout → upload promoted weights to HF → dispatch GitHub Actions (`model_promoted`) |
| **C — HF webhook** | HF model repo `repo.content` update on `refs/heads/main` | Modal webhook relay validates secret → extracts commit SHA → dispatches GitHub Actions (`hf_model_updated`) |

All three paths converge through `.github/workflows/deploy.yml`, which deploys the requested Docker image tag + HF model revision to Modal. No `workflow_dispatch` — fully automated.

---

## Code Changes Made (This Session + Prior Agent)

### 1. Serving Image & Runtime Model Loading (Phase 1)

**Files changed**: `Dockerfile`, `app/api/deps.py`, `app/config.py`, `app/core/pipeline.py`, `app/core/model_resolver.py` (new), `docker-compose.yml`

- **`app/core/model_resolver.py`** (new): `resolve_model_path()` downloads `HF_MODEL_FILE` from `HF_REPO_ID` at the exact `SIGNO_MODEL_REVISION` via `hf_hub_download(revision=...)`. Falls back to local file if it exists and no revision is set.
- **`app/api/deps.py`**: `get_predictor()` now calls `resolve_model_path(settings)` instead of using the raw filesystem path.
- **`app/config.py`**: Added `HF_REPO_ID`, `HF_MODEL_FILE`, `HF_TOKEN`, `SIGNO_MODEL_REVISION`, `SIGNO_MODEL_CACHE_DIR` to `Settings`.
- **`app/core/pipeline.py`**: `check_and_trigger_retraining()` is now a no-op (`return None`). Reactive in-app retraining is permanently disabled. The pipeline logs inferences only.
- **`Dockerfile`**: Multi-stage build with `runtime` target. Copies `app/` only — no `scripts/`, no model weights. Runs as non-root `appuser`. Healthcheck on `/api/v1/health`.
- **`docker-compose.yml`**: Removed `scripts/` bind mount. Added HF env vars. Added security hardening (`no-new-privileges`, `cap_drop: ALL`, resource limits).

### 2. Airflow Promotion Path (Phase 2)

**Files changed**: `dags/retraining_pipeline_dag.py`

- **Threshold**: `RETRAIN_THRESHOLD = 150` (was 1).
- **New task `sync_current_weights`**: Downloads current `.pt` from Hugging Face before training, instead of relying on checked-in weights.
- **`promote_model`**: Uploads both `.pt` and `.onnx` to HF via `HfApi.upload_file`, captures the returned commit SHA as `model_revision`, logs promotion metadata to MLflow (`hf_revision`, holdout metrics, promotion source run ID).
- **New task `dispatch_deployment`**: Calls GitHub `repository_dispatch` with `event_type=model_promoted` and `client_payload` containing `image_tag` + `model_revision`.
- **Removed**: `notify_api_reload` task (local file copy + `/admin/reload-model` API call). Production deployment now converges through GitHub Actions only.

**Task graph**:
```
check_inference_count → decide_retrain
  ├── skip_retrain → done
  └── sync_current_weights → run_training → validate_new_model
        ├── promote_model → dispatch_deployment → done
        └── discard_model → done
```

### 3. GitHub Actions Deployment Convergence (Phase 3)

**Files changed**: `.github/workflows/deploy.yml` (new), `scripts/deploy_modal.py`

- **`.github/workflows/deploy.yml`** (new): Single deploy workflow.
  - Triggers: `push` on `main` (filtered to app/Dockerfile/workflow paths) + `repository_dispatch` (`model_promoted`, `hf_model_updated`).
  - No `workflow_dispatch` (satisfies no-manual-trigger constraint).
  - Path A (push): Resolves `image_tag` from commit SHA, `model_revision` from `vars.PRODUCTION_MODEL_REVISION`. Builds & pushes Docker image to Docker Hub with SHA + `prod` tags.
  - Path B/C (dispatch): Uses `image_tag` + `model_revision` from `client_payload`.
  - Deploys to Modal via `modal deploy -m scripts.deploy_modal` with env vars for image tag, model revision, HF config.
- **`scripts/deploy_modal.py`**: Now pulls from Docker Hub registry (`modal.Image.from_registry`) instead of building from local Dockerfile. Passes `SIGNO_MODEL_REVISION`, `HF_REPO_ID`, `HF_MODEL_FILE`, `SIGNO_MODEL_CACHE_DIR` as Modal env vars. Includes sys.path/module-unloading workaround for Modal's preloaded pydantic/typing_extensions.

### 4. Hugging Face Webhook Relay (Phase 4)

**Files changed**: `scripts/hf_webhook_relay.py` (new)

- Modal ASGI app (`app = modal.App(...)`) deployed separately from the serving app.
- `extract_model_revision()`: Validates event scope is `repo.content`, checks repo name against `expected_repo` (HF_REPO_ID), extracts `newSha` from `updatedRefs` where `ref == "refs/heads/main"`, falls back to `repo.headSha`.
- `dispatch_github_deploy()`: Calls GitHub `repository_dispatch` with `event_type=hf_model_updated`.
- `relay_app()`: FastAPI endpoint at `/`. Validates `X-Webhook-Secret` via `hmac.compare_digest`. Returns 401 on missing/wrong secret, 202 on valid secret but ignorable event, 200 on successful dispatch.
- No deploy logic in the relay — deployment is centralized in the GitHub workflow.

### 5. Tests & Static Verification (Phases 5-6)

**Files changed**: `pytest.ini` (new), `tests/conftest.py`, `tests/test_retraining_dag.py`, `tests/test_hf_webhook_relay.py` (new), `tests/test_model_resolver.py` (new), `tests/test_pipeline.py` (new)

- **`pytest.ini`**: Restricts test collection to `tests/` directory only.
- **`tests/test_model_resolver.py`**: Verifies HF download by exact revision + local file fallback.
- **`tests/test_pipeline.py`**: Verifies `log_inference()` does not trigger retraining.
- **`tests/test_hf_webhook_relay.py`**: Tests revision extraction from main ref + rejection of unrelated events.
- **`tests/test_retraining_dag.py`**: 13 tests covering DAG structure, threshold logic, promotion gate (better/worse/no-baseline), HF upload, GitHub dispatch. Uses Airflow stubs (no real Airflow installation needed).
- **`tests/conftest.py`**: Removed `import fitz` and dead `mock_pdf` fixture (fitz not in requirements, would break clean CI).

### 6. Bug Fixes (This Session)

| Bug | File | Fix |
|-----|------|-----|
| `import fitz` at module level breaks CI (PyMuPDF not in requirements) | `tests/conftest.py` | Removed import + dead `mock_pdf` fixture |
| `from __future__ import annotations` turns FastAPI param annotations into strings, but `Request`/`Header`/`HTTPException` imported inside function body → FastAPI can't resolve → 422 instead of 401 | `scripts/hf_webhook_relay.py` | Moved FastAPI imports to module level |
| Modal `App` variable named `webhook_app` but `modal deploy` expects `app` → "module has no attribute 'app'" | `scripts/hf_webhook_relay.py` | Renamed `webhook_app` → `app` |
| Binary checkpoint files (`.pt`, `.onnx`) tracked in git | `.gitignore` | Added `runs/retrain/latest_checkpoint.*` to `.gitignore`, untracked from git |

---

## Verification Results

### Test Suite: 20/20 ✅

| Test file | Tests | Coverage |
|-----------|-------|----------|
| `test_api.py` | 2 | Health check, image inference smoke test |
| `test_hf_webhook_relay.py` | 2 | Revision extraction from main ref, rejection of unrelated events |
| `test_model_resolver.py` | 2 | HF download by exact revision, local file fallback |
| `test_pipeline.py` | 1 | Reactive retraining is disabled (no-op) |
| `test_retraining_dag.py` | 13 | DAG structure, threshold logic, promotion gate, HF upload, GitHub dispatch |

### Static Checks: All ✅

- Python compilation (13 key files)
- YAML syntax (deploy.yml, docker-compose.yml, docker-compose-airflow.yaml)
- No `workflow_dispatch` trigger — only `push` + `repository_dispatch`
- `repository_dispatch` types: `model_promoted`, `hf_model_updated`
- Dockerfile uses `runtime` target, no `scripts/` or model weights
- `requirements.txt` has no forbidden deps (mlflow, airflow, torch, cuda, etc.)
- `docker-compose.yml` does not mount `scripts/`

### Docker Build: ✅

- `docker build --target runtime` succeeds
- `/app/scripts` absent from image
- `/app/models` empty — no `.pt` or `.onnx` files bundled

### Modal Webhook Relay: ✅

- Deployed as `signature-detection-hf-webhook-relay`
- URL: `https://mecha-aima--signature-detection-hf-webhook-relay-relay-app.modal.run`
- Returns 401 on unauthenticated requests

---

## Constraint Compliance

| Constraint (from cicd_plan.md) | Status |
|---|---|
| App image is CPU-only, no training deps | ✅ `requirements.txt` clean |
| No `scripts/` in runtime image | ✅ Dockerfile copies `app/` only |
| No model weights in Docker image | ✅ `/app/models` is empty |
| Reactive retraining disabled in app | ✅ `check_and_trigger_retraining()` returns `None` |
| No `workflow_dispatch` trigger | ✅ Only `push` + `repository_dispatch` |
| Hugging Face is model source of truth | ✅ `resolve_model_path()` downloads from HF |
| Airflow threshold = 150 | ✅ `RETRAIN_THRESHOLD = 150` |
| Airflow uploads to HF + dispatches GitHub | ✅ `promote_model` → `dispatch_deployment` |
| Webhook relay validates secret, no deploy logic | ✅ `hf_webhook_relay.py` |
| Deployment converges through single workflow | ✅ `.github/workflows/deploy.yml` |
| MLflow logs promotion metadata (not model serving) | ✅ `_configure_mlflow()` + `mlflow.log_param/metric` in `promote_model` |

---

## Manual Configuration Completed

### 1. Hugging Face ✅
- [x] Model repo: `Netsol-Interns/signo-signature-detection-model`
- [x] Uploaded `best_yolov9s.onnx` (28.9MB) and `best_yolov9s.pt` (87.8MB)
- [x] Latest commit SHA: `2ceef03551a19e71cb88b3c36de5a25449360ec2`
- [x] HF webhook configured on model repo (URL: Modal relay endpoint, secret: `HF_WEBHOOK_SECRET`)

### 2. GitHub Repository Secrets ✅
- [x] `DOCKERHUB_USERNAME`
- [x] `DOCKERHUB_TOKEN`
- [x] `MODAL_TOKEN_ID`
- [x] `MODAL_TOKEN_SECRET`
- [x] `HF_TOKEN`

### 3. GitHub Repository Variables ✅
- [x] `DOCKERHUB_REPOSITORY` = `aimenameer/signo`
- [x] `HF_REPO_ID` = `Netsol-Interns/signo-signature-detection-model`
- [x] `HF_MODEL_FILE` = `best_yolov9s.onnx`
- [x] `PRODUCTION_MODEL_REVISION` = `2ceef03551a19e71cb88b3c36de5a25449360ec2`

### 4. GitHub Dispatch Token ✅
- [x] Fine-grained PAT with Contents:write → `GITHUB_DISPATCH_TOKEN` in `.env`
- [x] `GITHUB_REPOSITORY` = `Mecha-Aima/signature-detection-pipeline` in `.env`

### 5. Docker Hub ✅
- [x] Repository: `aimenameer/signo`
- [x] Access token with push permission

### 6. Modal ✅
- [x] Token pair configured (`MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` in `.env`)
- [x] Webhook relay deployed: `signature-detection-hf-webhook-relay`
- [x] Relay endpoint verified (401 without secret)
- [x] Serving app previously deployed: `signature-detection-pipeline`

### 7. Airflow Environment ✅
All env vars in project root `.env`, read by `docker-compose-airflow.yaml`:
- [x] `HF_TOKEN`, `HF_REPO_ID`, `HF_MODEL_FILE`, `HF_WEIGHTS_FILE`
- [x] `DOCKERHUB_REPOSITORY`, `APP_IMAGE_TAG` (defaults to `prod`)
- [x] `GITHUB_REPOSITORY`, `GITHUB_DISPATCH_TOKEN`
- [x] `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT`
- [x] `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN`
- [x] `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`
- [x] Modal CLI in Airflow image (`requirements-airflow-extra.txt` has `modal>=0.65.0`)
- [x] Airflow can reach GitHub API + Hugging Face API (local Docker, outbound internet)

### 8. MLflow / DagsHub ✅
- [x] `MLFLOW_TRACKING_URI` = `https://dagshub.com/Mecha-Aima/signature-detection-pipeline.mlflow`
- [x] `DAGSHUB_USERNAME` = `Mecha-Aima`
- [x] `DAGSHUB_TOKEN` configured
- [x] `MLFLOW_EXPERIMENT` = `yolov9s-retrain-modal`

---

## What Happens When You Push to `main`

1. **GitHub Actions Path A triggers** (`.github/workflows/deploy.yml`)
2. Builds Docker runtime image (`--target runtime`), pushes to Docker Hub as `aimenameer/signo:<sha>` and `aimenameer/signo:prod`
3. Installs Modal CLI, runs `modal deploy -m scripts.deploy_modal` with:
   - `IMAGE_TAG` = `<commit-sha>` (or `prod`)
   - `SIGNO_MODEL_REVISION` = `2ceef03551a19e71cb88b3c36de5a25449360ec2` (from `PRODUCTION_MODEL_REVISION`)
   - `HF_REPO_ID`, `HF_MODEL_FILE`, `HF_TOKEN` from secrets/vars
4. Modal pulls the Docker Hub image, starts the ASGI app, app downloads ONNX from HF at the pinned revision
5. App is live and serving

**Subsequent promotions (Path B)**: Airflow trains → validates → uploads to HF → dispatches `model_promoted` → GitHub Actions deploys the `prod` image tag with the new `model_revision` → Modal redeploys with new model.

**Manual model updates (Path C)**: Push weights directly to HF model repo `main` → HF webhook fires → relay dispatches `hf_model_updated` → GitHub Actions deploys `prod` image with new `model_revision`.

---

## Files Changed Summary

| File | Change |
|------|--------|
| `.github/workflows/deploy.yml` | New — single convergence deploy workflow |
| `app/core/model_resolver.py` | New — HF-backed model resolver |
| `app/core/pipeline.py` | Reactive retraining disabled (no-op) |
| `app/api/deps.py` | Uses `resolve_model_path()` |
| `app/config.py` | Added HF + model revision settings |
| `app/main.py` | Lifespan warm-up adjusted |
| `Dockerfile` | Lean runtime target (app/ only) |
| `docker-compose.yml` | Removed scripts/ mount, added HF env, security hardening |
| `docker-compose-airflow.yaml` | Added GitHub/DockerHub/HF env vars |
| `dags/retraining_pipeline_dag.py` | Full refactor: HF sync, promote, dispatch (no local reload) |
| `scripts/deploy_modal.py` | Deploys from Docker Hub instead of local build |
| `scripts/hf_webhook_relay.py` | New — Modal ASGI webhook relay |
| `scripts/modal_train.py` | Minor updates |
| `requirements-airflow-extra.txt` | Added modal, huggingface_hub, mlflow |
| `pytest.ini` | New — restrict test collection to tests/ |
| `tests/conftest.py` | Removed fitz import + dead mock_pdf fixture |
| `tests/test_retraining_dag.py` | Expanded to 13 tests covering new DAG contracts |
| `tests/test_hf_webhook_relay.py` | New — webhook payload filtering tests |
| `tests/test_model_resolver.py` | New — HF model resolution tests |
| `tests/test_pipeline.py` | New — reactive retraining disabled test |
| `.gitignore` | Added runs/retrain artifacts, .DS_Store |
| `docs/cicd_plan.md` | Implementation plan |
| `docs/cicd-pipeline-implementation-diary.md` | Phase-by-phase diary |
| `docs/cicd-completion-briefing.md` | This document |