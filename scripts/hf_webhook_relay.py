from __future__ import annotations

import hmac
import os
from typing import Any

import modal
import requests
from fastapi import FastAPI, Header, HTTPException, Request


GITHUB_API_URL = "https://api.github.com"


def extract_model_revision(payload: dict[str, Any], expected_repo: str | None = None) -> str:
    event = payload.get("event", {})
    event_scope = event.get("scope") if isinstance(event, dict) else None
    repo = payload.get("repo", {})
    repo_name = repo.get("name") or repo.get("id")

    if event_scope != "repo.content":
        raise ValueError(f"Ignoring non-content Hugging Face event: {event_scope}")

    if expected_repo and repo_name and repo_name != expected_repo:
        raise ValueError(f"Ignoring event for unexpected repo: {repo_name}")

    updated_refs = payload.get("updatedRefs") or payload.get("updated_refs") or []
    for updated_ref in updated_refs:
        if updated_ref.get("ref") == "refs/heads/main" and updated_ref.get("newSha"):
            return updated_ref["newSha"]

    head_sha = repo.get("headSha")
    if head_sha:
        return head_sha

    raise ValueError("Hugging Face webhook payload did not include a model revision.")


def dispatch_github_deploy(repository: str, token: str, model_revision: str, image_tag: str) -> None:
    response = requests.post(
        f"{GITHUB_API_URL}/repos/{repository}/dispatches",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        json={
            "event_type": "hf_model_updated",
            "client_payload": {
                "image_tag": image_tag,
                "model_revision": model_revision,
                "source": "huggingface-webhook",
            },
        },
        timeout=30,
    )
    response.raise_for_status()


app = modal.App("signature-detection-hf-webhook-relay")
image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi", "requests")


@app.function(
    image=image,
    secrets=[modal.Secret.from_dict(dict(os.environ))],
    scaledown_window=300,
)
@modal.asgi_app()
def relay_app():
    api = FastAPI(title="Hugging Face Webhook Relay")

    @api.post("/")
    async def handle_webhook(
        request: Request,
        x_webhook_secret: str | None = Header(default=None),
    ) -> dict[str, str]:
        expected_secret = os.environ.get("HF_WEBHOOK_SECRET")
        if not expected_secret:
            raise HTTPException(status_code=500, detail="HF_WEBHOOK_SECRET is not configured.")
        if not x_webhook_secret or not hmac.compare_digest(x_webhook_secret, expected_secret):
            raise HTTPException(status_code=401, detail="Invalid webhook secret.")

        payload = await request.json()
        try:
            model_revision = extract_model_revision(payload, os.environ.get("HF_REPO_ID"))
        except ValueError as exc:
            raise HTTPException(status_code=202, detail=str(exc)) from exc

        dispatch_github_deploy(
            repository=os.environ["GITHUB_REPOSITORY"],
            token=os.environ["GITHUB_DISPATCH_TOKEN"],
            model_revision=model_revision,
            image_tag=os.environ.get("APP_IMAGE_TAG", "prod"),
        )
        return {"status": "dispatched", "model_revision": model_revision}

    return api
