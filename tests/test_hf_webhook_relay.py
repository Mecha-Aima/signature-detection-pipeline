from scripts.hf_webhook_relay import extract_model_revision


def test_extract_model_revision_from_main_ref():
    payload = {
        "event": {"scope": "repo.content"},
        "repo": {"name": "owner/model", "headSha": "fallback"},
        "updatedRefs": [
            {"ref": "refs/heads/dev", "newSha": "devsha"},
            {"ref": "refs/heads/main", "newSha": "mainsha"},
        ],
    }

    assert extract_model_revision(payload, expected_repo="owner/model") == "mainsha"


def test_extract_model_revision_rejects_unrelated_event():
    payload = {
        "event": {"scope": "discussion"},
        "repo": {"name": "owner/model", "headSha": "sha"},
    }

    try:
        extract_model_revision(payload, expected_repo="owner/model")
    except ValueError as exc:
        assert "non-content" in str(exc)
    else:
        raise AssertionError("expected unrelated event to be rejected")
