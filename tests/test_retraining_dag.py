
import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DAG_PATH = REPO_ROOT / "dags" / "retraining_pipeline_dag.py"


def _load_dag_module():
    spec = importlib.util.spec_from_file_location("retraining_pipeline_dag", DAG_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["retraining_pipeline_dag"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def dag_module():
    return _load_dag_module()


class FakeTI:
    """
    Minimal stand-in for Airflow's TaskInstance, just enough to support the
    xcom_push/xcom_pull calls our task functions make. Avoids needing a real
    Airflow metadata database to unit test task logic.
    """

    def __init__(self):
        self._store = {}

    def xcom_push(self, key, value):
        self._store[key] = value

    def xcom_pull(self, key=None, task_ids=None):
        return self._store.get(key)


# ---------------------------------------------------------------------------
# 1. STRUCTURE TESTS
# ---------------------------------------------------------------------------

def test_dag_file_parses_without_import_errors(dag_module):
    """Catches syntax errors and bad Airflow API usage (e.g. renamed params)."""
    assert dag_module.dag is not None
    assert dag_module.dag.dag_id == "signature_detection_retraining"


def test_dag_has_expected_tasks(dag_module):
    expected_task_ids = {
        "check_inference_count", "decide_retrain", "skip_retrain",
        "run_training", "validate_new_model", "promote_model",
        "discard_model", "notify_api_reload", "done",
    }
    actual_task_ids = set(dag_module.dag.task_ids)
    assert actual_task_ids == expected_task_ids


def test_dag_has_no_cycles(dag_module):
    # DagBag/DAG construction already raises on cycles, but this makes the
    # intent explicit and gives a clear failure message if that ever changes.
    dag_module.dag.test_cycle()


def test_done_task_has_correct_trigger_rule(dag_module):
    done_task = dag_module.dag.get_task("done")
    assert done_task.trigger_rule == "none_failed_min_one_success"


# ---------------------------------------------------------------------------
# 2. LOGIC TESTS -- check_inference_count / decide_retrain
# ---------------------------------------------------------------------------

def test_check_inference_count_empty_directory(dag_module, tmp_path, monkeypatch):
    monkeypatch.setattr(dag_module, "DATA_DIR", tmp_path / "no_such_dir")
    ti = FakeTI()
    dag_module.check_inference_count(ti=ti)
    assert ti.xcom_pull(key="inference_count") == 0


def test_check_inference_count_counts_files(dag_module, tmp_path, monkeypatch):
    images_dir = tmp_path / "inferences" / "images"
    images_dir.mkdir(parents=True)
    for i in range(5):
        (images_dir / f"img_{i}.jpg").touch()

    monkeypatch.setattr(dag_module, "DATA_DIR", tmp_path / "inferences")
    ti = FakeTI()
    dag_module.check_inference_count(ti=ti)
    assert ti.xcom_pull(key="inference_count") == 5


def test_decide_retrain_below_threshold_skips(dag_module, monkeypatch):
    monkeypatch.setattr(dag_module, "RETRAIN_THRESHOLD", 1000)
    ti = FakeTI()
    ti.xcom_push(key="inference_count", value=42)
    result = dag_module.decide_retrain(ti=ti)
    assert result == "skip_retrain"


def test_decide_retrain_at_threshold_trains(dag_module, monkeypatch):
    monkeypatch.setattr(dag_module, "RETRAIN_THRESHOLD", 1000)
    ti = FakeTI()
    ti.xcom_push(key="inference_count", value=1000)
    result = dag_module.decide_retrain(ti=ti)
    assert result == "run_training"


# ---------------------------------------------------------------------------
# 2. LOGIC TESTS -- validate_new_model (the promotion safety gate)
# ---------------------------------------------------------------------------

def test_validate_new_model_no_baseline_promotes(dag_module, tmp_path, monkeypatch):
    """First-ever run: no baseline file exists yet, so the new model should promote."""
    monkeypatch.setattr(dag_module, "WORK_DIR", tmp_path / "retrain")
    ti = FakeTI()
    ti.xcom_push(key="training_result", value={"best_mAP50_95": 0.60, "run_id": "abc123"})
    result = dag_module.validate_new_model(ti=ti)
    assert result == "promote_model"
    baseline_file = tmp_path / "retrain" / "baseline_mAP.json"
    assert baseline_file.exists()


def test_validate_new_model_better_than_baseline_promotes(dag_module, tmp_path, monkeypatch):
    work_dir = tmp_path / "retrain"
    work_dir.mkdir(parents=True)
    (work_dir / "baseline_mAP.json").write_text('{"best_mAP50_95": 0.70}')

    monkeypatch.setattr(dag_module, "WORK_DIR", work_dir)
    ti = FakeTI()
    ti.xcom_push(key="training_result", value={"best_mAP50_95": 0.75, "run_id": "def456"})
    result = dag_module.validate_new_model(ti=ti)
    assert result == "promote_model"


def test_validate_new_model_worse_than_baseline_discards(dag_module, tmp_path, monkeypatch):
    work_dir = tmp_path / "retrain"
    work_dir.mkdir(parents=True)
    (work_dir / "baseline_mAP.json").write_text('{"best_mAP50_95": 0.70}')

    monkeypatch.setattr(dag_module, "WORK_DIR", work_dir)
    ti = FakeTI()
    ti.xcom_push(key="training_result", value={"best_mAP50_95": 0.65, "run_id": "ghi789"})
    result = dag_module.validate_new_model(ti=ti)
    assert result == "discard_model"
    # baseline must NOT be overwritten when the new model is worse
    import json
    assert json.loads((work_dir / "baseline_mAP.json").read_text())["best_mAP50_95"] == 0.70


# ---------------------------------------------------------------------------
# 2. LOGIC TESTS -- promote_model (real file operations)
# ---------------------------------------------------------------------------

def test_promote_model_copies_files_to_deployment_paths(dag_module, tmp_path, monkeypatch):
    new_pt = tmp_path / "source" / "new.pt"
    new_onnx = tmp_path / "source" / "new.onnx"
    new_pt.parent.mkdir(parents=True)
    new_pt.write_bytes(b"fake pt weights")
    new_onnx.write_bytes(b"fake onnx weights")

    deploy_pt = tmp_path / "models" / "best_yolov9s.pt"
    deploy_onnx = tmp_path / "models" / "best_yolov9s.onnx"
    monkeypatch.setattr(dag_module, "CURRENT_WEIGHTS", deploy_pt)
    monkeypatch.setattr(dag_module, "CURRENT_ONNX", deploy_onnx)

    ti = FakeTI()
    ti.xcom_push(key="training_result", value={
        "new_pt_path": str(new_pt), "new_onnx_path": str(new_onnx), "run_id": "jkl012",
    })
    dag_module.promote_model(ti=ti)

    assert deploy_pt.exists()
    assert deploy_pt.read_bytes() == b"fake pt weights"
    assert deploy_onnx.exists()
    assert deploy_onnx.read_bytes() == b"fake onnx weights"


# ---------------------------------------------------------------------------
# 2. LOGIC TESTS -- notify_api_reload (mocked HTTP call)
# ---------------------------------------------------------------------------

def test_notify_api_reload_success(dag_module, monkeypatch, capsys):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"status": "reloaded", "model_path": "models/best_yolov9s.onnx"}

    def fake_post(url, timeout):
        assert url == "http://app:8000/api/v1/admin/reload-model"
        return FakeResponse()

    monkeypatch.setattr("requests.post", fake_post)
    dag_module.notify_api_reload(ti=FakeTI())
    captured = capsys.readouterr()
    assert "FastAPI reloaded model" in captured.out


def test_notify_api_reload_handles_connection_failure_gracefully(dag_module, monkeypatch, capsys):
    """
    The DAG should NOT crash if the API is unreachable -- the model is
    already promoted on disk at this point, so a failed notification is a
    warning, not a pipeline failure. See the comment in notify_api_reload
    for why this is a deliberate design choice.
    """
    def fake_post(url, timeout):
        raise ConnectionError("API unreachable")

    monkeypatch.setattr("requests.post", fake_post)
    dag_module.notify_api_reload(ti=FakeTI())  # must not raise
    captured = capsys.readouterr()
    assert "WARNING" in captured.out