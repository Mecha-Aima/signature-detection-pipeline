
import importlib.util
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DAG_PATH = REPO_ROOT / "dags" / "retraining_pipeline_dag.py"


def _load_dag_module():
    _install_airflow_test_stubs()
    spec = importlib.util.spec_from_file_location("retraining_pipeline_dag", DAG_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["retraining_pipeline_dag"] = module
    spec.loader.exec_module(module)
    return module


def _install_airflow_test_stubs():
    if "airflow" in sys.modules:
        return

    airflow_module = types.ModuleType("airflow")
    operators_module = types.ModuleType("airflow.operators")
    python_module = types.ModuleType("airflow.operators.python")
    empty_module = types.ModuleType("airflow.operators.empty")

    class FakeDAG:
        def __init__(self, dag_id, **kwargs):
            self.dag_id = dag_id
            self.tasks = []
            self.task_ids = []

        def add_task(self, task):
            self.tasks.append(task)
            self.task_ids.append(task.task_id)

        def get_task(self, task_id):
            return next(task for task in self.tasks if task.task_id == task_id)

        def test_cycle(self):
            return None

    class FakeOperator:
        def __init__(self, task_id, dag=None, trigger_rule="all_success", **kwargs):
            self.task_id = task_id
            self.trigger_rule = trigger_rule
            self.downstream = []
            if dag is not None:
                dag.add_task(self)

        def __rshift__(self, other):
            self.downstream.append(other)
            return other

    class FakePythonOperator(FakeOperator):
        pass

    class FakeBranchPythonOperator(FakeOperator):
        pass

    class FakeEmptyOperator(FakeOperator):
        pass

    airflow_module.DAG = FakeDAG
    python_module.PythonOperator = FakePythonOperator
    python_module.BranchPythonOperator = FakeBranchPythonOperator
    empty_module.EmptyOperator = FakeEmptyOperator

    sys.modules["airflow"] = airflow_module
    sys.modules["airflow.operators"] = operators_module
    sys.modules["airflow.operators.python"] = python_module
    sys.modules["airflow.operators.empty"] = empty_module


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
        "sync_current_weights", "run_training", "validate_new_model",
        "promote_model", "dispatch_deployment", "discard_model",
        "flush_inferences", "done",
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

class FakeSubprocessResult:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


def test_check_inference_count_zero(dag_module, monkeypatch):
    monkeypatch.setattr(
        "subprocess.run",
        lambda *a, **kw: FakeSubprocessResult(stdout="INFERENCE_COUNT:0\n"),
    )
    ti = FakeTI()
    dag_module.check_inference_count(ti=ti)
    assert ti.xcom_pull(key="inference_count") == 0


def test_check_inference_count_nonzero(dag_module, monkeypatch):
    monkeypatch.setattr(
        "subprocess.run",
        lambda *a, **kw: FakeSubprocessResult(stdout="INFERENCE_COUNT:5\n"),
    )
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
    assert result == "sync_current_weights"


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
# 2. LOGIC TESTS -- promote_model / dispatch_deployment
# ---------------------------------------------------------------------------

def test_promote_model_uploads_to_hf_and_records_revision(dag_module, tmp_path, monkeypatch):
    new_pt = tmp_path / "source" / "new.pt"
    new_onnx = tmp_path / "source" / "new.onnx"
    new_pt.parent.mkdir(parents=True)
    new_pt.write_bytes(b"fake pt weights")
    new_onnx.write_bytes(b"fake onnx weights")

    uploads = []

    class FakeCommit:
        oid = "abc123revision"

    class FakeHfApi:
        def __init__(self, token):
            assert token == "hf-token"

        def create_repo(self, **kwargs):
            assert kwargs["repo_id"] == dag_module.HF_REPO_ID

        def upload_file(self, **kwargs):
            uploads.append(kwargs["path_in_repo"])
            return FakeCommit()

    monkeypatch.setenv("HF_TOKEN", "hf-token")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(dag_module, "HfApi", FakeHfApi)

    ti = FakeTI()
    ti.xcom_push(key="training_result", value={
        "new_pt_path": str(new_pt), "new_onnx_path": str(new_onnx), "run_id": "jkl012",
    })
    dag_module.promote_model(ti=ti)

    assert uploads == [dag_module.HF_WEIGHTS_FILE, dag_module.HF_MODEL_FILE]
    assert ti.xcom_pull(key="model_revision") == "abc123revision"


def test_dispatch_deployment_posts_repository_dispatch(dag_module, monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

    captured = {}

    def fake_post(url, headers, json, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return FakeResponse()

    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GITHUB_DISPATCH_TOKEN", "gh-token")
    monkeypatch.setattr("requests.post", fake_post)
    ti = FakeTI()
    ti.xcom_push(key="model_revision", value="abc123revision")

    dag_module.dispatch_deployment(ti=ti)

    assert captured["url"] == "https://api.github.com/repos/owner/repo/dispatches"
    assert captured["json"]["event_type"] == "model_promoted"
    assert captured["json"]["client_payload"]["model_revision"] == "abc123revision"
