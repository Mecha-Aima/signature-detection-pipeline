from PIL import Image

from app.core.pipeline import MLOpsPipeline


def test_log_inference_does_not_trigger_retraining(monkeypatch, tmp_path):
    pipeline = MLOpsPipeline(inferences_dir=tmp_path, retrain_batch_size=1, mlflow_uri="")

    def fail_if_called():
        raise AssertionError("reactive retraining should not run in the app")

    monkeypatch.setattr(pipeline, "check_and_trigger_retraining", fail_if_called)

    file_id = pipeline.log_inference(
        Image.new("RGB", (100, 100), color="white"),
        [{"xyxy": [10, 10, 20, 20], "cls": 0}],
    )

    assert (tmp_path / "images" / f"{file_id}.jpg").exists()
    assert (tmp_path / "labels" / f"{file_id}.txt").exists()
