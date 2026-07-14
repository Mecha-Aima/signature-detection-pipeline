from __future__ import annotations

import shutil
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


class MLOpsPipeline:
    def __init__(
        self,
        inferences_dir: Path,
        retrain_batch_size: int = 1000,
        mlflow_uri: str = "file:///tmp/mlruns",
        experiment_name: str = "signo",
    ):
        self.inferences_dir = Path(inferences_dir)
        self.images_dir = self.inferences_dir / "images"
        self.labels_dir = self.inferences_dir / "labels"
        self.retrain_batch_size = retrain_batch_size
        self.mlflow_uri = mlflow_uri
        self.experiment_name = experiment_name
        self.is_training = False
        self._training_lock = threading.Lock()

        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.labels_dir.mkdir(parents=True, exist_ok=True)

        if MLFLOW_AVAILABLE and self.mlflow_uri:
            mlflow.set_tracking_uri(self.mlflow_uri)
            mlflow.set_experiment(self.experiment_name)

    def log_inference(self, image: Image.Image, detections: list[dict[str, Any]]) -> str:
        file_id = uuid.uuid4().hex
        image_path = self.images_dir / f"{file_id}.jpg"
        label_path = self.labels_dir / f"{file_id}.txt"

        image.save(image_path, format="JPEG")

        width, height = image.size
        lines = []
        for detection in detections:
            x1, y1, x2, y2 = detection["xyxy"]
            x_center = ((x1 + x2) / 2.0) / width
            y_center = ((y1 + y2) / 2.0) / height
            w_norm = (x2 - x1) / width
            h_norm = (y2 - y1) / height
            cls = int(detection.get("cls", 0))
            lines.append(
                f"{cls} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"
            )

        label_path.write_text("\n".join(lines), encoding="utf-8")
        self.check_and_trigger_retraining()
        return file_id

    def count_logged_inferences(self) -> int:
        image_files = list(self.images_dir.glob("*.jpg"))
        image_files += list(self.images_dir.glob("*.jpeg"))
        image_files += list(self.images_dir.glob("*.png"))
        image_files += list(self.images_dir.glob("*.bmp"))
        image_files += list(self.images_dir.glob("*.webp"))
        return len(image_files)

    def check_and_trigger_retraining(self) -> None:
        if self.is_training:
            return

        if self.count_logged_inferences() >= self.retrain_batch_size:
            threading.Thread(target=self._run_retraining_cycle, daemon=True).start()

    def _run_retraining_cycle(self) -> None:
        with self._training_lock:
            if self.is_training:
                return
            self.is_training = True

        try:
            root_dir = Path(__file__).resolve().parents[2]
            training_script = root_dir / "scripts" / "train.py"
            command = ["python", str(training_script), "--data-dir", str(self.inferences_dir)]

            if MLFLOW_AVAILABLE and self.mlflow_uri:
                mlflow.set_tracking_uri(self.mlflow_uri)
                mlflow.set_experiment(self.experiment_name)
                with mlflow.start_run(run_name="automated_retraining"):
                    mlflow.log_param("retrain_batch_size", self.retrain_batch_size)
                    mlflow.log_param("inference_count", self.count_logged_inferences())
                    subprocess.run(command, check=True, cwd=root_dir)

                    candidate_model = root_dir / "models" / "best_yolov9s.onnx"
                    if candidate_model.exists():
                        mlflow.log_artifact(str(candidate_model), artifact_path="model")
            else:
                subprocess.run(command, check=True, cwd=root_dir)

        except subprocess.CalledProcessError:
            pass
        except Exception:
            pass
        finally:
            self.is_training = False

    def export_retrained_model(self, destination: Path) -> None:
        model_path = Path(__file__).resolve().parents[2] / "models" / "best_yolov9s.onnx"
        if model_path.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(model_path, destination)
