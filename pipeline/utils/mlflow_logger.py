from __future__ import annotations
import os
from typing import Any
from pipeline.config import MLflowConfig


class MLflowTracker:
    """
    Graceful wrapper around MLflow tracking.
    If mlflow is not installed or enabled is False, all operations are safe no-ops.
    """

    def __init__(self, cfg: MLflowConfig | None = None, default_run_name: str | None = None):
        self.enabled = getattr(cfg, "enabled", False) if cfg is not None else False
        self._mlflow = None
        self._active_run = None

        if self.enabled:
            try:
                import mlflow
                self._mlflow = mlflow
                if getattr(cfg, "tracking_uri", None):
                    self._mlflow.set_tracking_uri(cfg.tracking_uri)
                if getattr(cfg, "experiment_name", None):
                    self._mlflow.set_experiment(cfg.experiment_name)
            except ImportError:
                print("[MLflowTracker] mlflow is not installed. Disabling MLflow tracking.")
                self.enabled = False

    def start_run(self, run_name: str | None = None):
        if not self.enabled or self._mlflow is None:
            return
        try:
            self._active_run = self._mlflow.start_run(run_name=run_name)
        except Exception as e:
            print(f"[MLflowTracker] Failed to start run: {e}")

    def log_param(self, key: str, value: Any):
        if not self.enabled or self._mlflow is None:
            return
        try:
            self._mlflow.log_param(key, value)
        except Exception:
            pass

    def log_params(self, params: dict[str, Any]):
        if not self.enabled or self._mlflow is None:
            return
        try:
            self._mlflow.log_params(params)
        except Exception:
            pass

    def log_metric(self, key: str, value: float, step: int | None = None):
        if not self.enabled or self._mlflow is None:
            return
        try:
            self._mlflow.log_metric(key, float(value), step=step)
        except Exception:
            pass

    def log_metrics(self, metrics: dict[str, float], step: int | None = None):
        if not self.enabled or self._mlflow is None:
            return
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                self.log_metric(k, v, step=step)

    def log_figure(self, fig, artifact_file: str):
        if not self.enabled or self._mlflow is None:
            return
        try:
            self._mlflow.log_figure(fig, artifact_file)
        except Exception as e:
            print(f"[MLflowTracker] Failed to log figure {artifact_file}: {e}")

    def log_artifact(self, local_path: str):
        if not self.enabled or self._mlflow is None or not os.path.exists(local_path):
            return
        try:
            self._mlflow.log_artifact(local_path)
        except Exception as e:
            print(f"[MLflowTracker] Failed to log artifact {local_path}: {e}")

    def end_run(self):
        if not self.enabled or self._mlflow is None:
            return
        try:
            self._mlflow.end_run()
        except Exception:
            pass
