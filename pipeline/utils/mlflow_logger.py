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
        self.cfg = cfg
        self.enabled = getattr(cfg, "enabled", False) if cfg is not None else False
        self._mlflow = None
        self._active_run = None

        if self.enabled:
            try:
                import mlflow
                self._mlflow = mlflow
                tracking_uri = (
                    getattr(cfg, "tracking_uri", None)
                    or os.environ.get("MLFLOW_TRACKING_URI")
                    or "sqlite:///mlflow.db"
                )
                self._mlflow.set_tracking_uri(tracking_uri)
                exp_name = getattr(cfg, "experiment_name", None) or "brain_aging_neural_ode"
                try:
                    self._mlflow.set_experiment(exp_name)
                except Exception as exp_err:
                    print(f"[MLflowTracker] Note on set_experiment: {exp_err}")
            except ImportError:
                print("[MLflowTracker] mlflow is not installed. Disabling MLflow tracking.")
                self.enabled = False
            except Exception as init_err:
                print(f"[MLflowTracker] Error initializing MLflow: {init_err}. Disabling tracking.")
                self.enabled = False

    def start_run(self, run_name: str | None = None):
        if not self.enabled or self._mlflow is None:
            return
        try:
            log_sys = getattr(self.cfg, "log_system_metrics", True)
            if log_sys:
                try:
                    interval = getattr(self.cfg, "system_metrics_sampling_interval", 10)
                    samples = getattr(self.cfg, "system_metrics_samples_before_logging", 1)
                    if hasattr(self._mlflow, "set_system_metrics_sampling_interval"):
                        self._mlflow.set_system_metrics_sampling_interval(interval)
                    if hasattr(self._mlflow, "set_system_metrics_samples_before_logging"):
                        self._mlflow.set_system_metrics_samples_before_logging(samples)
                    if hasattr(self._mlflow, "enable_system_metrics_logging"):
                        self._mlflow.enable_system_metrics_logging()
                except Exception as sys_err:
                    print(f"[MLflowTracker] Note on system metrics setup: {sys_err}")

            if self._mlflow.active_run() is not None:
                active_id = getattr(self._mlflow.active_run().info, "run_id", "unknown")
                print(f"[MLflowTracker WARNING] Leaked active run detected (ID: {active_id}) before starting '{run_name}'. Closing it as FAILED.")
                try:
                    self._mlflow.end_run(status="FAILED")
                except Exception as end_err:
                    print(f"[MLflowTracker ERROR] Failed to terminate leaked run {active_id}: {end_err}")

            self._active_run = self._mlflow.start_run(
                run_name=run_name,
                log_system_metrics=log_sys,
            )
        except Exception as e:
            print(f"[MLflowTracker] Failed to start run: {e}")

    def set_tag(self, key: str, value: Any):
        if not self.enabled or self._mlflow is None:
            return
        try:
            self._mlflow.set_tag(key, str(value))
        except Exception as e:
            print(f"[MLflowTracker WARNING] Failed to set tag '{key}': {e}")

    def set_tags(self, tags: dict[str, Any]):
        if not self.enabled or self._mlflow is None:
            return
        try:
            self._mlflow.set_tags({k: str(v) for k, v in tags.items()})
        except Exception as e:
            print(f"[MLflowTracker WARNING] Failed to set tags: {e}")

    def set_description(self, markdown_text: str):
        self.set_tag("mlflow.note.content", markdown_text)

    def log_param(self, key: str, value: Any):
        if not self.enabled or self._mlflow is None:
            return
        try:
            self._mlflow.log_param(key, value)
        except Exception as e:
            print(f"[MLflowTracker WARNING] Failed to log param '{key}': {e}")

    def log_params(self, params: dict[str, Any]):
        if not self.enabled or self._mlflow is None:
            return
        try:
            self._mlflow.log_params(params)
        except Exception as e:
            print(f"[MLflowTracker WARNING] Failed to log params: {e}")

    def log_metric(self, key: str, value: float, step: int | None = None):
        if not self.enabled or self._mlflow is None:
            return
        try:
            self._mlflow.log_metric(key, float(value), step=step)
        except Exception as e:
            print(f"[MLflowTracker WARNING] Failed to log metric '{key}': {e}")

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
            print(f"[MLflowTracker WARNING] Failed to log figure {artifact_file}: {e}")

    def log_artifact(self, local_path: str, artifact_path: str | None = None):
        if not self.enabled or self._mlflow is None or not os.path.exists(local_path):
            return
        try:
            self._mlflow.log_artifact(local_path, artifact_path=artifact_path)
        except Exception as e:
            print(f"[MLflowTracker WARNING] Failed to log artifact {local_path}: {e}")

    def end_run(self, status: str = "FINISHED"):
        if not self.enabled or self._mlflow is None:
            return
        try:
            self._mlflow.end_run(status=status)
        except Exception as e:
            print(f"[MLflowTracker WARNING] Failed to end run with status '{status}': {e}")
