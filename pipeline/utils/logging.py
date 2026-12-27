from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path


class Logger:
    def __init__(self, output_dir: str | None = None, verbose: bool = True):
        self.verbose = verbose
        self.logger = logging.getLogger(
            f"PipelineLogger_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
        )
        self.logger.setLevel(logging.DEBUG)

        # Prevent log propagation to root logger to avoid duplicate logs
        self.logger.propagate = False

        # Formatter: includes filename and line number
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(filename)s:%(lineno)d] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        if self.verbose:
            sh = logging.StreamHandler(sys.stdout)
            sh.setLevel(logging.INFO)
            sh.setFormatter(formatter)
            self.logger.addHandler(sh)

        if output_dir:
            path = Path(output_dir)
            path.mkdir(parents=True, exist_ok=True)
            log_file = path / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(formatter)
            self.logger.addHandler(fh)

    def log(self, msg: str, level: str = "INFO") -> None:
        if level == "INFO":
            self.logger.info(msg, stacklevel=2)
        elif level == "WARNING":
            self.logger.warning(msg, stacklevel=2)
        elif level == "ERROR":
            self.logger.error(msg, stacklevel=2)
        elif level == "DEBUG":
            self.logger.debug(msg, stacklevel=2)
        else:
            self.logger.info(f"[{level}] {msg}", stacklevel=2)

    def info(self, msg: str, *args, **kwargs) -> None:
        kwargs.setdefault("stacklevel", 2)
        self.logger.info(msg, *args, **kwargs)

    def warning(self, msg: str, *args, **kwargs) -> None:
        kwargs.setdefault("stacklevel", 2)
        self.logger.warning(msg, *args, **kwargs)

    def error(self, msg: str, *args, **kwargs) -> None:
        kwargs.setdefault("stacklevel", 2)
        self.logger.error(msg, *args, **kwargs)

    def debug(self, msg: str, *args, **kwargs) -> None:
        kwargs.setdefault("stacklevel", 2)
        self.logger.debug(msg, *args, **kwargs)
