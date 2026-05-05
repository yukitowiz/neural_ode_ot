from __future__ import annotations

from datetime import datetime
from pathlib import Path


class Logger:
    def __init__(self, output_dir: str | None = None, verbose: bool = True):
        self.verbose = verbose
        self.log_file = None
        if output_dir:
            path = Path(output_dir)
            path.mkdir(parents=True, exist_ok=True)
            self.log_file = path / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    def log(self, msg: str, level: str = "INFO") -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{level}] {msg}"
        if self.verbose:
            print(line)
        if self.log_file:
            with self.log_file.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def info(self, msg: str) -> None:
        self.log(msg, "INFO")

    def warning(self, msg: str) -> None:
        self.log(msg, "WARNING")

    def error(self, msg: str) -> None:
        self.log(msg, "ERROR")
