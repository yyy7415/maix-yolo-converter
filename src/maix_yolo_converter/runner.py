from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path
from typing import Callable

from .templates import has_shell_operators

LogCallback = Callable[[str], None]


class CommandRunner:
    def __init__(self) -> None:
        self._process: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def cancel(self) -> None:
        with self._lock:
            proc = self._process
        if proc and proc.poll() is None:
            proc.terminate()

    def run(self, command: str, cwd: Path, on_log: LogCallback | None = None) -> int:
        on_log = on_log or (lambda line: None)
        shell = has_shell_operators(command)
        on_log(f"$ {command}\n")
        process_command = command
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        if os.name == "nt" and shell:
            process_command = f"chcp 65001>nul && {command}"
        proc = subprocess.Popen(
            process_command,
            cwd=str(cwd),
            shell=shell,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        with self._lock:
            self._process = proc
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                on_log(line)
            return proc.wait()
        finally:
            with self._lock:
                self._process = None
