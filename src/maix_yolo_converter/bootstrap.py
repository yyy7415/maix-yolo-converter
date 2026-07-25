from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from .python_compat import MIN_PYTHON_VERSION
from .runtime_modules import CONVERSION_GROUPS, requirements_for_groups
from .dependency_resolution import (
    DependencyResolutionRequest,
    build_binary_install_command,
    collect_installed_packages,
    write_resolved_environment_manifest,
)


REQUIRED_MODULES = tuple(item.import_name for item in requirements_for_groups(CONVERSION_GROUPS))


def _venv_python(root: Path) -> Path:
    return root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def inspect_runtime(python: Path, include_accelerator: bool = True) -> dict[str, object]:
    if not python.is_file():
        return {"python": str(python), "basic_valid": False, "runtime_ready": False, "missing_modules": list(REQUIRED_MODULES)}
    accelerator_probe = """
try:
    import torch
    result["torch_version"] = str(torch.__version__)
    result["cuda_available"] = bool(torch.cuda.is_available())
    if result["cuda_available"]:
        result["cuda_devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
except Exception as exc:
    result["torch_error"] = str(exc)
""" if include_accelerator else ""
    code = f"""
import importlib.util, json, struct, sys
mods = {REQUIRED_MODULES!r}
def available(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False
missing = [name for name in mods if not available(name)]
result = {{
    "python": sys.executable,
    "version": ".".join(map(str, sys.version_info[:3])),
    "bits": struct.calcsize("P") * 8,
    "missing_modules": missing,
    "torch_version": "",
    "cuda_available": False,
    "cuda_devices": [],
}}
{accelerator_probe}
result["basic_valid"] = (
    sys.version_info[0] == {MIN_PYTHON_VERSION[0]}
    and sys.version_info[1] >= {MIN_PYTHON_VERSION[1]}
    and result["bits"] == 64
)
result["runtime_ready"] = result["basic_valid"] and not missing
print(json.dumps(result, ensure_ascii=False))
"""
    try:
        proc = subprocess.run(
            [str(python), "-c", code], timeout=30, capture_output=True,
            text=True, encoding="utf-8", errors="replace",
        )
        if proc.returncode == 0:
            return json.loads(proc.stdout.strip().splitlines()[-1])
        return {"python": str(python), "basic_valid": False, "runtime_ready": False, "error": proc.stderr.strip()}
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        return {"python": str(python), "basic_valid": False, "runtime_ready": False, "error": str(exc)}


def _ready(python: Path) -> bool:
    return bool(inspect_runtime(python, include_accelerator=False).get("runtime_ready"))


def merge_cached_accelerator(
    data_root: Path,
    python: Path,
    inspection: dict[str, object],
) -> dict[str, object]:
    """Reuse accelerator metadata from the last full probe during fast startup."""
    bootstrap = data_root / "config" / "bootstrap.json"
    try:
        cached = json.loads(bootstrap.read_text(encoding="utf-8"))
        cached_python = Path(str(cached.get("conversion_python") or "")).resolve()
        if cached_python != python.resolve():
            return inspection
        merged = dict(inspection)
        for key in ("torch_version", "cuda_available", "cuda_devices"):
            if key in cached:
                merged[key] = cached[key]
        return merged
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return inspection


def persist_runtime(
    data_root: Path,
    inspection: dict[str, object],
    mode: str,
    source: str,
    lock_hash: str = "",
    manifest_path: str = "",
    manifest_sha256: str = "",
) -> Path:
    bootstrap = data_root / "config" / "bootstrap.json"
    bootstrap.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2,
        "conversion_python": str(inspection.get("python") or ""),
        "data_root": str(data_root),
        "environment_mode": mode,
        "source": source,
        "validated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python_version": str(inspection.get("version") or ""),
        "bits": int(inspection.get("bits") or 0),
        "required_modules": list(REQUIRED_MODULES),
        "missing_modules": list(inspection.get("missing_modules") or []),
        "torch_version": str(inspection.get("torch_version") or ""),
        "cuda_available": bool(inspection.get("cuda_available")),
        "cuda_devices": list(inspection.get("cuda_devices") or []),
    }
    if lock_hash:
        payload["requirements_lock_sha256"] = lock_hash
    if not manifest_path:
        manifests = sorted((data_root / "history" / "setup").glob("resolved_environment_*.json"))
        if manifests:
            manifest_path = str(manifests[-1])
            manifest_sha256 = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
    if manifest_path:
        payload["resolved_manifest_path"] = manifest_path
        payload["resolved_manifest_sha256"] = manifest_sha256
    temporary = bootstrap.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, bootstrap)
    return bootstrap


def _launch(python: Path, project: Path, data_root: Path, mode: str, source: str, inspection: dict[str, object]) -> None:
    env = os.environ.copy()
    env.update({
        "MAIX_YOLO_PROJECT_ROOT": str(project),
        "MAIX_YOLO_DATA_ROOT": str(data_root),
        "MAIX_YOLO_CONVERSION_PYTHON": str(python),
        "MAIX_YOLO_ENVIRONMENT_MODE": mode,
        "MAIX_YOLO_PYTHON_SOURCE": source,
        "MAIX_YOLO_CUDA_AVAILABLE": "1" if inspection.get("cuda_available") else "0",
        "MAIX_YOLO_TORCH_VERSION": str(inspection.get("torch_version") or ""),
        "MAIX_YOLO_CUDA_DEVICES": json.dumps(inspection.get("cuda_devices") or [], ensure_ascii=False),
    })
    subprocess.Popen([str(python), "-m", "maix_yolo_converter"], cwd=project, env=env)


class BootstrapWindow:
    def __init__(self, project: Path, data_root: Path, base_python: Path, source: str = "") -> None:
        import tkinter as tk
        from tkinter import messagebox, ttk

        self.tk = tk
        self.messagebox = messagebox
        self.project = project
        self.data_root = data_root
        self.base_python = base_python
        self.source = source
        self.venv = data_root / "envs" / "converter"
        self.python = _venv_python(self.venv)
        self.cancelled = threading.Event()
        self.process: subprocess.Popen[str] | None = None
        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self.root = tk.Tk(); self.root.title("MaixYoloConverter 首次准备")
        self.root.geometry("760x520"); self.root.minsize(680, 460)
        body = ttk.Frame(self.root, padding=18); body.pack(fill="both", expand=True)
        ttk.Label(body, text="创建项目内转换环境", font=("Microsoft YaHei UI", 17, "bold")).pack(anchor="w")
        ttk.Label(body, text="只安装 GUI、ONNX、Ultralytics 和 CPU PT→ONNX 依赖；训练与 SAM2 的 CUDA 环境稍后单独选择。", wraplength=700).pack(anchor="w", pady=(6, 12))
        ttk.Label(body, text=f"目标：{self.venv}", wraplength=700).pack(anchor="w")
        self.progress = ttk.Progressbar(body, mode="indeterminate"); self.progress.pack(fill="x", pady=12)
        self.text = tk.Text(body, height=17, wrap="word"); self.text.pack(fill="both", expand=True)
        footer = ttk.Frame(body); footer.pack(fill="x", pady=(12, 0))
        self.cancel = ttk.Button(footer, text="取消", command=self._cancel); self.cancel.pack(side="right")
        self.start = ttk.Button(footer, text="开始准备", command=self._start); self.start.pack(side="right", padx=(0, 8))
        self.root.protocol("WM_DELETE_WINDOW", self._cancel)

    def run(self) -> int:
        self.root.mainloop()
        return 0

    def _start(self) -> None:
        if self.start["state"] == "disabled": return
        if not self.messagebox.askyesno("确认安装", "依赖下载可能需要数 GB。缓存和环境均写入项目数据目录。是否开始？"):
            return
        self.start.configure(state="disabled"); self.progress.start(12)
        threading.Thread(target=self._work, daemon=True).start()
        self.root.after(100, self._poll)

    def _work(self) -> None:
        try:
            self.data_root.mkdir(parents=True, exist_ok=True)
            log_dir = self.data_root / "history" / "setup"; log_dir.mkdir(parents=True, exist_ok=True)
            self.log_path = log_dir / f"bootstrap_{time.strftime('%Y%m%d_%H%M%S')}.log"
            commands = []
            lock = self.project / "requirements-converter.lock"
            sidecar = self.project / "requirements-converter.lock.sha256"
            expected = sidecar.read_text(encoding="utf-8").strip().split()[0].casefold()
            lock_hash = hashlib.sha256(lock.read_bytes()).hexdigest()
            if lock_hash != expected: raise RuntimeError("转换环境依赖锁文件 SHA-256 校验失败")
            if not self.python.is_file(): commands.append([str(self.base_python), "-m", "venv", str(self.venv)])
            commands.append(build_binary_install_command(DependencyResolutionRequest(self.python, packages=("pip",), upgrade_pip=True)))
            commands.append(build_binary_install_command(DependencyResolutionRequest(self.python, requirements_file=lock)))
            commands.append([str(self.python), "-m", "pip", "install", "--disable-pip-version-check", "--no-deps", "-e", str(self.project)])
            env = os.environ.copy(); env["PIP_CACHE_DIR"] = str(self.data_root / "cache" / "pip"); env["TEMP"] = env["TMP"] = str(self.data_root / "temp")
            Path(env["TEMP"]).mkdir(parents=True, exist_ok=True)
            for command in commands: self._command(command, env)
            inspection = inspect_runtime(self.python)
            if not inspection.get("runtime_ready"):
                raise RuntimeError("必要模块验证失败；请查看安装日志")
            packages = collect_installed_packages(self.python)
            write_resolved_environment_manifest(self.data_root, self.python, lock_hash, packages)
            if not inspection.get("runtime_ready"): raise RuntimeError("安装完成，但必要模块验证失败")
            persist_runtime(self.data_root, inspection, "managed", "项目转换环境", lock_hash)
            self.runtime_inspection = inspection
            self.events.put(("done", "转换环境已就绪，正在启动主界面"))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def _command(self, command: list[str], env: dict[str, str]) -> None:
        if self.cancelled.is_set(): raise RuntimeError("用户已取消")
        self.events.put(("log", "$ " + subprocess.list2cmdline(command)))
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env)
        assert self.process.stdout is not None
        for line in self.process.stdout:
            if self.cancelled.is_set(): self.process.terminate(); raise RuntimeError("用户已取消")
            self.events.put(("log", line.rstrip()))
            with self.log_path.open("a", encoding="utf-8") as stream: stream.write(line)
        if self.process.wait() and "--only-binary=:all:" in command:
            raise RuntimeError("未找到兼容二进制 wheel，已阻止源码编译，请更换 Python 版本或复用已有完整环境")
        if self.process.returncode: raise RuntimeError(f"命令失败，退出码 {self.process.returncode}")

    def _poll(self) -> None:
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "log": self.text.insert("end", value + "\n"); self.text.see("end")
                elif kind == "done":
                    self.progress.stop(); self.messagebox.showinfo("准备完成", value)
                    _launch(self.python, self.project, self.data_root, "managed", "项目转换环境", self.runtime_inspection)
                    self.root.destroy(); return
                elif kind == "error":
                    self.progress.stop(); self.start.configure(state="normal"); self.messagebox.showerror("准备失败", value + "\n\n已下载缓存会保留，可直接重试。")
        except queue.Empty: pass
        self.root.after(100, self._poll)

    def _cancel(self) -> None:
        self.cancelled.set()
        if self.process and self.process.poll() is None: self.process.terminate()
        self.root.destroy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--base-python", type=Path, required=True)
    parser.add_argument("--source", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    base = merge_cached_accelerator(
        args.data_root,
        args.base_python,
        inspect_runtime(args.base_python, include_accelerator=False),
    )
    if args.dry_run:
        managed_python = _venv_python(args.data_root / "envs" / "converter")
        managed = (
            base
            if managed_python.resolve() == args.base_python.resolve()
            else merge_cached_accelerator(
                args.data_root,
                managed_python,
                inspect_runtime(managed_python, include_accelerator=False),
            )
        )
        if base.get("runtime_ready"):
            action = "reuse_existing"
            selected = str(base.get("python") or args.base_python)
        elif managed.get("runtime_ready"):
            action = "reuse_managed"
            selected = str(managed.get("python") or managed_python)
        else:
            action = "create_managed"
            selected = str(args.base_python)
        print(json.dumps({"action": action, "selected": selected, "base": base, "managed": managed}, ensure_ascii=False))
        return 0 if action != "create_managed" else 2
    if base.get("runtime_ready"):
        managed_python = _venv_python(args.data_root / "envs" / "converter")
        mode = "managed" if Path(str(base["python"])).resolve() == managed_python.resolve() else "adopted"
        source = args.source or ("项目转换环境" if mode == "managed" else "现有兼容环境")
        persist_runtime(args.data_root, base, mode, source)
        _launch(Path(str(base["python"])), args.project_root, args.data_root, mode, source, base)
        return 0
    managed_python = _venv_python(args.data_root / "envs" / "converter")
    managed = merge_cached_accelerator(
        args.data_root,
        managed_python,
        inspect_runtime(managed_python, include_accelerator=False),
    )
    if managed.get("runtime_ready"):
        persist_runtime(args.data_root, managed, "managed", "项目转换环境")
        _launch(managed_python, args.project_root, args.data_root, "managed", "项目转换环境", managed)
        return 0
    return BootstrapWindow(args.project_root, args.data_root, args.base_python, args.source).run()


if __name__ == "__main__":
    raise SystemExit(main())
