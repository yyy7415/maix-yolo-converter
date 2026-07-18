from __future__ import annotations

import socket
import subprocess
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class NetronLaunchPlan:
    command: list[str]
    url: str
    mode: str


def is_port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex((host, port)) != 0


def find_free_port(start: int = 8080, end: int = 8090) -> int:
    for port in range(start, end + 1):
        if is_port_free(port):
            return port
    raise RuntimeError(f"Netron 端口 {start}-{end} 都被占用")


def python_has_module(python_executable: str, module: str) -> bool:
    py = Path(python_executable)
    if not py.exists():
        return False
    code = f"import importlib.util, sys; sys.exit(0 if importlib.util.find_spec({module!r}) else 1)"
    try:
        proc = subprocess.run([str(py), "-c", code], capture_output=True, timeout=8)
        return proc.returncode == 0
    except Exception:
        return False


def build_netron_launch_plan(model_path: str | Path, python_executable: str, netron_cli: str | None = None, port: int | None = None) -> NetronLaunchPlan:
    model = Path(model_path)
    if not model.exists():
        raise FileNotFoundError(f"模型文件不存在：{model}")
    port = port or find_free_port()
    url = f"http://localhost:{port}"
    if python_has_module(python_executable, "netron"):
        # Netron 9.x does not provide netron.__main__, so ``python -m netron`` fails.
        return NetronLaunchPlan(
            [python_executable, "-c", "import netron; netron.main()", str(model), "--host", "localhost", "--port", str(port)],
            url,
            "python",
        )
    if netron_cli:
        return NetronLaunchPlan([netron_cli, str(model), "--host", "localhost", "--port", str(port)], url, "cli")
    raise RuntimeError(
        f"当前 Python 未安装 netron：{python_executable}。可执行：{python_executable} -m pip install --only-binary=:all: --prefer-binary netron"
    )
    raise RuntimeError(f"当前 Python 未安装 netron：{python_executable}。可执行：{python_executable} -m pip install netron")


def launch_netron(
    plan: NetronLaunchPlan,
    cwd: str | Path | None = None,
    open_browser: bool = True,
    startup_timeout: float = 8.0,
    poll_interval: float = 0.1,
) -> subprocess.Popen[str]:
    proc = subprocess.Popen(
        plan.command,
        cwd=str(cwd or Path.cwd()),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    host, port_text = plan.url.removeprefix("http://").rsplit(":", 1)
    port = int(port_text)
    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        return_code = proc.poll()
        if return_code is not None:
            output = proc.stdout.read().strip() if proc.stdout else ""
            detail = output or f"进程退出代码：{return_code}"
            raise RuntimeError(f"Netron 启动后立即退出：{detail}")
        if not is_port_free(port, host):
            break
        time.sleep(poll_interval)
    else:
        proc.terminate()
        try:
            output, _ = proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            output, _ = proc.communicate()
        detail = output.strip() if output else "未返回输出"
        raise RuntimeError(f"Netron 启动超时（{startup_timeout:g} 秒），地址未开始监听：{plan.url}\n{detail}")

    if open_browser:
        webbrowser.open(plan.url)
    return proc
