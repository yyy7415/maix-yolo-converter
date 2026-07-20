from __future__ import annotations

import json
import ntpath
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .runtime_modules import MODULE_GROUPS, probe_python_modules


@dataclass(frozen=True)
class CondaEnv:
    name: str
    path: str
    python: str
    active: bool = False


def conda_exe() -> str:
    return shutil.which("conda") or "conda"


def python_for_env(env_name: str, env_path: str) -> str:
    if len(env_path) >= 2 and env_path[1] == ":":
        return ntpath.join(env_path, "python.exe")
    return str(Path(env_path) / ("python.exe" if os.name == "nt" else "bin/python"))


def parse_conda_env_list(text: str) -> list[CondaEnv]:
    envs: list[CondaEnv] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) < 2:
            continue
        active = "*" in parts
        if active:
            parts = [p for p in parts if p != "*"]
        if len(parts) < 2:
            continue
        name = parts[0]
        path = parts[-1]
        if ":" not in path and not path.startswith("\\"):
            continue
        envs.append(CondaEnv(name=name, path=path, python=python_for_env(name, path), active=active))
    return envs


def list_conda_envs() -> list[CondaEnv]:
    try:
        proc = subprocess.run([conda_exe(), "env", "list"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15)
        if proc.returncode == 0:
            envs = parse_conda_env_list(proc.stdout)
            if envs:
                return envs
    except Exception:
        pass
    return []


def test_python_environment(python_executable: str) -> dict[str, object]:
    py = Path(python_executable)
    result: dict[str, object] = {"python": "OK" if py.exists() else "MISSING"}
    if not py.exists():
        return result
    snapshot = probe_python_modules(py, MODULE_GROUPS)
    result.update({
        "executable": snapshot.executable,
        "version": snapshot.version,
        "architecture_bits": snapshot.architecture_bits,
        "module_groups": {
            group: {
                item.requirement.import_name: (
                    f"OK {item.version}".strip() if item.available else "MISSING"
                )
                for item in items
            }
            for group, items in snapshot.groups.items()
        },
    })
    for items in snapshot.groups.values():
        for item in items:
            result.setdefault(item.requirement.import_name, "OK" if item.available else "MISSING")
    code = """
import json
out = {}
try:
    try:
        import torch
        out['torch_version'] = str(torch.__version__)
        out['cuda_build'] = str(torch.version.cuda or '')
        out['cuda_available'] = bool(torch.cuda.is_available())
        out['cuda_device_count'] = int(torch.cuda.device_count()) if out['cuda_available'] else 0
        out['cuda_devices'] = [torch.cuda.get_device_name(i) for i in range(out['cuda_device_count'])]
    except Exception as exc:
        out['torch_error'] = str(exc)
except Exception as exc:
    out['torch_error'] = str(exc)
print(json.dumps(out, ensure_ascii=False))
"""
    if result.get("torch") == "OK":
        try:
            proc = subprocess.run([str(py), "-c", code], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
            if proc.returncode == 0:
                result.update(json.loads(proc.stdout.strip()))
            else:
                result["torch_error"] = proc.stderr.strip() or proc.stdout.strip()
        except Exception as exc:
            result["torch_error"] = str(exc)
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        result["nvidia_driver"] = "OK" if driver.returncode == 0 else "MISSING"
        if driver.returncode == 0:
            result["nvidia_smi"] = [line.strip() for line in driver.stdout.splitlines() if line.strip()]
    except Exception:
        result["nvidia_driver"] = "MISSING"
    return result



@dataclass(frozen=True)
class DockerContainer:
    container_id: str
    name: str
    image: str
    status: str

    @property
    def running(self) -> bool:
        return self.status.lower().startswith("up")


def parse_docker_ps(text: str) -> list[DockerContainer]:
    containers: list[DockerContainer] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or "|" not in line:
            continue
        parts = line.split("|", 3)
        if len(parts) != 4:
            continue
        containers.append(DockerContainer(container_id=parts[0], name=parts[1], image=parts[2], status=parts[3]))
    return containers


def list_docker_containers() -> list[DockerContainer]:
    try:
        proc = subprocess.run(
            ["docker", "ps", "-a", "--format", "{{.ID}}|{{.Names}}|{{.Image}}|{{.Status}}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=12,
        )
        if proc.returncode == 0:
            return parse_docker_ps(proc.stdout)
    except Exception:
        pass
    return []


def list_docker_images() -> list[str]:
    try:
        proc = subprocess.run(
            ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=12,
        )
        if proc.returncode == 0:
            return [line.strip() for line in proc.stdout.splitlines() if line.strip() and not line.endswith(":<none>")]
    except Exception:
        pass
    return []


def create_app_container_from_image(
    name: str,
    image: str,
    source: str | Path,
    destination: str,
    timeout: float = 25.0,
) -> tuple[bool, str]:
    """Create and start one application-owned container from a local image.

    Existing containers are never replaced or removed. The caller must choose
    a deterministic application container name and a managed mount source.
    """
    if docker_container(name) is not None:
        return False, f"容器名已被占用：{name}"
    mount_source = Path(source).resolve()
    mount_source.mkdir(parents=True, exist_ok=True)
    command = [
        "docker", "create", "--name", name,
        "--mount", f"type=bind,source={mount_source},target={destination}",
        "--entrypoint", "sh", image, "-lc", "while :; do sleep 3600; done",
    ]
    try:
        created = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
        if created.returncode != 0:
            return False, (created.stderr or created.stdout or "docker create 失败").strip()
        started = subprocess.run(
            ["docker", "start", name], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
        if started.returncode != 0:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=timeout)
            return False, (started.stderr or started.stdout or "docker start 失败").strip()
        return True, f"已从本地镜像 {image} 创建并启动 {name}"
    except Exception as exc:
        return False, str(exc)


def docker_container_status(name: str, containers: list[DockerContainer] | None = None) -> str:
    containers = containers if containers is not None else list_docker_containers()
    for container in containers:
        if container.name == name:
            return "RUNNING" if container.running else container.status
    return "MISSING"


def docker_container(name: str, containers: list[DockerContainer] | None = None) -> DockerContainer | None:
    containers = containers if containers is not None else list_docker_containers()
    return next((container for container in containers if container.name == name), None)


def docker_bind_mounts(container: str) -> list[tuple[str, str]]:
    try:
        proc = subprocess.run(
            ["docker", "inspect", container, "--format", "{{json .Mounts}}"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=12,
        )
        if proc.returncode != 0:
            return []
        mounts = json.loads(proc.stdout.strip() or "[]")
        return [(str(item["Source"]), str(item["Destination"])) for item in mounts if item.get("Type") == "bind"]
    except Exception:
        return []


def start_docker_container(container: str, timeout: float = 20.0) -> tuple[bool, str]:
    current = docker_container(container)
    if current is None:
        return False, f"Docker 容器不存在：{container}"
    if current.running:
        return True, ""
    try:
        proc = subprocess.run(
            ["docker", "start", container], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
        if proc.returncode != 0:
            return False, (proc.stderr or proc.stdout or f"docker start 退出码 {proc.returncode}").strip()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            refreshed = docker_container(container)
            if refreshed and refreshed.running:
                return True, ""
            time.sleep(0.25)
        return False, f"Docker 容器启动超时：{container}"
    except Exception as exc:
        return False, str(exc)


def docker_exec_check(
    container: str,
    commands: list[str],
    shell: str = "bash",
    *,
    login: bool = True,
) -> dict[str, str]:
    joined = " && ".join(f"(which {cmd} || command -v {cmd} || find / -type f -name {cmd} 2>/dev/null | head -1)" for cmd in commands)
    shell_cmd = ["docker", "exec", container, shell, "-lc" if login else "-c", joined]
    try:
        proc = subprocess.run(shell_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15)
        if proc.returncode != 0 and shell == "bash":
            return docker_exec_check(container, commands, shell="sh", login=login)
        if proc.returncode != 0:
            msg = (proc.stderr or proc.stdout or "MISSING").strip()
            return {cmd: f"MISSING ({msg})" for cmd in commands}
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        result: dict[str, str] = {}
        for idx, cmd in enumerate(commands):
            result[cmd] = lines[idx] if idx < len(lines) else "OK"
        return result
    except Exception as exc:
        return {cmd: f"ERROR ({exc})" for cmd in commands}


def check_docker_toolchains(maixcam_container: str = "maix-yolo-maixcam-v3-2", maixcam2_container: str = "maix-yolo-maixcam2-v6-0") -> dict[str, str]:
    containers = list_docker_containers()
    result: dict[str, str] = {
        "docker": shutil.which("docker") or "MISSING",
        f"container:{maixcam_container}": docker_container_status(maixcam_container, containers),
        f"container:{maixcam2_container}": docker_container_status(maixcam2_container, containers),
    }
    if result[f"container:{maixcam_container}"] == "RUNNING":
        for cmd, status in docker_exec_check(maixcam_container, ["model_transform.py", "run_calibration.py", "model_deploy.py"]).items():
            result[f"{maixcam_container}:{cmd}"] = status
    if result[f"container:{maixcam2_container}"] == "RUNNING":
        for cmd, status in docker_exec_check(maixcam2_container, ["pulsar2"], login=False).items():
            result[f"{maixcam2_container}:{cmd}"] = status
    # Keep the legacy keys for diagnostics compatibility, but also expose all
    # running containers so callers can discover arbitrary user-chosen names.
    for container in containers:
        if not container.running or container.name in {maixcam_container, maixcam2_container}:
            continue
        for cmd, status in docker_exec_check(
            container.name, ["model_transform.py", "run_calibration.py", "model_deploy.py"],
        ).items():
            result[f"{container.name}:{cmd}"] = status
        for cmd, status in docker_exec_check(container.name, ["pulsar2"], login=False).items():
            result[f"{container.name}:{cmd}"] = status
    return result


def native_toolchain_available(device: str) -> bool:
    tools = check_toolchain_commands()
    if device == "MaixCAM2":
        return tools.get("pulsar2") != "MISSING"
    return all(tools.get(cmd) != "MISSING" for cmd in ["model_transform.py", "model_deploy.py", "run_calibration.py"])


def docker_toolchain_available(device: str, maixcam_container: str = "maix-yolo-maixcam-v3-2", maixcam2_container: str = "maix-yolo-maixcam2-v6-0") -> bool:
    checks = check_docker_toolchains(maixcam_container, maixcam2_container)
    if device == "MaixCAM2":
        value = checks.get(f"{maixcam2_container}:pulsar2", "")
        if value and not value.startswith(("MISSING", "ERROR")):
            return True
        containers = list_docker_containers()
        return any(
            container.running and (
                status := docker_exec_check(container.name, ["pulsar2"], login=False).get("pulsar2", "")
            ) and not status.startswith(("MISSING", "ERROR"))
            for container in containers
        )
    needed = [f"{maixcam_container}:model_transform.py", f"{maixcam_container}:run_calibration.py", f"{maixcam_container}:model_deploy.py"]
    if all(checks.get(key, "").startswith("/") or checks.get(key, "") == "OK" for key in needed):
        return True
    containers = list_docker_containers()
    for container in containers:
        if not container.running:
            continue
        statuses = docker_exec_check(container.name, ["model_transform.py", "run_calibration.py", "model_deploy.py"])
        if all(value.startswith("/") or value == "OK" for value in statuses.values()):
            return True
    return False


def choose_backend(preference: str, device: str, maixcam_container: str = "maix-yolo-maixcam-v3-2", maixcam2_container: str = "maix-yolo-maixcam2-v6-0") -> str:
    if preference in {"native", "docker"}:
        return preference
    if native_toolchain_available(device):
        return "native"
    if docker_toolchain_available(device, maixcam_container, maixcam2_container):
        return "docker"
    return "missing"

def check_toolchain_commands() -> dict[str, str]:
    return {cmd: (shutil.which(cmd) or "MISSING") for cmd in ["model_transform.py", "model_deploy.py", "run_calibration.py", "pulsar2"]}
