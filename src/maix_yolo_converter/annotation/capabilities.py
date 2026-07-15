from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal, Sequence

from ..storage import ProjectStorageLayout, runtime_environment
from .inference import DEFAULT_CLIP_MODEL, DEFAULT_GROUNDING_MODEL, _direct_safe_snapshot, _safe_snapshot_dir
from .sam2_backend import DEFAULT_SAM2_MODEL


CapabilityId = Literal["grounding_dino", "sam2", "clip", "translation", "vision_api"]
CapabilityState = Literal[
    "dependency_missing", "model_missing", "installed_unverified", "verified",
    "cuda_unavailable", "corrupt", "incompatible", "not_required", "not_configured",
]


CAPABILITY_LABELS: dict[CapabilityId, str] = {
    "grounding_dino": "Grounding DINO",
    "sam2": "SAM2",
    "clip": "CLIP",
    "translation": "本地中文翻译",
    "vision_api": "视觉 API",
}

CAPABILITY_ROLES: dict[CapabilityId, str] = {
    "grounding_dino": "根据英文文本提示检测候选目标框",
    "sam2": "根据人工种子框分割并传播轨迹，不负责独立找目标",
    "clip": "按示例图外观相似度筛选候选，不是目标检测器",
    "translation": "把中文描述转换为英文检测提示词，不处理图像",
    "vision_api": "可选云端风险复核；快速检测不会联网或上传图片",
}

STATE_LABELS: dict[CapabilityState, str] = {
    "dependency_missing": "依赖缺失",
    "model_missing": "模型未准备",
    "installed_unverified": "已安装，待验证",
    "verified": "已验证可用",
    "cuda_unavailable": "CUDA 不可用",
    "corrupt": "模型损坏",
    "incompatible": "版本不兼容",
    "not_required": "当前项目不需要",
    "not_configured": "未配置",
}

MODEL_DOWNLOAD_BYTES: dict[CapabilityId, int] = {
    "grounding_dino": 660 * 1024 * 1024,
    "sam2": 180 * 1024 * 1024,
    "clip": 585 * 1024 * 1024,
    "translation": 75 * 1024 * 1024,
    "vision_api": 0,
}


@dataclass(frozen=True)
class AnnotationCapabilityStatus:
    capability: CapabilityId
    state: CapabilityState
    role: str
    detail: str = ""
    model_path: str = ""
    missing_dependencies: tuple[str, ...] = ()
    fingerprint: str = ""
    verified_at: str = ""

    @property
    def label(self) -> str:
        return CAPABILITY_LABELS[self.capability]

    @property
    def state_label(self) -> str:
        return STATE_LABELS[self.state]

    @property
    def usable(self) -> bool:
        return self.state in {"installed_unverified", "verified", "not_required"}

    @property
    def needs_preparation(self) -> bool:
        return self.state in {"model_missing", "corrupt", "incompatible"}


@dataclass(frozen=True)
class AnnotationCapabilitySnapshot:
    python_executable: str
    python_version: str = ""
    torch_version: str = ""
    transformers_version: str = ""
    cuda_available: bool = False
    cuda_devices: tuple[str, ...] = ()
    capabilities: dict[CapabilityId, AnnotationCapabilityStatus] = field(default_factory=dict)
    checked_at: str = ""
    report_path: str = ""

    def get(self, capability: CapabilityId) -> AnnotationCapabilityStatus:
        return self.capabilities[capability]

    @property
    def local_models_ready(self) -> bool:
        required = ("grounding_dino", "sam2", "translation")
        return all(self.capabilities[item].usable for item in required)

    def summary(self) -> str:
        return "；".join(
            f"{status.label}：{status.state_label}"
            for status in self.capabilities.values()
        )


@dataclass(frozen=True)
class CapabilityVerificationResult:
    capability: CapabilityId
    success: bool
    fingerprint: str
    detail: str
    verified_at: str


@dataclass(frozen=True)
class AnnotationVerificationReport:
    python_executable: str
    started_at: str
    completed_at: str
    results: tuple[CapabilityVerificationResult, ...]
    cancelled: bool = False


class CapabilityVerificationCancelled(RuntimeError):
    pass


class CapabilityCancellationToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self.cancelled:
            raise CapabilityVerificationCancelled("自动标注模型验证已取消")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_read_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _model_path(model_id: str, cache_dir: Path) -> Path:
    direct = Path(model_id).expanduser()
    return direct if direct.exists() else _safe_snapshot_dir(model_id, cache_dir)


def _fingerprint(path: Path, python_data: dict[str, object]) -> str:
    digest = hashlib.sha256()
    for key in ("python_version", "torch_version", "transformers_version"):
        digest.update(f"{key}={python_data.get(key, '')}\n".encode())
    if path.exists():
        for item in sorted((p for p in path.rglob("*") if p.is_file()), key=lambda p: str(p).casefold()):
            try:
                stat = item.stat()
                digest.update(f"{item.relative_to(path)}:{stat.st_size}:{stat.st_mtime_ns}\n".encode("utf-8"))
            except OSError:
                digest.update(f"unreadable:{item}\n".encode("utf-8"))
    return digest.hexdigest()


def _inspect_python(python_executable: str) -> dict[str, object]:
    path = Path(python_executable)
    if not path.is_file():
        return {"error": "训练/SAM2 Python 路径不存在", "packages": {}}
    modules = ("torch", "transformers", "PIL", "safetensors", "ctranslate2", "sentencepiece")
    script = (
        "import importlib.util,importlib.metadata,json,platform;"
        f"mods={modules!r};"
        "found={m:bool(importlib.util.find_spec(m)) for m in mods};"
        "ver=lambda name:importlib.metadata.version(name) if importlib.util.find_spec(name.replace('-','_')) else '';"
        "data={'packages':found,'python_version':platform.python_version(),"
        "'torch_version':ver('torch'),'transformers_version':ver('transformers'),"
        "'cuda_available':False,'cuda_devices':[]};"
        "exec(\"import torch\\ndata['cuda_available']=bool(torch.cuda.is_available())\\n"
        "data['cuda_devices']=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]\" if found['torch'] else '');"
        "print(json.dumps(data,ensure_ascii=False))"
    )
    try:
        process = subprocess.run(
            [str(path), "-c", script], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=30,
            env=os.environ.copy(),
        )
        if process.returncode:
            return {"error": process.stderr.strip() or "Python 能力检测失败", "packages": {}}
        value = json.loads(process.stdout)
        return value if isinstance(value, dict) else {"packages": {}}
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        return {"error": str(exc), "packages": {}}


class AnnotationCapabilityProbe:
    """Read-only annotation capability probe. It never resolves remote model IDs."""

    MODEL_RULES: dict[CapabilityId, tuple[set[str], tuple[str, ...], tuple[str, ...]]] = {
        "grounding_dino": (
            {"grounding-dino"}, ("config.json", "preprocessor_config.json"),
            ("tokenizer.json", "vocab.txt", "vocab.json"),
        ),
        "sam2": (
            {"sam2_video"}, ("config.json", "preprocessor_config.json", "video_preprocessor_config.json"), (),
        ),
        "clip": (
            {"clip"}, ("config.json", "preprocessor_config.json"),
            ("tokenizer.json", "vocab.json"),
        ),
    }

    def __init__(
        self,
        layout: ProjectStorageLayout,
        python_executable: str,
        *,
        grounding_model: str = DEFAULT_GROUNDING_MODEL,
        sam2_model: str = DEFAULT_SAM2_MODEL,
        clip_model: str = DEFAULT_CLIP_MODEL,
        cache_dir: Path | None = None,
        clip_required: bool = True,
        vision_api_configured: bool = False,
        inspector: Callable[[str], dict[str, object]] = _inspect_python,
    ) -> None:
        self.layout = layout
        self.python_executable = python_executable
        self.cache_dir = cache_dir or layout.annotation_models
        self.models = {
            "grounding_dino": grounding_model,
            "sam2": sam2_model,
            "clip": clip_model,
        }
        self.clip_required = clip_required
        self.vision_api_configured = vision_api_configured
        self.inspector = inspector
        self.report_path = layout.history / "diagnostics" / "annotation_capabilities.json"

    def probe(self) -> AnnotationCapabilitySnapshot:
        python_data = self.inspector(self.python_executable)
        packages = python_data.get("packages") if isinstance(python_data.get("packages"), dict) else {}
        capabilities: dict[CapabilityId, AnnotationCapabilityStatus] = {}
        for capability in ("grounding_dino", "sam2", "clip"):
            path = _model_path(self.models[capability], self.cache_dir)
            required_packages = ("torch", "transformers", "PIL", "safetensors")
            missing = tuple(item for item in required_packages if not packages.get(item))
            capabilities[capability] = self._probe_model(capability, path, missing, python_data)
        translation_path = self.cache_dir / "translation" / "zh_en_1_9"
        translation_missing = tuple(item for item in ("ctranslate2", "sentencepiece") if not packages.get(item))
        capabilities["translation"] = self._probe_translation(translation_path, translation_missing, python_data)
        capabilities["vision_api"] = AnnotationCapabilityStatus(
            "vision_api", "installed_unverified" if self.vision_api_configured else "not_configured",
            CAPABILITY_ROLES["vision_api"],
            "已配置，连接与图片上传只在用户明确执行复核时发生" if self.vision_api_configured else "未启用，不影响本地自动标注",
        )
        return AnnotationCapabilitySnapshot(
            python_executable=self.python_executable,
            python_version=str(python_data.get("python_version") or ""),
            torch_version=str(python_data.get("torch_version") or ""),
            transformers_version=str(python_data.get("transformers_version") or ""),
            cuda_available=bool(python_data.get("cuda_available")),
            cuda_devices=tuple(str(item) for item in python_data.get("cuda_devices") or ()),
            capabilities=capabilities,
            checked_at=_utc_now(),
            report_path=str(self.report_path),
        )

    def _probe_model(
        self, capability: CapabilityId, path: Path, missing: tuple[str, ...], python_data: dict[str, object],
    ) -> AnnotationCapabilityStatus:
        role = CAPABILITY_ROLES[capability]
        if missing:
            return AnnotationCapabilityStatus(capability, "dependency_missing", role, "缺少 " + "、".join(missing), str(path), missing)
        if capability == "sam2" and not python_data.get("cuda_available"):
            return AnnotationCapabilityStatus(capability, "cuda_unavailable", role, "SAM2 必须使用 CUDA，不会回退到 CPU", str(path))
        if not path.is_dir():
            return AnnotationCapabilityStatus(capability, "model_missing", role, "未找到本地安全快照", str(path))
        model_types, required, alternatives = self.MODEL_RULES[capability]
        missing_files = [name for name in required if not (path / name).is_file() or (path / name).stat().st_size == 0]
        if not any(item.is_file() and item.stat().st_size > 0 for item in path.glob("*.safetensors")):
            missing_files.append("*.safetensors")
        if alternatives and not any((path / name).is_file() and (path / name).stat().st_size > 0 for name in alternatives):
            missing_files.append("分词器文件")
        if missing_files:
            return AnnotationCapabilityStatus(capability, "corrupt", role, "缺少或为空：" + "、".join(missing_files), str(path))
        config = _safe_read_json(path / "config.json")
        actual_type = str(config.get("model_type") or "")
        if actual_type not in model_types:
            return AnnotationCapabilityStatus(capability, "incompatible", role, f"模型类型 {actual_type or '未知'}，期望 {', '.join(sorted(model_types))}", str(path))
        fingerprint = _fingerprint(path, python_data)
        state, verified_at = self._verified_state(capability, fingerprint)
        if capability == "clip" and not self.clip_required and state != "verified":
            return AnnotationCapabilityStatus(capability, "not_required", role, "当前项目没有示例裁剪图", str(path), fingerprint=fingerprint)
        return AnnotationCapabilityStatus(capability, state, role, "本地文件完整；深度验证不会联网", str(path), fingerprint=fingerprint, verified_at=verified_at)

    def _probe_translation(
        self, path: Path, missing: tuple[str, ...], python_data: dict[str, object],
    ) -> AnnotationCapabilityStatus:
        role = CAPABILITY_ROLES["translation"]
        if missing:
            return AnnotationCapabilityStatus("translation", "dependency_missing", role, "缺少 " + "、".join(missing), str(path), missing)
        required = (path / "sentencepiece.model", path / "model" / "config.json", path / "model" / "model.bin")
        if not path.is_dir():
            return AnnotationCapabilityStatus("translation", "model_missing", role, "本地翻译组件未安装", str(path))
        bad = [item.name for item in required if not item.is_file() or item.stat().st_size == 0]
        if bad:
            return AnnotationCapabilityStatus("translation", "corrupt", role, "缺少或为空：" + "、".join(bad), str(path))
        fingerprint = _fingerprint(path, python_data)
        state, verified_at = self._verified_state("translation", fingerprint)
        return AnnotationCapabilityStatus("translation", state, role, "本地文件完整；仅在需要翻译时使用 CPU", str(path), fingerprint=fingerprint, verified_at=verified_at)

    def _verified_state(self, capability: CapabilityId, fingerprint: str) -> tuple[CapabilityState, str]:
        report = _safe_read_json(self.report_path)
        for item in report.get("results") or ():
            if isinstance(item, dict) and item.get("capability") == capability and item.get("success") is True and item.get("fingerprint") == fingerprint:
                return "verified", str(item.get("verified_at") or "")
        return "installed_unverified", ""


Runner = Callable[[Sequence[str], dict[str, str], CapabilityCancellationToken], tuple[int, str, str]]


def _run_process(command: Sequence[str], env: dict[str, str], token: CapabilityCancellationToken) -> tuple[int, str, str]:
    process = subprocess.Popen(
        list(command), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        encoding="utf-8", errors="replace", env=env,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    while True:
        if token.cancelled:
            process.terminate()
            try:
                process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill(); process.communicate()
            raise CapabilityVerificationCancelled("自动标注模型验证已取消")
        try:
            stdout, stderr = process.communicate(timeout=0.1)
            break
        except subprocess.TimeoutExpired:
            continue
    return process.returncode, stdout, stderr


class AnnotationCapabilityVerificationService:
    def __init__(self, layout: ProjectStorageLayout, runner: Runner = _run_process) -> None:
        self.layout = layout
        self.runner = runner
        self.report_path = layout.history / "diagnostics" / "annotation_capabilities.json"

    def verify(
        self,
        snapshot: AnnotationCapabilitySnapshot,
        capabilities: Sequence[CapabilityId] | None = None,
        token: CapabilityCancellationToken | None = None,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> AnnotationVerificationReport:
        token = token or CapabilityCancellationToken()
        progress = progress or (lambda _current, _total, _message: None)
        selected = tuple(capabilities or ("grounding_dino", "sam2", "clip", "translation"))
        selected = tuple(item for item in selected if snapshot.capabilities[item].state in {"installed_unverified", "verified", "not_required"})
        started = _utc_now()
        results: list[CapabilityVerificationResult] = []
        env = {**os.environ, **runtime_environment(self.layout), "TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "1"}
        source_root = self.layout.project_root / "src"
        if source_root.is_dir():
            env["PYTHONPATH"] = str(source_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        try:
            for index, capability in enumerate(selected):
                token.check()
                status = snapshot.capabilities[capability]
                progress(index, len(selected), f"正在离线验证 {status.label}...")
                command = [
                    snapshot.python_executable, "-m", "maix_yolo_converter.verify_annotation_capability",
                    "--component", capability, "--model-path", status.model_path,
                    "--temp-dir", str(self.layout.temp),
                ]
                try:
                    code, stdout, stderr = self.runner(command, env, token)
                    detail = self._detail(stdout, stderr)
                except CapabilityVerificationCancelled:
                    raise
                except Exception as exc:
                    code, detail = -1, str(exc)
                results.append(CapabilityVerificationResult(capability, code == 0, status.fingerprint, detail, _utc_now()))
                progress(index + 1, len(selected), f"{status.label}：{'验证通过' if code == 0 else '验证失败'}")
        except CapabilityVerificationCancelled:
            report = AnnotationVerificationReport(snapshot.python_executable, started, _utc_now(), tuple(results), True)
            self._write_report(report)
            raise
        report = AnnotationVerificationReport(snapshot.python_executable, started, _utc_now(), tuple(results), False)
        self._write_report(report)
        return report

    @staticmethod
    def _detail(stdout: str, stderr: str) -> str:
        try:
            value = json.loads(stdout.strip().splitlines()[-1])
            if isinstance(value, dict):
                return str(value.get("detail") or value.get("error") or "验证完成")
        except (IndexError, json.JSONDecodeError):
            pass
        return (stderr or stdout or "验证进程未返回详情").strip()[-2000:]

    def _write_report(self, report: AnnotationVerificationReport) -> None:
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        previous = _safe_read_json(self.report_path)
        merged: dict[str, dict[str, object]] = {}
        for item in previous.get("results") or ():
            if isinstance(item, dict) and isinstance(item.get("capability"), str):
                merged[str(item["capability"])] = item
        for item in report.results:
            merged[item.capability] = asdict(item)
        payload = asdict(report)
        payload["results"] = list(merged.values())
        temporary = self.report_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.report_path)


class AnnotationModelPreparationService:
    """Explicit download-only preparation. Model tensors are never loaded here."""

    def __init__(self, cache_dir: Path, endpoint: str) -> None:
        self.cache_dir = cache_dir
        self.endpoint = endpoint

    def prepare(
        self,
        models: dict[CapabilityId, str],
        token: CapabilityCancellationToken | None = None,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> dict[CapabilityId, str]:
        token = token or CapabilityCancellationToken()
        progress = progress or (lambda _current, _total, _message: None)
        prepared: dict[CapabilityId, str] = {}
        items = tuple((key, value) for key, value in models.items() if key in {"grounding_dino", "sam2", "clip"})
        for index, (capability, model_id) in enumerate(items):
            token.check()
            progress(index, len(items), f"正在准备 {CAPABILITY_LABELS[capability]} 安全快照...")
            direct = Path(model_id).expanduser()
            if direct.exists():
                snapshot = direct
            else:
                snapshot = _direct_safe_snapshot(model_id, self.cache_dir, self.endpoint)
            prepared[capability] = str(snapshot)
            progress(index + 1, len(items), f"{CAPABILITY_LABELS[capability]} 已下载；尚未加载或验证")
        return prepared


def require_capability(snapshot: AnnotationCapabilitySnapshot, capability: CapabilityId) -> None:
    status = snapshot.get(capability)
    if not status.usable:
        action = "请先准备模型" if status.needs_preparation else "请先修复训练/SAM2 Python 环境"
        raise RuntimeError(f"{status.label} 当前不可用：{status.state_label}。{status.detail}\n{action}。")
