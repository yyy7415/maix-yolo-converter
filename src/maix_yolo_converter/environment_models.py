from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import secrets
from pathlib import Path
from typing import Any, Literal


ENVIRONMENT_SNAPSHOT_SCHEMA = 1
DEEP_PROBE_PROTOCOL_VERSION = 1
DEEP_PROBE_MAX_AGE_SECONDS = 300


@dataclass(frozen=True)
class ProbePolicy:
    """Side-effect policy for a probe run.

    The only permitted automatic mutation is starting an already adopted
    container. Pulling images, installing packages, creating environments and
    creating containers always require an explicit setup action.
    """

    allow_start_adopted_container: bool = True
    allow_network: bool = False
    allow_install: bool = False
    allow_create: bool = False
    allow_pull: bool = False
    persist_snapshot: bool = True


@dataclass(frozen=True)
class DeepProbePolicy:
    """Policy for the optional privileged, read-only probe."""

    request_elevation: bool = True
    allow_network: bool = False
    allow_install: bool = False
    allow_container_mutation: bool = False
    allow_system_mutation: bool = False
    timeout_seconds: float = 60.0


@dataclass(frozen=True)
class DeepProbeRequest:
    request_id: str
    nonce: str
    project_root: str
    data_root: str
    output_path: str
    created_at: str
    protocol_version: int = DEEP_PROBE_PROTOCOL_VERSION

    @classmethod
    def create(cls, project_root: str | Path, data_root: str | Path, output_path: str | Path) -> "DeepProbeRequest":
        return cls(
            secrets.token_hex(16),
            secrets.token_urlsafe(32),
            str(Path(project_root).resolve()),
            str(Path(data_root).resolve()),
            str(Path(output_path).resolve()),
            datetime.now(timezone.utc).isoformat(),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CommandEvidence:
    command: str
    return_code: int
    duration_ms: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    error: str = ""


@dataclass(frozen=True)
class DeepProbeResult:
    request_id: str
    nonce: str
    protocol_version: int
    status: Literal["available", "denied", "failed"]
    started_at: str
    completed_at: str
    elevated: bool = False
    uac_result: str = ""
    helper_version: str = ""
    docker: dict[str, Any] = field(default_factory=dict)
    windows: dict[str, Any] = field(default_factory=dict)
    gpu: dict[str, Any] = field(default_factory=dict)
    permissions: dict[str, Any] = field(default_factory=dict)
    evidence: tuple[CommandEvidence, ...] = ()
    issues: tuple[dict[str, Any], ...] = ()
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeepProbeResult":
        evidence = tuple(CommandEvidence(**item) for item in data.get("evidence", ()) if isinstance(item, dict))
        return cls(
            str(data.get("request_id") or ""),
            str(data.get("nonce") or ""),
            int(data.get("protocol_version") or 0),
            str(data.get("status") or "failed"),
            str(data.get("started_at") or ""),
            str(data.get("completed_at") or ""),
            bool(data.get("elevated")),
            str(data.get("uac_result") or ""),
            str(data.get("helper_version") or ""),
            dict(data.get("docker") or {}), dict(data.get("windows") or {}),
            dict(data.get("gpu") or {}), dict(data.get("permissions") or {}),
            evidence,
            tuple(item for item in data.get("issues", ()) if isinstance(item, dict)),
            str(data.get("error") or ""),
        )


StageState = Literal[
    "available", "missing_dependency", "missing_toolchain", "compatible_pending",
    "optional_unprepared", "unselected", "probe_failed",
]


@dataclass(frozen=True)
class EnvironmentIssue:
    code: str
    message: str
    blocking: bool = False
    action_id: str = ""


@dataclass(frozen=True)
class EnvironmentAction:
    action_id: str
    label: str
    description: str
    destructive: bool = False


@dataclass(frozen=True)
class EnvironmentSnapshot:
    schema_version: int
    probe_id: str
    probed_at: str
    project_root: str
    data_root: str
    selected_python: str
    python_candidates: tuple[dict[str, Any], ...] = ()
    roles: dict[str, dict[str, Any]] = field(default_factory=dict)
    docker: dict[str, Any] = field(default_factory=dict)
    toolchains: dict[str, dict[str, Any]] = field(default_factory=dict)
    annotation_models: dict[str, dict[str, Any]] = field(default_factory=dict)
    stages: dict[str, StageState] = field(default_factory=dict)
    issues: tuple[EnvironmentIssue, ...] = ()
    actions: tuple[EnvironmentAction, ...] = ()
    input_fingerprint: str = ""
    stale: bool = False
    system: dict[str, Any] = field(default_factory=dict)
    probe_mode: Literal["quick", "deep"] = "quick"
    deep_probe: dict[str, Any] = field(default_factory=dict)
    deep_probe_status: Literal["not_requested", "running", "available", "denied", "failed", "stale"] = "not_requested"
    privilege: dict[str, Any] = field(default_factory=dict)
    docker_diagnostics: dict[str, Any] = field(default_factory=dict)
    windows_capabilities: dict[str, Any] = field(default_factory=dict)
    gpu_diagnostics: dict[str, Any] = field(default_factory=dict)
    # Runtime-only objects let the compatibility adapter avoid probing the
    # same interpreter/model paths a second time. They are never persisted.
    legacy_annotation: Any = field(default=None, repr=False, compare=False)
    legacy_conversion_modules: Any = field(default=None, repr=False, compare=False)
    legacy_training_modules: Any = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("legacy_annotation", None)
        data.pop("legacy_conversion_modules", None)
        data.pop("legacy_training_modules", None)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnvironmentSnapshot":
        issues = tuple(EnvironmentIssue(**item) for item in data.get("issues", ()) if isinstance(item, dict))
        actions = tuple(EnvironmentAction(**item) for item in data.get("actions", ()) if isinstance(item, dict))
        return cls(
            int(data.get("schema_version") or ENVIRONMENT_SNAPSHOT_SCHEMA),
            str(data.get("probe_id") or ""), str(data.get("probed_at") or ""),
            str(data.get("project_root") or ""), str(data.get("data_root") or ""),
            str(data.get("selected_python") or ""),
            tuple(item for item in data.get("python_candidates", ()) if isinstance(item, dict)),
            dict(data.get("roles") or {}), dict(data.get("docker") or {}),
            dict(data.get("toolchains") or {}), dict(data.get("annotation_models") or {}),
            {str(key): str(value) for key, value in dict(data.get("stages") or {}).items()},
            issues, actions, str(data.get("input_fingerprint") or ""), bool(data.get("stale")),
            dict(data.get("system") or {}),
            str(data.get("probe_mode") or "quick"),
            dict(data.get("deep_probe") or {}),
            str(data.get("deep_probe_status") or "not_requested"),
            dict(data.get("privilege") or {}),
            dict(data.get("docker_diagnostics") or {}),
            dict(data.get("windows_capabilities") or {}),
            dict(data.get("gpu_diagnostics") or {}),
        )

    @property
    def ready(self) -> bool:
        return not any(issue.blocking for issue in self.issues)

    def stage(self, name: str) -> StageState:
        return self.stages.get(name, "probe_failed")


def path_text(path: str | Path | None) -> str:
    return str(path) if path else ""
