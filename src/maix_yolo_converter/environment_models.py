from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


ENVIRONMENT_SNAPSHOT_SCHEMA = 1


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
        )

    @property
    def ready(self) -> bool:
        return not any(issue.blocking for issue in self.issues)

    def stage(self, name: str) -> StageState:
        return self.stages.get(name, "probe_failed")


def path_text(path: str | Path | None) -> str:
    return str(path) if path else ""
