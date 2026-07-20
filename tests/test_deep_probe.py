from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from maix_yolo_converter.config import AppSettings
from maix_yolo_converter.deep_probe import DeepEnvironmentProbeService
from maix_yolo_converter.environment_models import (
    DEEP_PROBE_PROTOCOL_VERSION,
    DeepProbePolicy,
    EnvironmentSnapshot,
)
from maix_yolo_converter.storage import ProjectStorageLayout


def _quick(layout: ProjectStorageLayout) -> EnvironmentSnapshot:
    return EnvironmentSnapshot(
        1, "quick-id", datetime.now(timezone.utc).isoformat(),
        str(layout.project_root), str(layout.root), "R:/Python/python.exe",
        input_fingerprint="quick-fingerprint",
    )


def _success_launcher(*, nonce_override: str = "", completed_at: str = ""):
    def launch(_exe: Path, request_path: Path, output_path: Path, _timeout: float):
        request = json.loads(request_path.read_text(encoding="utf-8"))
        payload = {
            "request_id": request["request_id"],
            "nonce": nonce_override or request["nonce"],
            "protocol_version": DEEP_PROBE_PROTOCOL_VERSION,
            "status": "available",
            "started_at": request["created_at"],
            "completed_at": completed_at or datetime.now(timezone.utc).isoformat(),
            "elevated": True,
            "uac_result": "accepted",
            "helper_version": "0.2.1",
            "permissions": {"data_root_exists": True},
            "evidence": [
                {"command": "docker_version", "return_code": 0, "duration_ms": 3, "stdout": "Docker 28.0"},
                {"command": "wsl_status", "return_code": 0, "duration_ms": 4, "stdout": "Default Version: 2"},
                {"command": "nvidia_smi", "return_code": 0, "duration_ms": 5, "stdout": "Example GPU, 600.0"},
            ],
            "issues": [],
        }
        output_path.write_text(json.dumps(payload), encoding="utf-8")
        return 0, ""
    return launch


def test_deep_probe_merges_read_only_result_and_persists(tmp_path: Path):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    settings = AppSettings(data_root=str(layout.root))
    service = DeepEnvironmentProbeService(layout, settings, launcher=_success_launcher())
    snapshot = service.probe(_quick(layout))
    assert snapshot.probe_mode == "deep"
    assert snapshot.deep_probe_status == "available"
    assert snapshot.privilege["elevated"] is True
    assert snapshot.docker_diagnostics["engine_available"] is True
    assert snapshot.windows_capabilities["wsl_status"] == "Default Version: 2"
    assert snapshot.gpu_diagnostics["driver_available"] is True
    assert Path(settings.deep_probe_report_path).is_relative_to(layout.root)


@pytest.mark.parametrize(("exit_code", "expected"), ((1223, "denied"), (5, "denied"), (1, "failed"), (-2, "failed")))
def test_uac_and_helper_failures_preserve_quick_snapshot(tmp_path: Path, exit_code: int, expected: str):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    service = DeepEnvironmentProbeService(
        layout, AppSettings(data_root=str(layout.root)),
        launcher=lambda *_args: (exit_code, "cancelled"),
    )
    snapshot = service.probe(_quick(layout))
    assert snapshot.probe_mode == "quick"
    assert snapshot.deep_probe_status == expected
    assert snapshot.selected_python == "R:/Python/python.exe"


def test_deep_probe_rejects_nonce_mismatch(tmp_path: Path):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    service = DeepEnvironmentProbeService(
        layout, AppSettings(data_root=str(layout.root)), launcher=_success_launcher(nonce_override="wrong"),
    )
    snapshot = service.probe(_quick(layout))
    assert snapshot.deep_probe_status == "failed"
    assert "nonce" in snapshot.deep_probe["error"]


def test_deep_probe_rejects_expired_result(tmp_path: Path):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    old = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    service = DeepEnvironmentProbeService(
        layout, AppSettings(data_root=str(layout.root)), launcher=_success_launcher(completed_at=old),
    )
    snapshot = service.probe(_quick(layout))
    assert snapshot.deep_probe_status == "failed"
    assert "过期" in snapshot.deep_probe["error"]


def test_policy_can_disable_elevation_without_launching_helper(tmp_path: Path):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    calls: list[str] = []
    service = DeepEnvironmentProbeService(
        layout, AppSettings(data_root=str(layout.root)),
        launcher=lambda *_args: calls.append("launch") or (0, ""),
    )
    snapshot = service.probe(_quick(layout), DeepProbePolicy(request_elevation=False))
    assert calls == []
    assert snapshot.deep_probe_status == "denied"


def test_launcher_deep_helper_contains_no_mutating_docker_commands():
    source = (Path(__file__).parents[1] / "launcher" / "MaixYoloConverterLauncher.cs").read_text(encoding="utf-8")
    helper = source.split("private static int RunDeepProbeHelper", 1)[1].split("private static ProbeEvidence RunProbe", 1)[0]
    for forbidden in ('"docker.exe", "pull', '"docker.exe", "run', '"docker.exe", "start', '"docker.exe", "rm', '"docker.exe", "create', '"docker.exe", "exec'):
        assert forbidden not in helper
