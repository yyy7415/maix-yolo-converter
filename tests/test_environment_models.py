from __future__ import annotations

import pytest

from maix_yolo_converter.environment_models import (
    ENVIRONMENT_SNAPSHOT_SCHEMA,
    EnvironmentAction,
    EnvironmentIssue,
    EnvironmentSnapshot,
    ProbePolicy,
)
from maix_yolo_converter.environment_service import EnvironmentProbeService


@pytest.mark.parametrize(
    ("toolchain_state", "ready", "expected"),
    (
        ("verified", True, "available"),
        ("first_conversion", True, "compatible_pending"),
        ("compatible", False, "compatible_pending"),
        ("missing", False, "missing_toolchain"),
        ("unsupported", False, "missing_toolchain"),
        ("unselected", False, "unselected"),
        ("probe_failed", False, "probe_failed"),
    ),
)
def test_device_stage_mapping_is_shared(toolchain_state: str, ready: bool, expected: str):
    stages = EnvironmentProbeService._stages(
        None,
        None,
        {
            "MaixCAM": {"state": toolchain_state, "ready": ready},
            "MaixCAM2": {"state": "unselected", "ready": False},
        },
        {},
    )
    assert stages["MaixCAM 转换"] == expected


@pytest.mark.parametrize(
    "stage_state",
    (
        "available",
        "missing_dependency",
        "missing_toolchain",
        "compatible_pending",
        "optional_unprepared",
        "unselected",
        "probe_failed",
    ),
)
def test_snapshot_round_trip_preserves_stage_states(stage_state: str):
    snapshot = EnvironmentSnapshot(
        ENVIRONMENT_SNAPSHOT_SCHEMA,
        "probe",
        "2026-07-20T00:00:00Z",
        "R:/PortableProject",
        "R:/PortableProject/maix_yolo_data",
        "R:/Python/python.exe",
        stages={"sample": stage_state},
        system={"platform": "Windows"},
    )
    restored = EnvironmentSnapshot.from_dict(snapshot.to_dict())
    assert restored.stage("sample") == stage_state
    assert restored.system == {"platform": "Windows"}


@pytest.mark.parametrize(
    ("field", "expected"),
    (
        ("allow_start_adopted_container", True),
        ("allow_network", False),
        ("allow_install", False),
        ("allow_create", False),
        ("allow_pull", False),
        ("persist_snapshot", True),
    ),
)
def test_default_probe_policy_has_no_implicit_setup_actions(field: str, expected: bool):
    assert getattr(ProbePolicy(), field) is expected


@pytest.mark.parametrize(
    ("issues", "ready"),
    (
        ((), True),
        ((EnvironmentIssue("warning", "warning"),), True),
        ((EnvironmentIssue("block", "blocked", True),), False),
        ((EnvironmentIssue("warning", "warning"), EnvironmentIssue("block", "blocked", True)), False),
    ),
)
def test_snapshot_ready_uses_only_blocking_issues(issues, ready: bool):
    snapshot = EnvironmentSnapshot(1, "id", "now", "project", "data", "", issues=issues)
    assert snapshot.ready is ready


@pytest.mark.parametrize("destructive", (False, True, False))
def test_environment_action_round_trip(destructive: bool):
    snapshot = EnvironmentSnapshot(
        1,
        "id",
        "now",
        "project",
        "data",
        "",
        actions=(EnvironmentAction("recheck", "Recheck", "Probe again", destructive),),
    )
    restored = EnvironmentSnapshot.from_dict(snapshot.to_dict())
    assert restored.actions[0].destructive is destructive
