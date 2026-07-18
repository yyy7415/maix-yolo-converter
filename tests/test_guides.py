from __future__ import annotations

from pathlib import Path

from maix_yolo_converter.config import load_settings
from maix_yolo_converter.guides import GUIDE_CONTENT_VERSION, GuideProgress, GuideRegistry


def test_guide_registry_searches_tasks_and_error_symptoms():
    registry = GuideRegistry()
    assert registry.search("异常帧")[0].guide_id == "review_anomalies"
    assert registry.search("OOM")[0].guide_id in {"training", "troubleshooting"}
    assert registry.search("找不到 best.pt")[0].guide_id == "conversion"
    assert registry.search("incremental dataset")[0].guide_id == "dataset_export"
    assert registry.search("not-a-guide") == []


def test_guide_progress_round_trip_and_old_content_detection():
    progress = GuideProgress("training", 2, "in_progress", GUIDE_CONTENT_VERSION)
    restored = GuideProgress.from_dict("training", progress.to_dict())
    assert restored.step_index == 2 and restored.status == "in_progress"
    malformed = GuideProgress.from_dict("training", {"step_index": -4, "status": "bad", "extra": 1})
    assert malformed.step_index == 0 and malformed.status == "not_started"


def test_v15_settings_migrate_tutorial_state_to_v16(tmp_path: Path):
    path = tmp_path / "settings.yaml"
    path.write_text("settings_version: 15\ntheme_mode: day\n", encoding="utf-8")
    settings = load_settings(path)
    assert settings.settings_version == 18
    assert not settings.onboarding_completed
    assert settings.guide_progress == {}
    assert settings.guide_content_version == GUIDE_CONTENT_VERSION
