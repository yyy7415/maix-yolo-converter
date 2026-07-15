from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

from maix_yolo_converter.storage import ProjectStorageLayout, storage_usage_summary
from maix_yolo_converter.storage_cleanup import CleanupItem, CleanupToken, StorageCleanupService


def _cleanup_fixture(tmp_path: Path):
    project = tmp_path / "project"
    layout = ProjectStorageLayout.from_project(project, project / "maix_yolo_data").ensure()
    hub = layout.annotation_models / StorageCleanupService.GROUNDING_HUB_NAME
    snapshot = hub / "snapshots" / "revision"
    blob = hub / "blobs" / "weight-blob"
    snapshot.mkdir(parents=True)
    blob.parent.mkdir(parents=True)
    files = {
        "config.json": b"{}",
        "preprocessor_config.json": b"{}",
        "model.safetensors": b"grounding-weights",
        "tokenizer.json": b"{}",
    }
    for name, payload in files.items():
        (snapshot / name).write_bytes(payload)
    blob.write_bytes(files["model.safetensors"])
    (hub / "refs").mkdir(); (hub / "refs" / "main").write_text("revision", encoding="utf-8")

    (layout.cache / "python").mkdir(parents=True)
    (layout.cache / "python" / "cached.pyc").write_bytes(b"cache")
    (layout.temp / "task.tmp").write_bytes(b"temp")
    docker = project / "docker_workspace" / "tpu_mlir" / "maix_yolo_converter"
    docker.mkdir(parents=True)
    (docker / "calibration.jpg").write_bytes(b"calibration")
    obsolete = project / "outputs" / "datasets" / StorageCleanupService.OBSOLETE_DATASET_NAME
    obsolete.mkdir(parents=True)
    (obsolete / "old.jpg").write_bytes(b"old")

    keep = layout.yolo_models / "keep.pt"
    keep.parent.mkdir(parents=True, exist_ok=True)
    keep.write_bytes(b"keep")
    manifest = layout.migration / "migration_manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": 1,
        "final_files": [
            {"path": str(snapshot / name), "size": len(payload), "sha256": "unused"}
            for name, payload in files.items()
        ] + [{"path": str(keep), "size": 4, "sha256": "unused"}],
    }), encoding="utf-8")

    def validator(path: Path) -> None:
        assert (path / "config.json").is_file()
        assert (path / "preprocessor_config.json").is_file()
        assert (path / "model.safetensors").read_bytes() == b"grounding-weights"

    return layout, StorageCleanupService(layout, model_validator=validator), hub, obsolete, docker, keep


def test_cleanup_scan_and_execute_preserve_models_and_remove_safe_targets(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    layout, service, hub, obsolete, docker, keep = _cleanup_fixture(tmp_path)
    plan = service.scan(include_obsolete=True)
    ids = {item.item_id for item in plan.items}
    assert ids == {"general_cache", "docker_staging", "grounding_dedup", "obsolete_dataset"}

    result = service.execute(plan, ids)
    assert not result.failures
    assert set(result.completed_items) == ids
    assert Path(result.report_path).is_file()
    assert not hub.exists()
    safe = layout.annotation_models / "safe_snapshots" / "IDEA-Research--grounding-dino-tiny"
    assert (safe / "model.safetensors").read_bytes() == b"grounding-weights"
    assert not obsolete.exists()
    assert docker.is_dir() and not any(docker.iterdir())
    assert keep.read_bytes() == b"keep"
    assert not (layout.cache / "python" / "cached.pyc").exists()
    assert not (layout.temp / "task.tmp").exists()
    manifest = json.loads((layout.migration / "migration_manifest.json").read_text(encoding="utf-8"))
    assert manifest["cleanup_events"][-1]["action"] == "consolidate_grounding_safe_snapshot"
    assert any(Path(item["path"]).is_relative_to(safe) for item in manifest["final_files"])
    assert not any(Path(item["path"]).is_relative_to(hub) for item in manifest["final_files"])

    second = service.scan(include_obsolete=True)
    assert not {"grounding_dedup", "obsolete_dataset", "docker_staging"} & {item.item_id for item in second.items}


def test_obsolete_dataset_is_not_offered_when_training_references_it(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    layout, service, _hub, obsolete, _docker, _keep = _cleanup_fixture(tmp_path)
    params = layout.yolo_models / "training" / "001" / "training_params.json"
    params.parent.mkdir(parents=True)
    params.write_text(json.dumps({"request": {"data_yaml": str(obsolete / "data.yaml")}}), encoding="utf-8")
    plan = service.scan(include_obsolete=True)
    assert "obsolete_dataset" not in {item.item_id for item in plan.items}
    assert obsolete.is_dir()


def test_obsolete_dataset_is_protected_when_incremental_manifest_references_it(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    layout, service, _hub, obsolete, _docker, _keep = _cleanup_fixture(tmp_path)
    combined = layout.outputs / "datasets" / "dataset_increment_001"
    combined.mkdir(parents=True)
    (combined / "dataset_manifest.json").write_text(json.dumps({
        "base_data_yaml": str(obsolete / "data.yaml"),
        "addition_data_yaml": str(tmp_path / "addition" / "data.yaml"),
    }), encoding="utf-8")
    plan = service.scan(include_obsolete=True)
    assert "obsolete_dataset" not in {item.item_id for item in plan.items}
    assert obsolete.is_dir()


def test_cleanup_rejects_tampered_path_and_keeps_outside_file(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    _layout, service, _hub, _obsolete, _docker, _keep = _cleanup_fixture(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir(); (outside / "keep.txt").write_text("keep", encoding="utf-8")
    plan = service.scan()
    docker_item = next(item for item in plan.items if item.item_id == "docker_staging")
    tampered = replace(docker_item, paths=(str(outside),))
    tampered_plan = replace(plan, items=(tampered,))
    result = service.execute(tampered_plan, [tampered.item_id])
    assert result.failures and "白名单" in result.failures[0].message
    assert (outside / "keep.txt").is_file()


def test_cancelled_cleanup_writes_report_without_deleting(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    _layout, service, hub, _obsolete, docker, _keep = _cleanup_fixture(tmp_path)
    plan = service.scan()
    token = CleanupToken(); token.cancel()
    result = service.execute(plan, [item.item_id for item in plan.items], token=token)
    assert result.cancelled
    assert hub.is_dir()
    assert (docker / "calibration.jpg").is_file()
    assert Path(result.report_path).is_file()


def test_storage_usage_summary_counts_hard_links_once(tmp_path: Path):
    first = tmp_path / "first.bin"
    second = tmp_path / "second.bin"
    first.write_bytes(b"123456")
    try:
        os.link(first, second)
    except OSError:
        return
    summary = storage_usage_summary(tmp_path)
    assert summary.file_count == 2
    assert summary.logical_bytes == 12
    assert summary.unique_bytes == 6
