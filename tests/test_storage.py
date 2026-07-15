from __future__ import annotations

import json
from pathlib import Path

import pytest

from maix_yolo_converter.storage import (
    MIGRATION_MARKER,
    ProjectStorageLayout,
    StorageMigrationService,
    StoragePolicy,
    StoragePolicyError,
    configure_runtime_environment,
    storage_usage,
)


def test_project_storage_layout_and_runtime_environment(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    layout = configure_runtime_environment(ProjectStorageLayout.from_project(tmp_path))
    assert layout.root == tmp_path / "maix_yolo_data"
    assert layout.annotation_models == layout.root / "models" / "annotation"
    assert layout.yolo_models == layout.root / "models" / "yolo"
    assert layout.history_index == layout.root / "history" / "history_index.json"
    assert Path(__import__("os").environ["TEMP"]) == layout.temp
    assert Path(__import__("os").environ["YOLO_CONFIG_DIR"]) == layout.cache
    ultra = json.loads((layout.cache / "ultralytics" / "settings.json").read_text(encoding="utf-8"))
    assert Path(ultra["datasets_dir"]) == layout.outputs / "datasets"
    assert Path(ultra["weights_dir"]) == layout.yolo_models
    assert Path(ultra["runs_dir"]) == layout.workspaces


def test_storage_policy_rejects_writes_outside_project(tmp_path: Path):
    policy = StoragePolicy(tmp_path)
    assert policy.assert_write_path(tmp_path / "maix_yolo_data" / "outputs") == tmp_path / "maix_yolo_data" / "outputs"
    with pytest.raises(StoragePolicyError, match="必须位于项目目录内"):
        policy.assert_write_path(tmp_path.parent / "outside", "测试输出")


def test_storage_usage_skips_links_and_counts_regular_files(tmp_path: Path):
    (tmp_path / "nested").mkdir()
    (tmp_path / "one.bin").write_bytes(b"123")
    (tmp_path / "nested" / "two.bin").write_bytes(b"4567")
    try:
        (tmp_path / "loop").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pass
    assert storage_usage(tmp_path) == (2, 7)


def _migration_source(root: Path) -> tuple[Path, Path]:
    source = root / "MaixYoloConverter"
    models = source / "models"
    files = {
        models / "safe_snapshots" / "laion" / "model.safetensors": b"safe-clip",
        models / "models--IDEA-Research--grounding-dino-tiny" / "blobs" / "weights": b"grounding",
        models / "translation" / "zh_en_1_9" / "model" / "model.bin": b"translation",
        models / "yolo" / "yolo11" / "yolo11n.pt": b"yolo",
        models / "models--openai--clip-vit-base-patch32" / "blobs" / "old": b"obsolete",
        models / "translation" / "packages" / "translate.argosmodel": b"package",
    }
    for path, payload in files.items():
        path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(payload)
    run = models / "yolo" / "yolo11" / "maix_yolo_workspace" / "yolo11n" / "training" / "yolo11" / "003"
    run.mkdir(parents=True)
    (run / "training_params.json").write_text(json.dumps({"best_pt": str(run / "weights" / "best.pt")}), encoding="utf-8")
    ultra = root / "Ultralytics"; ultra.mkdir()
    (ultra / "settings.json").write_text(json.dumps({"datasets_dir": "C:\\legacy"}), encoding="utf-8")
    (ultra / "settings.yaml").write_text("datasets_dir: C:\\legacy\nweights_dir: weights\nruns_dir: runs\n", encoding="utf-8")
    return source, ultra


def test_clean_migration_copies_selected_data_rewrites_paths_and_is_resumable(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    source, ultra = _migration_source(tmp_path / "source")
    layout = ProjectStorageLayout.from_project(tmp_path / "project").ensure()
    service = StorageMigrationService(layout, source, ultra)
    plan = service.build_plan()
    result = service.execute(plan)

    assert (layout.annotation_models / "safe_snapshots" / "laion" / "model.safetensors").read_bytes() == b"safe-clip"
    assert (layout.yolo_models / "yolo11" / "yolo11n.pt").read_bytes() == b"yolo"
    assert not (layout.annotation_models / "models--openai--clip-vit-base-patch32").exists()
    assert not (layout.annotation_models / "translation" / "packages").exists()
    params = json.loads(next(layout.yolo_models.rglob("training_params.json")).read_text(encoding="utf-8"))
    assert Path(params["best_pt"]).is_relative_to(layout.yolo_models)
    assert str(source) not in params["best_pt"]
    assert result.skipped_bytes >= len(b"obsolete") + len(b"package")
    assert not (layout.migration / MIGRATION_MARKER).exists()
    assert json.loads(result.manifest_path.read_text(encoding="utf-8"))["final_files"]
    ultra_settings = json.loads((layout.cache / "ultralytics" / "settings.json").read_text(encoding="utf-8"))
    assert Path(ultra_settings["datasets_dir"]).is_relative_to(layout.root)
    assert str(layout.workspaces) in (layout.cache / "ultralytics" / "settings.yaml").read_text(encoding="utf-8")

    second = service.execute(service.build_plan())
    assert second.copied_files == result.copied_files


def test_cancelled_migration_keeps_source_and_marker(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    source, ultra = _migration_source(tmp_path / "source")
    layout = ProjectStorageLayout.from_project(tmp_path / "project").ensure()
    service = StorageMigrationService(layout, source, ultra)
    with pytest.raises(RuntimeError, match="已取消"):
        service.execute(service.build_plan(), cancelled=lambda: True)
    assert source.is_dir()
    assert (layout.migration / MIGRATION_MARKER).is_file()


def test_source_deletion_refuses_unexpected_directory(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    source, ultra = _migration_source(tmp_path / "source")
    layout = ProjectStorageLayout.from_project(tmp_path / "project").ensure()
    service = StorageMigrationService(layout, source, ultra)
    plan = service.build_plan(); result = service.execute(plan)
    with pytest.raises(RuntimeError, match="拒绝删除"):
        service.delete_verified_sources(plan, result)
    assert source.is_dir()


def test_final_manifest_rejects_target_outside_data_root(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    source, ultra = _migration_source(tmp_path / "source")
    layout = ProjectStorageLayout.from_project(tmp_path / "project").ensure()
    service = StorageMigrationService(layout, source, ultra)
    result = service.execute(service.build_plan())
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    manifest["final_files"][0]["path"] = str(tmp_path / "outside.bin")
    result.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="项目外路径"):
        service.verify_final_manifest(result.manifest_path)
