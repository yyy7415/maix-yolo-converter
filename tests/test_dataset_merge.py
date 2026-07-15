from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import yaml
import pytest
from PIL import Image

from maix_yolo_converter.dataset_merge import DatasetMergeService
from maix_yolo_converter.history import HistoryRegistry
from maix_yolo_converter.storage import ProjectStorageLayout


def _make_dataset(root: Path, names: list[str], samples: dict[str, list[tuple[str, tuple[int, ...], tuple[int, int, int]]]]) -> Path:
    for split, entries in samples.items():
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for filename, classes, color in entries:
            image = root / "images" / split / filename
            Image.new("RGB", (24, 16), color).save(image)
            lines = [f"{class_id} 0.500000 0.500000 0.250000 0.250000" for class_id in classes]
            (root / "labels" / split / f"{image.stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
    data = {"path": str(root), "train": "images/train", "val": "images/val", "nc": len(names), "names": names}
    path = root / "data.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _service(tmp_path: Path, monkeypatch, history: bool = False):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    project = tmp_path / "project"
    layout = ProjectStorageLayout.from_project(project, project / "maix_yolo_data").ensure()
    registry = HistoryRegistry(layout.history_index) if history else None
    return layout, DatasetMergeService(layout, registry)


def test_merge_same_classes_references_images_without_copying(tmp_path: Path, monkeypatch):
    layout, service = _service(tmp_path, monkeypatch, history=True)
    base = _make_dataset(tmp_path / "base", ["球"], {
        "train": [("base_train.jpg", (0,), (255, 0, 0))],
        "val": [("base_val.jpg", (0,), (0, 255, 0))],
    })
    addition = _make_dataset(tmp_path / "addition", ["球"], {
        "train": [("new_train.jpg", (0,), (0, 0, 255))],
        "val": [("new_val.jpg", (0,), (255, 255, 0))],
    })
    base_hashes = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (tmp_path / "base").rglob("*") if path.is_file()
    }
    plan = service.build_plan(base, addition)
    assert plan.exact_class_order
    assert plan.final_train_images == 2 and plan.final_val_images == 2
    assert plan.estimated_copy_bytes == 0
    result = service.execute(plan, parent_record_ids=("base-record",))
    assert result.data_yaml.is_file()
    assert not (result.output_dir / "sources").exists()
    assert len((result.output_dir / "train.txt").read_text(encoding="utf-8").splitlines()) == 2
    assert len((result.output_dir / "val.txt").read_text(encoding="utf-8").splitlines()) == 2
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in base_hashes.items())
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["base_data_yaml"] == str(base.resolve())
    records = HistoryRegistry(layout.history_index).scan()
    assert len(records) == 1 and records[0].dataset_mode == "incremental_reference"
    assert records[0].source_datasets == [str(base.resolve()), str(addition.resolve())]


def test_case_only_class_name_difference_keeps_zero_copy_and_records_both_parents(tmp_path: Path, monkeypatch):
    layout, service = _service(tmp_path, monkeypatch, history=True)
    base = _make_dataset(tmp_path / "base", ["Ball"], {
        "train": [("base_train.jpg", (0,), (1, 2, 3))],
        "val": [("base_val.jpg", (0,), (4, 5, 6))],
    })
    addition = _make_dataset(tmp_path / "addition", [" ball "], {
        "train": [("new_train.jpg", (0,), (7, 8, 9))],
        "val": [("new_val.jpg", (0,), (10, 11, 12))],
    })
    registry = service.history_registry
    base_record = registry.create_success("dataset", "base", base.parent, data_yaml=str(base))
    addition_record = registry.create_success("dataset", "addition", addition.parent, data_yaml=str(addition))

    plan = service.build_plan(base, addition)
    assert plan.exact_class_order and plan.estimated_copy_bytes == 0
    result = service.execute(plan, parent_record_ids=(base_record.record_id,))
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["parent_record_ids"] == [base_record.record_id, addition_record.record_id]
    assert not (result.output_dir / "sources").exists()


def test_merge_new_class_copies_only_addition_and_remaps_labels(tmp_path: Path, monkeypatch):
    _layout, service = _service(tmp_path, monkeypatch)
    base = _make_dataset(tmp_path / "base", ["ball"], {
        "train": [("base_train.jpg", (0,), (1, 2, 3))],
        "val": [("base_val.jpg", (0,), (4, 5, 6))],
    })
    addition = _make_dataset(tmp_path / "addition", ["basket", "BALL"], {
        "train": [("new_train.jpg", (0,), (7, 8, 9))],
        "val": [("new_val.jpg", (1,), (10, 11, 12))],
    })
    plan = service.build_plan(base, addition)
    assert plan.unified_names == ("ball", "basket")
    assert plan.addition_class_map == (1, 0)
    assert not plan.exact_class_order and plan.estimated_copy_bytes > 0
    result = service.execute(plan)
    copied_labels = sorted((result.output_dir / "sources" / "remapped_addition" / "labels").rglob("*.txt"))
    assert len(copied_labels) == 2
    assert copied_labels[0].read_text(encoding="utf-8").startswith(("0 ", "1 "))
    all_text = {path.parent.name: path.read_text(encoding="utf-8") for path in copied_labels}
    assert all_text["train"].startswith("1 ")
    assert all_text["val"].startswith("0 ")
    data = yaml.safe_load(result.data_yaml.read_text(encoding="utf-8"))
    assert data["names"] == ["ball", "basket"]


def test_duplicate_same_label_is_skipped_but_split_conflict_blocks(tmp_path: Path, monkeypatch):
    _layout, service = _service(tmp_path, monkeypatch)
    base = _make_dataset(tmp_path / "base", ["ball"], {
        "train": [("same.jpg", (0,), (20, 30, 40))],
        "val": [("base_val.jpg", (0,), (41, 42, 43))],
    })
    addition = _make_dataset(tmp_path / "addition", ["ball"], {
        "train": [("placeholder.jpg", (0,), (1, 1, 1))],
        "val": [("new_val.jpg", (0,), (2, 2, 2))],
    })
    source_image = tmp_path / "base" / "images" / "train" / "same.jpg"
    source_label = tmp_path / "base" / "labels" / "train" / "same.txt"
    target_image = tmp_path / "addition" / "images" / "train" / "placeholder.jpg"
    target_label = tmp_path / "addition" / "labels" / "train" / "placeholder.txt"
    shutil.copy2(source_image, target_image); shutil.copy2(source_label, target_label)
    plan = service.build_plan(base, addition)
    assert plan.duplicate_images == 1 and not plan.conflicts

    val_image = tmp_path / "addition" / "images" / "val" / "new_val.jpg"
    val_label = tmp_path / "addition" / "labels" / "val" / "new_val.txt"
    shutil.copy2(source_image, val_image); shutil.copy2(source_label, val_label)
    conflict = service.build_plan(base, addition)
    assert conflict.has_blockers and "数据泄漏" in conflict.conflicts[0].reason


def test_invalid_label_and_changed_source_are_rejected(tmp_path: Path, monkeypatch):
    _layout, service = _service(tmp_path, monkeypatch)
    base = _make_dataset(tmp_path / "base", ["ball"], {
        "train": [("base_train.jpg", (0,), (1, 2, 3))],
        "val": [("base_val.jpg", (0,), (4, 5, 6))],
    })
    addition = _make_dataset(tmp_path / "addition", ["ball"], {
        "train": [("new_train.jpg", (0,), (7, 8, 9))],
        "val": [("new_val.jpg", (0,), (10, 11, 12))],
    })
    bad = tmp_path / "addition" / "labels" / "train" / "new_train.txt"
    bad.write_text("0 1.5 0.5 0.2 0.2\n", encoding="utf-8")
    try:
        service.build_plan(base, addition)
        assert False, "invalid label must fail"
    except ValueError as exc:
        assert "未归一化" in str(exc)
    bad.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    plan = service.build_plan(base, addition)
    bad.write_text("0 0.4 0.4 0.2 0.2\n", encoding="utf-8")
    try:
        service.execute(plan)
        assert False, "changed label must fail"
    except RuntimeError as exc:
        assert "标签发生变化" in str(exc)
    assert not any((service.layout.outputs / "datasets").glob("dataset_increment_*"))


def test_merged_manifest_is_accepted_by_ultralytics_loader(tmp_path: Path, monkeypatch):
    pytest.importorskip("ultralytics")
    from ultralytics.data import utils as ultralytics_data_utils
    monkeypatch.setattr(ultralytics_data_utils, "check_font", lambda *_args, **_kwargs: None)
    check_det_dataset = ultralytics_data_utils.check_det_dataset

    _layout, service = _service(tmp_path, monkeypatch)
    base = _make_dataset(tmp_path / "base", ["ball"], {
        "train": [("base_train.jpg", (0,), (1, 2, 3))],
        "val": [("base_val.jpg", (0,), (4, 5, 6))],
    })
    addition = _make_dataset(tmp_path / "addition", ["ball"], {
        "train": [("new_train.jpg", (0,), (7, 8, 9))],
        "val": [("new_val.jpg", (0,), (10, 11, 12))],
    })
    result = service.execute(service.build_plan(base, addition))
    checked = check_det_dataset(str(result.data_yaml), autodownload=False)
    assert checked["nc"] == 1
    assert len(Path(checked["train"]).read_text(encoding="utf-8").splitlines()) == 2
    assert len(Path(checked["val"]).read_text(encoding="utf-8").splitlines()) == 2
