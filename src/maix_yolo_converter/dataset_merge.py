from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import yaml

from .storage import ProjectStorageLayout, StoragePolicy


SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _class_key(name: str) -> str:
    return " ".join(name.strip().split()).casefold()


def _normalize_names(value: object) -> tuple[str, ...]:
    if isinstance(value, dict):
        try:
            value = [value[key] for key in sorted(value, key=lambda item: int(item))]
        except (TypeError, ValueError):
            raise ValueError("data.yaml 的 names 字典必须使用连续数字索引")
    if not isinstance(value, list) or not value:
        raise ValueError("data.yaml 缺少非空 names 类别表")
    names = tuple(str(item).strip() for item in value)
    if any(not name for name in names):
        raise ValueError("data.yaml 包含空类别名称")
    keys = [_class_key(name) for name in names]
    if len(keys) != len(set(keys)):
        raise ValueError("data.yaml 类别名称在忽略大小写和空格后不唯一")
    return names


def _label_path(image: Path) -> Path:
    parts = list(image.parts)
    positions = [index for index, value in enumerate(parts) if value.casefold() == "images"]
    if positions:
        parts[positions[-1]] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image.parent.parent / "labels" / image.parent.name / f"{image.stem}.txt"


def _resolve_split_entry(value: str, root: Path, yaml_dir: Path) -> list[Path]:
    path = Path(value)
    if not path.is_absolute():
        path = (root / path).resolve()
    if path.is_dir():
        return sorted(
            (item.resolve() for item in path.rglob("*") if item.is_file() and item.suffix.lower() in SUPPORTED_IMAGES),
            key=lambda item: str(item).casefold(),
        )
    if path.is_file() and path.suffix.lower() == ".txt":
        result: list[Path] = []
        for raw in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line:
                continue
            image = Path(line)
            if not image.is_absolute():
                image = (path.parent / image).resolve()
            result.append(image)
        return result
    if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGES:
        return [path.resolve()]
    alternate = (yaml_dir / value).resolve()
    if alternate != path and alternate.exists():
        return _resolve_split_entry(str(alternate), root, yaml_dir)
    raise FileNotFoundError(f"数据集 split 路径不存在：{path}")


def _parse_label(path: Path, class_count: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if not path.is_file():
        raise FileNotFoundError(f"图片缺少 YOLO 标签：{path}")
    output: list[str] = []
    canonical: list[str] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"非法 YOLO 标签 {path}:{line_number}，目标检测标签必须为 5 列")
        try:
            class_value = float(parts[0])
            class_index = int(class_value)
            values = tuple(float(item) for item in parts[1:])
        except ValueError as exc:
            raise ValueError(f"非法 YOLO 数值 {path}:{line_number}") from exc
        if class_value != class_index or not 0 <= class_index < class_count:
            raise ValueError(f"类别索引越界 {path}:{line_number}：{parts[0]}")
        cx, cy, width, height = values
        if not all(0.0 <= item <= 1.0 for item in values) or width <= 0.0 or height <= 0.0:
            raise ValueError(f"bbox 未归一化或尺寸无效 {path}:{line_number}")
        output.append(f"{class_index} {' '.join(parts[1:])}")
        canonical.append(f"{class_index} {cx:.8f} {cy:.8f} {width:.8f} {height:.8f}")
    return tuple(output), tuple(sorted(canonical))


@dataclass(frozen=True)
class YoloDatasetImage:
    image_path: Path
    label_path: Path
    split: str
    fingerprint: str
    label_lines: tuple[str, ...]
    canonical_labels: tuple[str, ...]
    size: int
    label_fingerprint: str


@dataclass(frozen=True)
class YoloDatasetSpec:
    data_yaml: Path
    root: Path
    names: tuple[str, ...]
    train: tuple[YoloDatasetImage, ...] = field(repr=False)
    val: tuple[YoloDatasetImage, ...] = field(repr=False)

    @property
    def images(self) -> tuple[YoloDatasetImage, ...]:
        return (*self.train, *self.val)


@dataclass(frozen=True)
class DatasetMergeProgress:
    stage: str
    processed: int
    total: int
    current_file: str = ""


@dataclass(frozen=True)
class DatasetMergeConflict:
    fingerprint: str
    base_image: str
    addition_image: str
    reason: str


@dataclass(frozen=True)
class DatasetMergePlan:
    base: YoloDatasetSpec = field(repr=False)
    addition: YoloDatasetSpec = field(repr=False)
    unified_names: tuple[str, ...]
    addition_class_map: tuple[int, ...]
    exact_class_order: bool
    base_train: tuple[YoloDatasetImage, ...] = field(repr=False)
    base_val: tuple[YoloDatasetImage, ...] = field(repr=False)
    addition_train: tuple[YoloDatasetImage, ...] = field(repr=False)
    addition_val: tuple[YoloDatasetImage, ...] = field(repr=False)
    duplicate_images: int = 0
    conflicts: tuple[DatasetMergeConflict, ...] = ()
    estimated_copy_bytes: int = 0

    @property
    def final_train_images(self) -> int:
        return len(self.base_train) + len(self.addition_train)

    @property
    def final_val_images(self) -> int:
        return len(self.base_val) + len(self.addition_val)

    @property
    def has_blockers(self) -> bool:
        return bool(self.conflicts)


@dataclass(frozen=True)
class DatasetMergeResult:
    output_dir: Path
    data_yaml: Path
    manifest_path: Path
    report_path: Path
    plan: DatasetMergePlan = field(repr=False)


class DatasetMergeCancelled(RuntimeError):
    pass


class DatasetMergeToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def checkpoint(self) -> None:
        if self._event.is_set():
            raise DatasetMergeCancelled("数据集合并已取消")


class DatasetMergeService:
    def __init__(self, layout: ProjectStorageLayout, history_registry=None) -> None:
        self.layout = layout
        self.history_registry = history_registry
        self.token = DatasetMergeToken()

    def cancel(self) -> None:
        self.token.cancel()

    def load_spec(
        self,
        data_yaml: Path,
        progress: Callable[[DatasetMergeProgress], None] | None = None,
    ) -> YoloDatasetSpec:
        progress = progress or (lambda _value: None)
        path = Path(data_yaml).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"data.yaml 不存在：{path}")
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
        names = _normalize_names(data.get("names"))
        root = Path(data.get("path") or path.parent)
        if not root.is_absolute():
            root = (path.parent / root).resolve()
        split_paths: dict[str, list[Path]] = {}
        for split in ("train", "val"):
            values = data.get(split)
            if not values:
                raise ValueError(f"data.yaml 缺少 {split} split")
            entries = values if isinstance(values, list) else [values]
            resolved: list[Path] = []
            for value in entries:
                resolved.extend(_resolve_split_entry(str(value), root, path.parent))
            split_paths[split] = resolved
        if not split_paths["train"] or not split_paths["val"]:
            raise ValueError("训练集和验证集都必须至少包含一张图片")
        all_paths = [*split_paths["train"], *split_paths["val"]]
        seen_paths: set[Path] = set()
        images: dict[str, list[YoloDatasetImage]] = {"train": [], "val": []}
        processed = 0
        for split in ("train", "val"):
            for image in split_paths[split]:
                self.token.checkpoint()
                if not image.is_file() or image.suffix.lower() not in SUPPORTED_IMAGES:
                    raise FileNotFoundError(f"数据集图片不存在或格式不支持：{image}")
                normalized = image.resolve()
                if normalized in seen_paths:
                    raise ValueError(f"同一 data.yaml 重复引用图片：{normalized}")
                seen_paths.add(normalized)
                label = _label_path(normalized)
                lines, canonical = _parse_label(label, len(names))
                fingerprint = _sha256(normalized)
                images[split].append(YoloDatasetImage(
                    normalized, label.resolve(), split, fingerprint, lines, canonical, normalized.stat().st_size,
                    _sha256(label),
                ))
                processed += 1
                progress(DatasetMergeProgress("扫描数据集", processed, len(all_paths), normalized.name))
        return YoloDatasetSpec(path, root.resolve(), names, tuple(images["train"]), tuple(images["val"]))

    @staticmethod
    def _remap_labels(image: YoloDatasetImage, class_map: tuple[int, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        lines: list[str] = []
        canonical: list[str] = []
        for line in image.label_lines:
            parts = line.split()
            mapped = class_map[int(parts[0])]
            values = tuple(float(item) for item in parts[1:])
            lines.append(f"{mapped} {' '.join(parts[1:])}")
            canonical.append(f"{mapped} {values[0]:.8f} {values[1]:.8f} {values[2]:.8f} {values[3]:.8f}")
        return tuple(lines), tuple(sorted(canonical))

    def build_plan(
        self,
        base_yaml: Path,
        addition_yaml: Path,
        progress: Callable[[DatasetMergeProgress], None] | None = None,
    ) -> DatasetMergePlan:
        self.token = DatasetMergeToken()
        progress = progress or (lambda _value: None)
        base = self.load_spec(base_yaml, progress)
        addition = self.load_spec(addition_yaml, progress)
        if base.data_yaml == addition.data_yaml:
            raise ValueError("基础数据集和新增数据集不能是同一个 data.yaml")
        unified = list(base.names)
        by_name = {_class_key(name): index for index, name in enumerate(unified)}
        class_map: list[int] = []
        for name in addition.names:
            key = _class_key(name)
            if key not in by_name:
                by_name[key] = len(unified)
                unified.append(name)
            class_map.append(by_name[key])
        mapping = tuple(class_map)
        # Display spelling may differ, but no label rewrite is needed when every
        # supplemental class already maps to the same numeric index.
        exact = len(base.names) == len(addition.names) and mapping == tuple(range(len(addition.names)))

        existing: dict[str, tuple[str, tuple[str, ...], YoloDatasetImage]] = {}
        for item in base.images:
            existing[item.fingerprint] = (item.split, item.canonical_labels, item)
        addition_kept: dict[str, list[YoloDatasetImage]] = {"train": [], "val": []}
        conflicts: list[DatasetMergeConflict] = []
        duplicates = 0
        for item in addition.images:
            self.token.checkpoint()
            remapped_lines, remapped_canonical = self._remap_labels(item, mapping)
            remapped = YoloDatasetImage(
                item.image_path, item.label_path, item.split, item.fingerprint,
                remapped_lines, remapped_canonical, item.size, item.label_fingerprint,
            )
            previous = existing.get(item.fingerprint)
            if previous is not None:
                previous_split, previous_labels, previous_image = previous
                if previous_split != item.split:
                    conflicts.append(DatasetMergeConflict(
                        item.fingerprint, str(previous_image.image_path), str(item.image_path),
                        f"重复图片分别属于 {previous_split} 和 {item.split}，可能造成数据泄漏",
                    ))
                elif previous_labels != remapped_canonical:
                    conflicts.append(DatasetMergeConflict(
                        item.fingerprint, str(previous_image.image_path), str(item.image_path), "重复图片的标签不一致",
                    ))
                else:
                    duplicates += 1
                continue
            existing[item.fingerprint] = (item.split, remapped_canonical, remapped)
            addition_kept[item.split].append(remapped)
        copy_bytes = 0 if exact else sum(item.size + item.label_path.stat().st_size for values in addition_kept.values() for item in values)
        return DatasetMergePlan(
            base, addition, tuple(unified), mapping, exact,
            base.train, base.val, tuple(addition_kept["train"]), tuple(addition_kept["val"]),
            duplicates, tuple(conflicts), copy_bytes,
        )

    @staticmethod
    def _versioned_output(root: Path) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = root / f"dataset_increment_{stamp}"
        index = 2
        while output.exists():
            output = root / f"dataset_increment_{stamp}_{index}"
            index += 1
        return output

    @staticmethod
    def _verify_unchanged(image: YoloDatasetImage) -> None:
        if not image.image_path.is_file() or _sha256(image.image_path) != image.fingerprint:
            raise RuntimeError(f"合并预检后图片发生变化：{image.image_path}")
        if not image.label_path.is_file() or _sha256(image.label_path) != image.label_fingerprint:
            raise RuntimeError(f"合并预检后标签发生变化：{image.label_path}")

    def execute(
        self,
        plan: DatasetMergePlan,
        progress: Callable[[DatasetMergeProgress], None] | None = None,
        parent_record_ids: Iterable[str] = (),
    ) -> DatasetMergeResult:
        if plan.has_blockers:
            raise ValueError(f"存在 {len(plan.conflicts)} 个重复图片冲突，请修正后重试")
        progress = progress or (lambda _value: None)
        resolved_parent_ids = list(dict.fromkeys(parent_record_ids))
        if self.history_registry is not None:
            source_yamls = {plan.base.data_yaml.resolve(), plan.addition.data_yaml.resolve()}
            for record in self.history_registry.scan():
                if record.task_type != "dataset" or not record.data_yaml:
                    continue
                try:
                    if Path(record.data_yaml).resolve() in source_yamls and record.record_id not in resolved_parent_ids:
                        resolved_parent_ids.append(record.record_id)
                except OSError:
                    continue
        output_root = StoragePolicy((self.layout.root, self.layout.project_root)).assert_write_path(
            self.layout.outputs / "datasets", "增量数据集输出目录"
        )
        output_root.mkdir(parents=True, exist_ok=True)
        output = self._versioned_output(output_root)
        output.mkdir()
        marker = output / ".incomplete"
        marker.write_text("incremental dataset merge in progress\n", encoding="utf-8")
        try:
            return self._write(plan, output, marker, progress, tuple(resolved_parent_ids))
        except BaseException:
            if marker.is_file() and output.parent == output_root:
                shutil.rmtree(output, ignore_errors=True)
            raise

    def _write(
        self, plan: DatasetMergePlan, output: Path, marker: Path,
        progress: Callable[[DatasetMergeProgress], None], parent_record_ids: tuple[str, ...],
    ) -> DatasetMergeResult:
        all_inputs = [*plan.base_train, *plan.base_val, *plan.addition_train, *plan.addition_val]
        for index, image in enumerate(all_inputs, start=1):
            self.token.checkpoint()
            self._verify_unchanged(image)
            progress(DatasetMergeProgress("校验来源未变化", index, len(all_inputs), image.image_path.name))

        written_additions: dict[str, list[Path]] = {"train": [], "val": []}
        if not plan.exact_class_order:
            total = len(plan.addition_train) + len(plan.addition_val)
            processed = 0
            for split, images in (("train", plan.addition_train), ("val", plan.addition_val)):
                image_dir = output / "sources" / "remapped_addition" / "images" / split
                label_dir = output / "sources" / "remapped_addition" / "labels" / split
                image_dir.mkdir(parents=True, exist_ok=True); label_dir.mkdir(parents=True, exist_ok=True)
                for image in images:
                    self.token.checkpoint()
                    name = f"{image.image_path.stem}_{image.fingerprint[:12]}{image.image_path.suffix.lower()}"
                    target = image_dir / name
                    shutil.copy2(image.image_path, target)
                    _atomic_text(label_dir / f"{target.stem}.txt", "\n".join(image.label_lines) + ("\n" if image.label_lines else ""))
                    written_additions[split].append(target.resolve())
                    processed += 1
                    progress(DatasetMergeProgress("复制并重映射新增标签", processed, total, image.image_path.name))
        else:
            written_additions["train"] = [item.image_path for item in plan.addition_train]
            written_additions["val"] = [item.image_path for item in plan.addition_val]

        train_paths = [item.image_path for item in plan.base_train] + written_additions["train"]
        val_paths = [item.image_path for item in plan.base_val] + written_additions["val"]
        _atomic_text(output / "train.txt", "\n".join(str(path.resolve()) for path in train_paths) + "\n")
        _atomic_text(output / "val.txt", "\n".join(str(path.resolve()) for path in val_paths) + "\n")
        data = {
            "path": str(output.resolve()), "train": "train.txt", "val": "val.txt",
            "nc": len(plan.unified_names), "names": list(plan.unified_names),
        }
        _atomic_text(output / "data.yaml", yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
        manifest = {
            "schema_version": 1, "created_at": _now(), "mode": "reference_base",
            "base_data_yaml": str(plan.base.data_yaml), "addition_data_yaml": str(plan.addition.data_yaml),
            "parent_record_ids": list(parent_record_ids), "names": list(plan.unified_names),
            "addition_class_map": list(plan.addition_class_map), "exact_class_order": plan.exact_class_order,
            "train_images": len(train_paths), "val_images": len(val_paths),
            "duplicate_images_skipped": plan.duplicate_images,
        }
        manifest_path = output / "dataset_manifest.json"
        _atomic_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
        reports = output / "reports"; reports.mkdir()
        report = {
            **manifest, "format_version": 1, "estimated_copy_bytes": plan.estimated_copy_bytes,
            "copied_addition_images": 0 if plan.exact_class_order else len(plan.addition_train) + len(plan.addition_val),
        }
        report_path = reports / "merge_summary.json"
        _atomic_text(report_path, json.dumps(report, ensure_ascii=False, indent=2))
        self.token.checkpoint()
        marker.unlink()
        result = DatasetMergeResult(output, output / "data.yaml", manifest_path, report_path, plan)
        if self.history_registry is not None:
            record = self.history_registry.create_success(
                "dataset", f"{output.name} · 增量数据集 · {datetime.now().strftime('%Y-%m-%d %H:%M')}", output,
                data_yaml=str(result.data_yaml), primary_artifact=str(result.data_yaml),
                parent_record_ids=list(parent_record_ids),
                source_datasets=[str(plan.base.data_yaml), str(plan.addition.data_yaml)],
                dataset_mode="incremental_reference",
                parameters={
                    "train_images": plan.final_train_images, "val_images": plan.final_val_images,
                    "duplicate_images": plan.duplicate_images, "class_count": len(plan.unified_names),
                },
            )
            record.save()
        progress(DatasetMergeProgress("合并完成", len(all_inputs), len(all_inputs), str(output)))
        return result
