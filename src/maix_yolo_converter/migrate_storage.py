from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .config import load_settings
from .history import HistoryRegistry
from .storage import ProjectStorageLayout, StorageMigrationService, configure_runtime_environment


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="将 MaixYoloConverter 应用数据迁移到项目目录")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--source-ultralytics", type=Path)
    parser.add_argument("--delete-source", action="store_true")
    parser.add_argument("--cleanup-only", action="store_true", help="仅校验最终清单并删除已迁移源目录")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    project = args.project_root.resolve()
    layout = configure_runtime_environment(ProjectStorageLayout.from_project(project))
    source = args.source_root or Path(os.environ.get("LOCALAPPDATA", "")) / "MaixYoloConverter"
    ultralytics = args.source_ultralytics or Path(os.environ.get("APPDATA", "")) / "Ultralytics"
    service = StorageMigrationService(layout, source, ultralytics if ultralytics.is_dir() else None)

    if args.cleanup_only:
        manifest = layout.migration / "migration_manifest.json"
        deleted = service.cleanup_from_manifest(manifest)
        print(json.dumps({"manifest": str(manifest), "deleted_sources": deleted}, ensure_ascii=False, indent=2))
        return 0

    def report(value) -> None:
        print(
            f"[{value.processed_files}/{value.total_files}] "
            f"{value.processed_bytes}/{value.total_bytes} {value.current_file}",
            flush=True,
        )

    plan = service.build_plan(report)
    print(f"计划迁移 {len(plan.files)} 个文件，{plan.total_bytes:,} 字节；跳过 {plan.skipped_bytes:,} 字节", flush=True)
    result = service.execute(plan, report)
    settings = load_settings(project / "settings.yaml")
    registry = HistoryRegistry(
        layout.history_index,
        roots=[layout.yolo_models, Path(settings.output_dir), project / "outputs"],
    )
    records = registry.scan()
    if args.delete_source:
        service.delete_verified_sources(plan, result)
    print(json.dumps({
        "copied_files": result.copied_files,
        "copied_bytes": result.copied_bytes,
        "skipped_bytes": result.skipped_bytes,
        "rewritten_files": result.rewritten_files,
        "history_records": len(records),
        "manifest": str(result.manifest_path),
        "deleted_sources": result.deleted_sources,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
