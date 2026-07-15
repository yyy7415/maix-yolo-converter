from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from .config import AppSettings, YoloType
from .storage import ProjectStorageLayout, StoragePolicy


@dataclass(frozen=True)
class PretrainedModelSpec:
    yolo_type: YoloType
    filename: str
    official_url: str
    minimum_bytes: int = 1_000_000
    sha256: str = ""


MODEL_CATALOG: dict[YoloType, PretrainedModelSpec] = {
    "yolov5": PretrainedModelSpec(
        "yolov5", "yolov5s.pt",
        "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt",
    ),
    "yolov8": PretrainedModelSpec(
        "yolov8", "yolov8n.pt",
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt",
        6_000_000, "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
    ),
    "yolo11": PretrainedModelSpec(
        "yolo11", "yolo11n.pt",
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt",
        5_000_000, "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    ),
    "yolo26": PretrainedModelSpec(
        "yolo26", "yolo26n.pt",
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt",
        5_000_000, "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
    ),
}


class ModelDownloadCancelled(RuntimeError):
    pass


DownloadProgress = Callable[[int, int, str], None]


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


class PretrainedModelManager:
    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.cache_dir = Path(settings.yolo_model_cache_dir)
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        self._cancelled.set()

    def spec(self, yolo_type: YoloType) -> PretrainedModelSpec:
        base = MODEL_CATALOG[yolo_type]
        filename = self.settings.default_yolo_models.get(yolo_type, base.filename)
        if filename == base.filename:
            return base
        return PretrainedModelSpec(yolo_type, filename, base.official_url.rsplit("/", 1)[0] + "/" + filename)

    def cached_path(self, yolo_type: YoloType) -> Path:
        spec = self.spec(yolo_type)
        return self.cache_dir / yolo_type / spec.filename

    def is_ready(self, yolo_type: YoloType) -> bool:
        path = self.cached_path(yolo_type)
        spec = self.spec(yolo_type)
        if not path.is_file() or path.stat().st_size < spec.minimum_bytes:
            return False
        digest = file_sha256(path)
        sidecar = path.with_suffix(path.suffix + ".sha256")
        trusted_digest = sidecar.read_text(encoding="ascii").strip().lower() if sidecar.is_file() else ""
        return bool((spec.sha256 and digest == spec.sha256.lower()) or (trusted_digest and digest == trusted_digest))

    def _urls(self, spec: PretrainedModelSpec) -> list[str]:
        urls = [spec.official_url]
        template = self.settings.yolo_download_mirror_template.strip()
        if template:
            if "{url}" in template or "{filename}" in template:
                urls.append(template.format(url=spec.official_url, filename=spec.filename))
            else:
                urls.append(template.rstrip("/") + "/" + spec.filename)
        return list(dict.fromkeys(urls))

    def prepare(self, yolo_type: YoloType, progress: DownloadProgress | None = None) -> Path:
        self._cancelled.clear()
        spec = self.spec(yolo_type)
        layout = ProjectStorageLayout.current()
        target = StoragePolicy((layout.root, layout.project_root)).assert_write_path(
            self.cached_path(yolo_type), "YOLO 模型缓存"
        )
        if self.is_ready(yolo_type):
            self.validate(target, yolo_type)
            return target
        errors: list[str] = []
        for url in self._urls(spec):
            try:
                self._download(url, target, progress)
                self._validate_file(target, spec)
                self.validate(target, yolo_type)
                (target.with_suffix(target.suffix + ".sha256")).write_text(file_sha256(target), encoding="ascii")
                return target
            except ModelDownloadCancelled:
                target.with_suffix(target.suffix + ".part").unlink(missing_ok=True)
                raise
            except Exception as exc:
                errors.append(f"{url}: {exc}")
                target.unlink(missing_ok=True)
        raise RuntimeError("官方模型下载失败。可配置国内镜像或选择本地 .pt。\n" + "\n".join(errors))

    def import_local(self, source: Path, yolo_type: YoloType) -> Path:
        if not source.is_file() or source.suffix.lower() != ".pt":
            raise ValueError("请选择可信的 YOLO .pt 权重文件")
        layout = ProjectStorageLayout.current()
        target = StoragePolicy((layout.root, layout.project_root)).assert_write_path(
            self.cached_path(yolo_type), "YOLO 模型缓存"
        )
        if source.resolve() == target.resolve():
            self._validate_file(target, replace(self.spec(yolo_type), sha256="")); self.validate(target, yolo_type)
            target.with_suffix(target.suffix + ".sha256").write_text(file_sha256(target), encoding="ascii")
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.stem + ".importing" + target.suffix)
        shutil.copy2(source, temporary)
        try:
            self._validate_file(temporary, replace(self.spec(yolo_type), sha256=""))
            self.validate(temporary, yolo_type)
            os.replace(temporary, target)
            target.with_suffix(target.suffix + ".sha256").write_text(file_sha256(target), encoding="ascii")
        finally:
            temporary.unlink(missing_ok=True)
        return target

    def _download(self, url: str, target: Path, progress: DownloadProgress | None) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".part")
        offset = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        try:
            response = urllib.request.urlopen(request, timeout=30)
        except urllib.error.HTTPError as exc:
            if offset and exc.code == 416:
                os.replace(partial, target)
                return
            raise
        with response:
            status = getattr(response, "status", response.getcode())
            if offset and status != 206:
                offset = 0
                partial.unlink(missing_ok=True)
            length = int(response.headers.get("Content-Length") or 0)
            total = offset + length if length else 0
            mode = "ab" if offset else "wb"
            with partial.open(mode) as stream:
                done = offset
                while True:
                    if self._cancelled.is_set():
                        raise ModelDownloadCancelled("模型下载已取消")
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    stream.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done, total, f"正在下载 {target.name}")
        os.replace(partial, target)

    @staticmethod
    def _validate_file(path: Path, spec: PretrainedModelSpec) -> None:
        if not path.is_file() or path.stat().st_size < spec.minimum_bytes:
            raise RuntimeError("模型文件不完整或大小异常")
        if spec.sha256 and file_sha256(path).lower() != spec.sha256.lower():
            raise RuntimeError("模型 SHA-256 校验失败")

    def validate(self, path: Path, yolo_type: YoloType) -> None:
        if yolo_type == "yolov5":
            if not Path(self.settings.yolov5_train_py).is_file():
                raise RuntimeError("YOLOv5 还需要配置官方仓库中的 train.py")
            return
        code = (
            "from ultralytics import YOLO; "
            f"m=YOLO({str(path)!r}); "
            "assert getattr(m, 'task', 'detect') == 'detect'"
        )
        result = subprocess.run(
            [self.settings.python_executable or sys.executable, "-c", code],
            capture_output=True, text=True, timeout=90,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip().splitlines()
            raise RuntimeError("模型无法由当前 Ultralytics 加载" + (f"：{detail[-1]}" if detail else ""))
