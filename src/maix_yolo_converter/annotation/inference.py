from __future__ import annotations

import os
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..storage import ProjectStorageLayout
from .geometry import clip_box, non_max_suppression
from .models import ClassSpec, Detection


DEFAULT_GROUNDING_MODEL = "IDEA-Research/grounding-dino-tiny"
DEFAULT_CLIP_MODEL = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"


class ModelPreparationError(RuntimeError):
    """A model could not be downloaded or initialized."""


class ModelCompatibilityError(ModelPreparationError):
    """A checkpoint violates the application's safe loading policy."""


def _safe_model_error(model_id: str, exc: Exception) -> ModelPreparationError:
    message = str(exc)
    lowered = message.casefold()
    unsafe_markers = (
        "no file named model.safetensors",
        "does not appear to have a file named model.safetensors",
        "serious vulnerability issue in `torch.load`",
        "cve-2025-32434",
    )
    if any(marker in lowered for marker in unsafe_markers):
        return ModelCompatibilityError(
            f"模型 {model_id} 没有可用的 safetensors 权重，或只提供 PyTorch BIN。"
            "为避免 torch.load 安全漏洞，应用不会加载该模型；请改用提供 model.safetensors 的兼容模型。"
        )
    return ModelPreparationError(f"模型 {model_id} 下载或加载失败：{message}")


def default_model_cache() -> Path:
    return ProjectStorageLayout.current().annotation_models


def _device(torch: Any) -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _clip_feature_tensor(model: Any, value: Any) -> Any:
    if hasattr(value, "norm"):
        return value
    pooled = getattr(value, "pooler_output", None)
    if pooled is None and isinstance(value, (tuple, list)) and value:
        pooled = value[1] if len(value) > 1 else value[0]
    if pooled is None:
        raise ModelPreparationError("当前 Transformers 返回了无法识别的 CLIP 图像特征格式")
    projection = getattr(model, "visual_projection", None)
    input_size = getattr(projection, "in_features", None)
    if callable(projection) and (input_size is None or pooled.shape[-1] == input_size):
        return projection(pooled)
    return pooled


def _configure_huggingface(endpoint: str) -> None:
    if os.name == "nt":
        try:
            import truststore
            truststore.inject_into_ssl()
        except ImportError:
            pass
    if not endpoint:
        return
    normalized = endpoint.rstrip("/")
    os.environ["HF_ENDPOINT"] = normalized
    if "huggingface.co" not in normalized.casefold():
        # Third-party mirrors generally do not implement the Xet transfer API.
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _resolve_safe_snapshot(model_id: str, cache_dir: Path, endpoint: str) -> Path:
    local = Path(model_id).expanduser()
    if local.exists():
        snapshot = local
    else:
        direct_cache = _safe_snapshot_dir(model_id, cache_dir)
        if (direct_cache / "config.json").exists() and any(direct_cache.glob("*.safetensors")):
            return direct_cache
        try:
            from huggingface_hub import snapshot_download
            snapshot = Path(snapshot_download(
                repo_id=model_id,
                cache_dir=str(cache_dir),
                endpoint=endpoint.rstrip("/") if endpoint else None,
                allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors", "merges.txt", "vocab.json"],
                ignore_patterns=["*.bin", "*.pt", "*.pth"],
            ))
        except Exception as hub_error:
            try:
                snapshot = _direct_safe_snapshot(model_id, cache_dir, endpoint)
            except Exception as direct_error:
                raise ModelPreparationError(
                    f"安全模型 {model_id} 下载失败。Hub SDK：{hub_error}；HTTP 断点下载：{direct_error}"
                ) from direct_error
    if not any(snapshot.glob("*.safetensors")):
        raise ModelCompatibilityError(
            f"模型 {model_id} 没有 safetensors 权重。应用不会下载或加载 PyTorch BIN；"
            "请更换提供 model.safetensors 的兼容模型。"
        )
    return snapshot


def _candidate_endpoints(configured: str) -> list[str]:
    endpoints = [configured, "https://huggingface.co", "https://hf-mirror.com"]
    result: list[str] = []
    for item in endpoints:
        normalized = item.strip().rstrip("/")
        if normalized and normalized not in result:
            result.append(normalized)
    return result


def _download_with_resume(url: str, target: Path, required: bool) -> bool:
    base_headers = {"User-Agent": "MaixYoloConverter/0.1 safe-model-downloader"}
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        base_headers["Authorization"] = f"Bearer {token}"
    probe_headers = dict(base_headers)
    probe_headers["Range"] = "bytes=0-0"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=probe_headers), timeout=30) as response:
            content_range = response.headers.get("Content-Range", "")
            total_text = content_range.rsplit("/", 1)[1] if "/" in content_range else response.headers.get("Content-Length", "")
            if not total_text.isdigit():
                raise ModelPreparationError(f"服务器未返回文件总长度：{url}")
            total = int(total_text)
    except urllib.error.HTTPError as exc:
        if exc.code == 404 and not required:
            return False
        raise
    if target.exists():
        if target.stat().st_size == total:
            return True
        target.unlink()
    partial = target.with_suffix(target.suffix + ".partial")
    if partial.exists() and partial.stat().st_size > total:
        partial.unlink()
    chunk_size = 8 * 1024 * 1024
    start = partial.stat().st_size if partial.exists() else 0
    while start < total:
        end = min(total - 1, start + chunk_size - 1)
        last_error: Exception | None = None
        for attempt in range(3):
            start = partial.stat().st_size if partial.exists() else 0
            end = min(total - 1, start + chunk_size - 1)
            headers = dict(base_headers)
            headers["Range"] = f"bytes={start}-{end}"
            request = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    status = getattr(response, "status", response.getcode())
                    content_range = response.headers.get("Content-Range", "")
                    if status != 206 or not content_range.startswith(f"bytes {start}-"):
                        raise ModelPreparationError(f"服务器返回了不匹配的分片：请求 {start}-{end}，响应 {content_range or status}")
                    response_total = content_range.rsplit("/", 1)[1] if "/" in content_range else ""
                    if response_total != str(total):
                        raise ModelPreparationError(f"远端文件长度发生变化：{total} -> {response_total}")
                    remaining = end - start + 1
                    written = 0
                    with partial.open("ab" if start else "wb") as output:
                        while written < remaining:
                            data = response.read(min(1024 * 1024, remaining - written))
                            if not data:
                                break
                            output.write(data)
                            written += len(data)
                    if written != remaining:
                        raise ModelPreparationError(f"下载分片不完整：期望 {remaining}，实际 {written}")
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                if attempt >= 2:
                    raise
        if last_error is not None:
            raise last_error
        start = partial.stat().st_size
    if partial.stat().st_size != total:
        raise ModelPreparationError(f"文件大小校验失败：期望 {total}，实际 {partial.stat().st_size}")
    if not partial.exists() or partial.stat().st_size <= 0:
        raise ModelPreparationError(f"下载结果为空：{url}")
    partial.replace(target)
    return True


def _direct_safe_snapshot(model_id: str, cache_dir: Path, endpoint: str) -> Path:
    snapshot = _safe_snapshot_dir(model_id, cache_dir)
    snapshot.mkdir(parents=True, exist_ok=True)
    required = ("config.json", "preprocessor_config.json", "model.safetensors")
    optional = (
        "processor_config.json", "video_preprocessor_config.json", "tokenizer_config.json", "tokenizer.json",
        "special_tokens_map.json", "vocab.json", "vocab.txt", "merges.txt",
        "sentencepiece.bpe.model", "spiece.model",
    )
    failures: list[str] = []
    for source in _candidate_endpoints(endpoint):
        _configure_huggingface(source)
        try:
            for filename in required:
                _download_with_resume(
                    f"{source}/{model_id}/resolve/main/{filename}", snapshot / filename, True
                )
            for filename in optional:
                _download_with_resume(
                    f"{source}/{model_id}/resolve/main/{filename}", snapshot / filename, False
                )
            return snapshot
        except Exception as exc:
            failures.append(f"{source}: {exc}")
    raise ModelPreparationError("；".join(failures))


def _safe_snapshot_dir(model_id: str, cache_dir: Path) -> Path:
    safe_name = "".join(char if char.isalnum() or char in "-_" else "--" for char in model_id)
    return cache_dir / "safe_snapshots" / safe_name


class GroundingDinoBackend:
    def __init__(
        self,
        model_id: str = DEFAULT_GROUNDING_MODEL,
        cache_dir: Path | None = None,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
        nms_iou: float = 0.5,
        hf_endpoint: str = "",
        require_safetensors: bool = True,
    ) -> None:
        self.model_id = model_id
        self.cache_dir = cache_dir or default_model_cache()
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.nms_iou = nms_iou
        self.hf_endpoint = hf_endpoint
        if not require_safetensors:
            raise ValueError("模型安全策略要求使用 safetensors，不能关闭")
        self.require_safetensors = True
        self._processor = None
        self._model = None
        self._torch = None
        self._device = "cpu"

    def prepare(self) -> None:
        if self._model is not None:
            return
        _configure_huggingface(self.hf_endpoint)
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("自动标注依赖未安装，请先安装 transformers、torch 和 Pillow") from exc
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        snapshot = _resolve_safe_snapshot(self.model_id, self.cache_dir, self.hf_endpoint)
        try:
            self._processor = AutoProcessor.from_pretrained(str(snapshot), local_files_only=True)
            self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
                str(snapshot), local_files_only=True, use_safetensors=True
            )
        except Exception as exc:
            raise _safe_model_error(self.model_id, exc) from exc
        self._device = _device(torch)
        self._model.to(self._device).eval()
        self._torch = torch

    def detect(self, image_path: Path, classes: Sequence[ClassSpec]) -> list[Detection]:
        self.prepare()
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        detections: list[Detection] = []
        assert self._processor is not None and self._model is not None and self._torch is not None
        for class_spec in classes:
            prompt = class_spec.text_prompt.strip().rstrip(".") + "."
            inputs = self._processor(images=image, text=prompt, return_tensors="pt")
            inputs = {key: value.to(self._device) if hasattr(value, "to") else value for key, value in inputs.items()}
            with self._torch.inference_mode():
                outputs = self._model(**inputs)
            kwargs = {
                "target_sizes": [(image.height, image.width)],
                "threshold": self.box_threshold,
                "text_threshold": self.text_threshold,
            }
            input_ids = inputs.get("input_ids")
            if input_ids is not None:
                kwargs["input_ids"] = input_ids
            result = self._processor.post_process_grounded_object_detection(outputs, **kwargs)[0]
            boxes = result.get("boxes", [])
            scores = result.get("scores", [])
            if hasattr(boxes, "detach"):
                boxes = boxes.detach().cpu().tolist()
            if hasattr(scores, "detach"):
                scores = scores.detach().cpu().tolist()
            for box, score in zip(boxes, scores):
                x1, y1, x2, y2 = clip_box(tuple(float(value) for value in box), image.width, image.height)
                if x2 > x1 and y2 > y1:
                    detections.append(Detection(class_spec.class_id, x1, y1, x2, y2, float(score)))
        return non_max_suppression(detections, self.nms_iou)


class ClipReferenceFilter:
    def __init__(
        self, model_id: str = DEFAULT_CLIP_MODEL, cache_dir: Path | None = None,
        hf_endpoint: str = "", require_safetensors: bool = True,
    ) -> None:
        self.model_id = model_id
        self.cache_dir = cache_dir or default_model_cache()
        self.hf_endpoint = hf_endpoint
        if not require_safetensors:
            raise ValueError("模型安全策略要求使用 safetensors，不能关闭")
        self.require_safetensors = True
        self._processor = None
        self._model = None
        self._torch = None
        self._device = "cpu"
        self._reference_cache: dict[tuple[str, tuple[str, ...]], Any] = {}

    def prepare(self) -> None:
        if self._model is not None:
            return
        _configure_huggingface(self.hf_endpoint)
        try:
            import torch
            from transformers import AutoProcessor, CLIPModel
        except ImportError as exc:
            raise RuntimeError("示例图筛选依赖未安装，请先安装 transformers、torch 和 Pillow") from exc
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        snapshot = _resolve_safe_snapshot(self.model_id, self.cache_dir, self.hf_endpoint)
        try:
            self._processor = AutoProcessor.from_pretrained(str(snapshot), local_files_only=True)
            self._model = CLIPModel.from_pretrained(
                str(snapshot), local_files_only=True, use_safetensors=True
            )
        except Exception as exc:
            raise _safe_model_error(self.model_id, exc) from exc
        self._device = _device(torch)
        self._model.to(self._device).eval()
        self._torch = torch

    def _embed(self, images: list[Any]):
        assert self._processor is not None and self._model is not None and self._torch is not None
        inputs = self._processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self._device)
        with self._torch.inference_mode():
            features = self._model.get_image_features(pixel_values=pixel_values)
            features = _clip_feature_tensor(self._model, features)
            return features / features.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    def _reference_embedding(self, class_spec: ClassSpec):
        from PIL import Image

        paths = tuple(str(Path(item).resolve()) for item in class_spec.reference_images if Path(item).exists())
        if not paths:
            return None
        key = (class_spec.class_id, paths)
        if key not in self._reference_cache:
            images = [Image.open(path).convert("RGB") for path in paths]
            embeddings = self._embed(images)
            mean = embeddings.mean(dim=0, keepdim=True)
            self._reference_cache[key] = mean / mean.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return self._reference_cache[key]

    def filter(
        self, image_path: Path, detections: Sequence[Detection], classes: Sequence[ClassSpec]
    ) -> list[Detection]:
        references = {item.class_id: item for item in classes if item.reference_images}
        if not references:
            return list(detections)
        self.prepare()
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        kept: list[Detection] = []
        for detection in detections:
            class_spec = references.get(detection.class_id)
            if class_spec is None:
                kept.append(detection)
                continue
            reference = self._reference_embedding(class_spec)
            if reference is None:
                kept.append(detection)
                continue
            crop = image.crop(tuple(int(value) for value in clip_box(detection.box, image.width, image.height)))
            similarity = float((self._embed([crop]) @ reference.T).item())
            detection.similarity = similarity
            if similarity >= class_spec.similarity_threshold:
                kept.append(detection)
        return kept

    def similarity(self, image_path: Path, box: tuple[float, float, float, float], class_spec: ClassSpec) -> float | None:
        """Compare a propagated track crop with the class seed/reference appearance."""
        if not class_spec.reference_images:
            return None
        self.prepare()
        reference = self._reference_embedding(class_spec)
        if reference is None:
            return None
        from PIL import Image

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            crop = image.crop(tuple(int(value) for value in clip_box(box, image.width, image.height)))
        return float((self._embed([crop]) @ reference.T).item())
