from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import gc
from pathlib import Path

from .inference import ModelPreparationError, _configure_huggingface, _resolve_safe_snapshot
from .models import TrackFrame, TrackSeed
from .tracking import mask_to_bbox
from .sequences import frame_orientation


DEFAULT_SAM2_MODEL = "facebook/sam2.1-hiera-small"


@dataclass(frozen=True)
class FrameGeometryTransform:
    source_width: int
    source_height: int
    target_size: int
    scale: float
    pad_x: int
    pad_y: int
    resized_width: int
    resized_height: int

    @classmethod
    def create(cls, width: int, height: int, target_size: int) -> "FrameGeometryTransform":
        if width < 1 or height < 1 or target_size < 1:
            raise ValueError("图片尺寸和 SAM2 工作尺寸必须大于 0")
        scale = min(target_size / width, target_size / height)
        resized_width = max(1, min(target_size, round(width * scale)))
        resized_height = max(1, min(target_size, round(height * scale)))
        return cls(
            width, height, target_size, scale,
            (target_size - resized_width) // 2, (target_size - resized_height) // 2,
            resized_width, resized_height,
        )

    def to_working_box(self, box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = box
        return (
            x1 * self.scale + self.pad_x, y1 * self.scale + self.pad_y,
            x2 * self.scale + self.pad_x, y2 * self.scale + self.pad_y,
        )

    def from_working_box(self, box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = box
        values = (
            (x1 - self.pad_x) / self.scale, (y1 - self.pad_y) / self.scale,
            (x2 - self.pad_x) / self.scale, (y2 - self.pad_y) / self.scale,
        )
        return (
            max(0.0, min(float(self.source_width), values[0])),
            max(0.0, min(float(self.source_height), values[1])),
            max(0.0, min(float(self.source_width), values[2])),
            max(0.0, min(float(self.source_height), values[3])),
        )

    def prepare_image(self, image):
        from PIL import Image

        resized = image.convert("RGB").resize(
            (self.resized_width, self.resized_height), Image.Resampling.BILINEAR
        )
        canvas = Image.new("RGB", (self.target_size, self.target_size), (0, 0, 0))
        canvas.paste(resized, (self.pad_x, self.pad_y))
        return canvas


class Sam2VideoBackend:
    """GPU SAM2 propagation with frames and temporal state offloaded to system RAM."""

    def __init__(
        self,
        model_id: str = DEFAULT_SAM2_MODEL,
        cache_dir: Path | None = None,
        hf_endpoint: str = "",
        require_cuda: bool = True,
        require_safetensors: bool = True,
        window_size: int = 16,
    ) -> None:
        from .inference import default_model_cache

        if not require_safetensors:
            raise ValueError("SAM2 安全策略要求使用 safetensors，不能关闭")
        self.model_id = model_id
        self.cache_dir = cache_dir or default_model_cache()
        self.hf_endpoint = hf_endpoint
        self.require_cuda = require_cuda
        self.require_safetensors = True
        if window_size < 2:
            raise ValueError("SAM2 推理窗口至少需要 2 帧")
        self.window_size = window_size
        self._processor = None
        self._model = None
        self._torch = None
        self._device = "cuda"
        self.last_session_devices: dict[str, str] = {}

    def prepare(self) -> None:
        if self._model is not None:
            return
        _configure_huggingface(self.hf_endpoint)
        try:
            import torch
            from transformers import Sam2VideoModel, Sam2VideoProcessor
        except ImportError as exc:
            raise RuntimeError("SAM2 需要 torch、transformers、Pillow 和 safetensors") from exc
        if self.require_cuda and not torch.cuda.is_available():
            raise ModelPreparationError("未检测到可用 CUDA，SAM2 不会静默退回 CPU；请检查 NVIDIA 驱动和 CUDA Torch")
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        snapshot = _resolve_safe_snapshot(self.model_id, self.cache_dir, self.hf_endpoint)
        try:
            self._processor = Sam2VideoProcessor.from_pretrained(str(snapshot), local_files_only=True)
            self._model = Sam2VideoModel.from_pretrained(
                str(snapshot), local_files_only=True, use_safetensors=True
            ).to(self._device).eval()
        except Exception as exc:
            raise ModelPreparationError(f"SAM2 模型 {self.model_id} 加载失败：{exc}") from exc
        self._torch = torch

    @staticmethod
    def _score(value: object, torch: object) -> float:
        if value is None:
            return 0.0
        tensor = value.detach().float().cpu().reshape(-1)  # type: ignore[attr-defined]
        return float(torch.sigmoid(tensor[0]).item()) if tensor.numel() else 0.0  # type: ignore[attr-defined]

    def propagate(
        self,
        image_paths: Sequence[Path],
        seeds: Sequence[TrackSeed],
        progress: Callable[[int, int, str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> list[TrackFrame]:
        self.prepare()
        if not image_paths:
            return []
        if not seeds:
            raise ValueError("SAM2 传播至少需要一个种子框")
        from PIL import Image

        assert self._processor is not None and self._model is not None and self._torch is not None
        progress = progress or (lambda _current, _total, _message: None)
        cancelled = cancelled or (lambda: False)
        dtype = self._torch.bfloat16 if self._device == "cuda" and self._torch.cuda.is_bf16_supported() else self._torch.float32
        self._model.to(device=self._device, dtype=dtype)
        total = len(image_paths)
        progress(0, total, f"正在建立 SAM2 GPU 滑动窗口（{self.window_size} 帧/窗口）...")
        self.last_session_devices = {
            "inference": self._device,
            "processing": self._device,
            "video_storage": "cpu",
            "inference_state": "cpu",
        }
        for seed in seeds:
            if not 0 <= seed.frame_index < total:
                raise IndexError(f"种子帧 {seed.frame_index} 超出序列范围")
        source_sizes: list[tuple[int, int]] = []
        for path in image_paths:
            try:
                with Image.open(path) as image:
                    source_sizes.append(image.size)
            except Exception as exc:
                raise RuntimeError(f"无法读取 SAM2 序列图片 {path.name}：{exc}") from exc
        orientations = {frame_orientation(width, height) for width, height in source_sizes}
        if len(orientations) > 1:
            summary = "、".join(f"{width}×{height}" for width, height in sorted(set(source_sizes)))
            raise ValueError(f"当前序列混有横屏和竖屏图片（{summary}），请重新扫描以按画面方向自动分段")
        target_size = int(getattr(self._processor, "target_size", 1024) or 1024)
        transforms = [FrameGeometryTransform.create(width, height, target_size) for width, height in source_sizes]
        outputs: dict[int, TrackFrame] = {}

        def run_window(window_start: int, window_end: int, window_seeds: list[TrackSeed], reverse: bool) -> dict[int, TrackFrame]:
            direction = "反向" if reverse else "正向"
            window_frames = []
            for global_index, path in enumerate(image_paths[window_start:window_end + 1], start=window_start):
                with Image.open(path) as image:
                    window_frames.append(transforms[global_index].prepare_image(image))
            session = self._processor.init_video_session(
                video=window_frames,
                inference_device=self._device,
                processing_device=self._device,
                video_storage_device="cpu",
                inference_state_device="cpu",
                max_vision_features_cache_size=1,
                dtype=dtype,
            )
            for seed in window_seeds:
                local_index = seed.frame_index - window_start
                working_box = transforms[seed.frame_index].to_working_box(seed.box)
                self._processor.add_inputs_to_inference_session(
                    session, frame_idx=local_index, obj_ids=[1],
                    input_boxes=[[[float(value) for value in working_box]]], clear_old_inputs=True,
                )
            local_start = (max if reverse else min)(seed.frame_index for seed in window_seeds) - window_start
            collected: dict[int, TrackFrame] = {}
            try:
                iterator = self._model.propagate_in_video_iterator(
                    session, start_frame_idx=local_start, reverse=reverse, show_progress_bar=False
                )
                for output in iterator:
                    if cancelled(): raise RuntimeError("SAM2 轨迹传播已取消，现有项目状态已保存")
                    global_index = window_start + int(output.frame_idx)
                    mask = output.pred_masks[0, 0] if output.pred_masks is not None else None
                    working_box = mask_to_bbox(mask, target_size, target_size) if mask is not None else None
                    box = transforms[global_index].from_working_box(working_box) if working_box is not None else None
                    score = self._score(output.object_score_logits, self._torch)
                    collected[global_index] = TrackFrame(
                        frame_index=global_index,
                        image_fingerprint="",
                        box=box,
                        mask_score=score,
                    )
                    current = outputs.get(global_index)
                    if current is None or score >= current.mask_score: outputs[global_index] = collected[global_index]
                    progress(len(outputs), total, f"SAM2 {direction}传播：{len(outputs)}/{total}")
            finally:
                del session, window_frames
                gc.collect()
                if self._device == "cuda": self._torch.cuda.empty_cache()
            return collected

        original_seeds = sorted(seeds, key=lambda item: item.frame_index)

        # Forward windows overlap by one frame and use the previous prediction as the next prompt.
        current_index = original_seeds[0].frame_index
        carry: TrackSeed | None = None
        while current_index < total:
            window_end = min(total - 1, current_index + self.window_size - 1)
            window_seeds = [seed for seed in original_seeds if current_index <= seed.frame_index <= window_end]
            if carry is not None: window_seeds.append(carry)
            if not window_seeds:
                future = next((seed for seed in original_seeds if seed.frame_index > window_end), None)
                if future is None: break
                current_index = future.frame_index; continue
            result = run_window(current_index, window_end, window_seeds, False)
            if window_end == total - 1: break
            edge = result.get(window_end)
            carry = TrackSeed(window_end, "", edge.box, True) if edge and edge.box else None
            current_index = window_end

        # A separate reverse pass uses the same bounded-memory strategy.
        current_index = original_seeds[-1].frame_index
        carry = None
        while current_index > 0:
            window_start = max(0, current_index - self.window_size + 1)
            window_seeds = [seed for seed in original_seeds if window_start <= seed.frame_index <= current_index]
            if carry is not None: window_seeds.append(carry)
            if not window_seeds: break
            result = run_window(window_start, current_index, window_seeds, True)
            if window_start == 0: break
            edge = result.get(window_start)
            carry = TrackSeed(window_start, "", edge.box, True) if edge and edge.box else None
            if carry is None:
                earlier = [seed for seed in original_seeds if seed.frame_index < window_start]
                if not earlier: break
                current_index = earlier[-1].frame_index
            else:
                current_index = window_start

        # TrackService owns project fingerprints; use the seed/path mapping supplied by its caller later.
        return [outputs.get(index, TrackFrame(index, "", None, 0.0)) for index in range(total)]
