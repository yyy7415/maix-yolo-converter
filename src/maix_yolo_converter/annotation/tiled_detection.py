from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Sequence

from .geometry import non_max_suppression
from .interfaces import DetectionBackend
from .models import ClassSpec, Detection


def validate_english_prompts(classes: Sequence[ClassSpec]) -> None:
    invalid = [item.name for item in classes if not item.text_prompt.strip()]
    if invalid:
        names = "、".join(invalid)
        raise ValueError(f"以下类别尚未生成检测提示词：{names}；请返回类别步骤完成本地自动翻译")


class TiledDetectionBackend:
    """Whole-image plus SAHI-style tiled inference; results are seed candidates only."""

    def __init__(
        self,
        backend: DetectionBackend,
        tile_size: int = 1024,
        overlap_ratio: float = 0.25,
        nms_iou: float = 0.50,
        temp_dir: Path | None = None,
    ) -> None:
        if tile_size <= 0 or not 0 <= overlap_ratio < 1:
            raise ValueError("切片尺寸必须大于 0，重叠率必须在 [0, 1) 内")
        self.backend = backend
        self.model_id = str(getattr(backend, "model_id", ""))
        self.tile_size = tile_size
        self.overlap_ratio = overlap_ratio
        self.nms_iou = nms_iou
        self.temp_dir = Path(temp_dir) if temp_dir else None

    def prepare(self) -> None:
        prepare = getattr(self.backend, "prepare", None)
        if callable(prepare):
            prepare()

    @staticmethod
    def _starts(length: int, tile_size: int, step: int) -> list[int]:
        if length <= tile_size:
            return [0]
        values = list(range(0, max(1, length - tile_size + 1), step))
        final = length - tile_size
        if values[-1] != final:
            values.append(final)
        return values

    def detect(self, image_path: Path, classes: Sequence[ClassSpec]) -> list[Detection]:
        validate_english_prompts(classes)
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        detections = list(self.backend.detect(image_path, classes))
        step = max(1, round(self.tile_size * (1 - self.overlap_ratio)))
        xs = self._starts(image.width, self.tile_size, step)
        ys = self._starts(image.height, self.tile_size, step)
        if len(xs) == len(ys) == 1:
            for item in detections:
                item.source = "sahi_grounding_candidate"
            return detections
        if self.temp_dir:
            self.temp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="maix-sahi-", dir=self.temp_dir) as directory:
            root = Path(directory)
            for y in ys:
                for x in xs:
                    crop = image.crop((x, y, min(x + self.tile_size, image.width), min(y + self.tile_size, image.height)))
                    tile_path = root / f"tile_{x}_{y}.jpg"
                    crop.save(tile_path, quality=95)
                    for item in self.backend.detect(tile_path, classes):
                        detections.append(
                            Detection(
                                item.class_id,
                                item.x1 + x,
                                item.y1 + y,
                                item.x2 + x,
                                item.y2 + y,
                                item.confidence,
                                item.similarity,
                                "sahi_grounding_candidate",
                            )
                        )
        for item in detections:
            item.source = "sahi_grounding_candidate"
        return non_max_suppression(detections, self.nms_iou)
