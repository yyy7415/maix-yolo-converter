from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from collections.abc import Iterator
from typing import Sequence

from .models import Detection


@dataclass
class AugmentedSample:
    suffix: str
    image: object
    detections: list[Detection]


SPECIALIZED_AUGMENTATION_COUNT = 2


def specialized_detection_augmentations(
    image_path: Path, detections: Sequence[Detection], width: int, height: int,
) -> Iterator[AugmentedSample]:
    """Yield one deterministic training variant at a time.

    The yielded image remains valid until the iterator advances.  Callers should
    save it immediately; the generator closes every full-resolution object in a
    ``finally`` block, including cancellation and error paths.
    """
    from PIL import Image, ImageEnhance, ImageFilter

    digest = hashlib.sha256(str(image_path).encode("utf-8")).digest()
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    try:
        brightness = 0.72 + digest[0] / 255 * 0.55
        bright = ImageEnhance.Brightness(image).enhance(brightness)
        try:
            kernel = [0.0] * 25
            horizontal = digest[1] % 2 == 0
            for index in range(5):
                kernel[2 * 5 + index if horizontal else index * 5 + 2] = 1.0
            motion = bright.filter(ImageFilter.Kernel((5, 5), kernel, scale=5.0))
        finally:
            bright.close()
        try:
            yield AugmentedSample("motion", motion, list(detections))
        finally:
            motion.close()

        scale = 0.82 if digest[2] % 2 else 1.12
        resized = image.resize((max(1, round(width * scale)), max(1, round(height * scale))))
        sample = image.resize((1, 1))
        try:
            background = sample.getpixel((0, 0))
        finally:
            sample.close()
        boundary = Image.new("RGB", (width, height), background)
        direction_x = -1 if digest[3] % 2 else 1
        direction_y = -1 if digest[4] % 2 else 1
        dx = round(direction_x * width * 0.16)
        dy = round(direction_y * height * 0.10)
        if scale > 1:
            dx -= (resized.width - width) // 2
            dy -= (resized.height - height) // 2
        boundary.paste(resized, (dx, dy))
        resized.close()
        blurred = boundary.filter(ImageFilter.GaussianBlur(radius=1.2 + digest[5] / 255 * 2.0))
        boundary.close()
        transformed: list[Detection] = []
        for item in detections:
            x1, y1 = item.x1 * scale + dx, item.y1 * scale + dy
            x2, y2 = item.x2 * scale + dx, item.y2 * scale + dy
            clipped = max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)
            if clipped[2] - clipped[0] >= 3 and clipped[3] - clipped[1] >= 3:
                transformed.append(replace(item, x1=clipped[0], y1=clipped[1], x2=clipped[2], y2=clipped[3], source="augmentation"))
        try:
            yield AugmentedSample("boundary", blurred, transformed)
        finally:
            blurred.close()
    finally:
        image.close()


def save_augmented_image(image: object, path: Path) -> None:
    kwargs = {"quality": 92, "optimize": True} if path.suffix.lower() in {".jpg", ".jpeg"} else {}
    image.save(path, **kwargs)  # type: ignore[attr-defined]
