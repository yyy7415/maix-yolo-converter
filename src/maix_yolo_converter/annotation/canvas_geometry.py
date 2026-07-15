from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


Handle = Literal["nw", "n", "ne", "e", "se", "s", "sw", "w"]
IntBox = tuple[int, int, int, int]


def normalize_int_box(box: tuple[float, float, float, float], width: int, height: int) -> IntBox:
    """Round, normalize and clip an XYXY box while preserving a 1 px minimum."""
    if width < 1 or height < 1:
        return 0, 0, 0, 0
    ax, ay, bx, by = (int(round(value)) for value in box)
    x1, x2 = sorted((max(0, min(width, ax)), max(0, min(width, bx))))
    y1, y2 = sorted((max(0, min(height, ay)), max(0, min(height, by))))
    if x1 == x2:
        if x2 < width:
            x2 += 1
        else:
            x1 = max(0, x1 - 1)
    if y1 == y2:
        if y2 < height:
            y2 += 1
        else:
            y1 = max(0, y1 - 1)
    return x1, y1, x2, y2


def move_int_box(box: tuple[float, float, float, float], dx: float, dy: float, width: int, height: int) -> IntBox:
    x1, y1, x2, y2 = normalize_int_box(box, width, height)
    box_width, box_height = x2 - x1, y2 - y1
    nx1 = max(0, min(width - box_width, x1 + int(round(dx))))
    ny1 = max(0, min(height - box_height, y1 + int(round(dy))))
    return nx1, ny1, nx1 + box_width, ny1 + box_height


def resize_int_box(
    box: tuple[float, float, float, float], handle: Handle, x: float, y: float, width: int, height: int,
) -> tuple[IntBox, Handle]:
    """Resize an edge/corner and swap its active side when it crosses the opposite edge."""
    x1, y1, x2, y2 = normalize_int_box(box, width, height)
    px, py = int(round(x)), int(round(y))
    horizontal = handle[-1] if handle in {"nw", "ne", "sw", "se"} else (handle if handle in {"w", "e"} else "")
    vertical = handle[0] if handle in {"nw", "ne", "sw", "se"} else (handle if handle in {"n", "s"} else "")
    if horizontal == "w": x1 = px
    elif horizontal == "e": x2 = px
    if vertical == "n": y1 = py
    elif vertical == "s": y2 = py

    new_h = horizontal
    new_v = vertical
    if x1 > x2:
        x1, x2 = x2, x1
        new_h = "e" if horizontal == "w" else "w"
    if y1 > y2:
        y1, y2 = y2, y1
        new_v = "s" if vertical == "n" else "n"
    result = normalize_int_box((x1, y1, x2, y2), width, height)
    if new_h and new_v:
        return result, (new_v + new_h)  # type: ignore[return-value]
    return result, (new_h or new_v or handle)  # type: ignore[return-value]


def handle_points(box: tuple[float, float, float, float]) -> dict[Handle, tuple[float, float]]:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return {"nw": (x1, y1), "n": (cx, y1), "ne": (x2, y1), "e": (x2, cy),
            "se": (x2, y2), "s": (cx, y2), "sw": (x1, y2), "w": (x1, cy)}


def hit_test_handle(box: tuple[float, float, float, float], x: float, y: float, radius: float = 7.0) -> Handle | None:
    for name, (hx, hy) in handle_points(box).items():
        if abs(x - hx) <= radius and abs(y - hy) <= radius:
            return name
    return None


@dataclass
class CanvasViewport:
    image_width: int = 0
    image_height: int = 0
    viewport_width: int = 0
    viewport_height: int = 0
    scale: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    max_scale: float = 16.0

    @property
    def fit_scale(self) -> float:
        if not self.image_width or not self.image_height or not self.viewport_width or not self.viewport_height:
            return 1.0
        return min(self.viewport_width / self.image_width, self.viewport_height / self.image_height)

    def configure(self, image_width: int, image_height: int, viewport_width: int, viewport_height: int, fit: bool = False) -> None:
        self.image_width, self.image_height = image_width, image_height
        self.viewport_width, self.viewport_height = viewport_width, viewport_height
        if fit:
            self.fit()
        else:
            self.clamp_pan()

    def fit(self) -> None:
        self.scale = self.fit_scale
        self.offset_x = (self.viewport_width - self.image_width * self.scale) / 2
        self.offset_y = (self.viewport_height - self.image_height * self.scale) / 2

    def image_to_view(self, x: float, y: float) -> tuple[float, float]:
        return self.offset_x + x * self.scale, self.offset_y + y * self.scale

    def view_to_image(self, x: float, y: float, clip: bool = True) -> tuple[float, float]:
        if self.scale <= 0:
            return 0.0, 0.0
        ix, iy = (x - self.offset_x) / self.scale, (y - self.offset_y) / self.scale
        if clip:
            ix = max(0.0, min(self.image_width, ix)); iy = max(0.0, min(self.image_height, iy))
        return ix, iy

    def set_scale(self, scale: float, anchor_x: float | None = None, anchor_y: float | None = None) -> None:
        minimum = min(self.fit_scale, 1.0)
        new_scale = max(minimum, min(self.max_scale, scale))
        ax = self.viewport_width / 2 if anchor_x is None else anchor_x
        ay = self.viewport_height / 2 if anchor_y is None else anchor_y
        ix, iy = self.view_to_image(ax, ay, clip=False)
        self.scale = new_scale
        self.offset_x = ax - ix * new_scale; self.offset_y = ay - iy * new_scale
        self.clamp_pan()

    def pan(self, dx: float, dy: float) -> None:
        self.offset_x += dx; self.offset_y += dy
        self.clamp_pan()

    def clamp_pan(self) -> None:
        drawn_w, drawn_h = self.image_width * self.scale, self.image_height * self.scale
        if drawn_w <= self.viewport_width:
            self.offset_x = (self.viewport_width - drawn_w) / 2
        else:
            self.offset_x = max(self.viewport_width - drawn_w, min(0.0, self.offset_x))
        if drawn_h <= self.viewport_height:
            self.offset_y = (self.viewport_height - drawn_h) / 2
        else:
            self.offset_y = max(self.viewport_height - drawn_h, min(0.0, self.offset_y))
