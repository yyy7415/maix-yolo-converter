from __future__ import annotations

import hashlib
import re
from datetime import datetime
from pathlib import Path
from typing import Iterable

from .models import ImageRecord, SequenceSpec


EXIF_DATETIME_FORMAT = "%Y:%m:%d %H:%M:%S"


def frame_orientation(width: int, height: int) -> str:
    if width > height:
        return "landscape"
    if width < height:
        return "portrait"
    return "square"


def _parse_exif_datetime(path: Path) -> datetime | None:
    # A source directory may be temporarily offline during a rescan.  Avoid
    # invoking Ultralytics' Image.open wrapper for a missing file: that wrapper
    # may try to auto-install the optional pi-heif plugin even though no image
    # decoding is needed here.
    if not path.is_file():
        return None
    try:
        from PIL import ExifTags, Image

        with Image.open(path) as image:
            exif = image.getexif()
            for tag, value in exif.items():
                if ExifTags.TAGS.get(tag) in {"DateTimeOriginal", "DateTimeDigitized", "DateTime"} and value:
                    try:
                        return datetime.strptime(str(value).strip(), EXIF_DATETIME_FORMAT)
                    except ValueError:
                        continue
    except (OSError, ValueError):
        return None
    return None


def _parse_filename_datetime(path: Path) -> datetime | None:
    digits = re.sub(r"\D", "", path.stem)
    for length, fmt in ((17, "%Y%m%d%H%M%S%f"), (14, "%Y%m%d%H%M%S")):
        if len(digits) >= length:
            try:
                return datetime.strptime(digits[:length], fmt)
            except ValueError:
                pass
    return None


def capture_time(path: Path) -> tuple[datetime, str]:
    value = _parse_exif_datetime(path)
    if value is not None:
        return value, "exif"
    value = _parse_filename_datetime(path)
    if value is not None:
        return value, "filename"
    return datetime.fromtimestamp(path.stat().st_mtime), "mtime"


def group_image_sequences(records: Iterable[ImageRecord], max_gap_seconds: float = 2.0) -> list[SequenceSpec]:
    if max_gap_seconds < 0:
        raise ValueError("序列间隔不能小于 0 秒")
    timed: list[tuple[datetime, str, ImageRecord]] = []
    for record in records:
        try:
            timestamp, source = capture_time(Path(record.source_path))
        except FileNotFoundError:
            if not record.captured_at:
                raise
            timestamp = datetime.fromisoformat(record.captured_at)
            source = "stored"
        record.captured_at = timestamp.isoformat()
        timed.append((timestamp, source, record))
    timed.sort(key=lambda item: (item[0], item[2].source_path.casefold()))

    time_groups: list[list[tuple[datetime, str, ImageRecord]]] = []
    for item in timed:
        if not time_groups or (item[0] - time_groups[-1][-1][0]).total_seconds() > max_gap_seconds:
            time_groups.append([item])
        else:
            time_groups[-1].append(item)

    groups: list[tuple[list[tuple[datetime, str, ImageRecord]], bool]] = []
    for time_group in time_groups:
        orientation_groups: list[list[tuple[datetime, str, ImageRecord]]] = []
        for item in time_group:
            orientation = frame_orientation(item[2].width, item[2].height)
            if not orientation_groups or frame_orientation(
                orientation_groups[-1][-1][2].width, orientation_groups[-1][-1][2].height
            ) != orientation:
                orientation_groups.append([item])
            else:
                orientation_groups[-1].append(item)
        was_orientation_split = len(orientation_groups) > 1
        groups.extend((group, was_orientation_split) for group in orientation_groups)

    result: list[SequenceSpec] = []
    for index, (group, orientation_split) in enumerate(groups, start=1):
        fingerprints = [item[2].fingerprint for item in group]
        digest = hashlib.sha1("|".join(fingerprints).encode("utf-8")).hexdigest()[:12]
        sequence_id = f"seq-{digest}"
        sources = {item[1] for item in group}
        spec = SequenceSpec(
            sequence_id=sequence_id,
            image_fingerprints=fingerprints,
            name=f"序列 {index}",
            started_at=group[0][0].isoformat(),
            ended_at=group[-1][0].isoformat(),
            grouping_source=(next(iter(sources)) if len(sources) == 1 else "mixed") + ("+orientation" if orientation_split else ""),
        )
        for _, _, record in group:
            record.sequence_id = sequence_id
        result.append(spec)
    return result
