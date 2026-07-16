from __future__ import annotations

from collections.abc import Sequence


MIN_PYTHON_VERSION = (3, 10)
PYTHON_REQUIREMENT_LABEL = "64 位 Python 3.10+"


def is_supported_python(version: Sequence[int], bits: int) -> bool:
    """Return whether an interpreter satisfies the portable launcher contract."""
    if len(version) < 2:
        return False
    return int(version[0]) == 3 and int(version[1]) >= MIN_PYTHON_VERSION[1] and bits == 64
