from __future__ import annotations

from pathlib import Path

import pytest

from maix_yolo_converter.python_compat import MIN_PYTHON_VERSION, is_supported_python
from maix_yolo_converter.python_environment import parse_py_launcher_paths
from maix_yolo_converter.python_environment import select_best_python_candidate
from maix_yolo_converter.setup_models import PythonCandidate


@pytest.mark.parametrize("version", [(3, 10), (3, 11, 15), (3, 12), (3, 13), (3, 14)])
def test_supported_python_accepts_python_310_and_newer(version):
    assert is_supported_python(version, 64)


@pytest.mark.parametrize(
    ("version", "bits"),
    [((3, 9), 64), ((3, 13), 32), ((2, 7), 64), ((4, 0), 64), ((), 64)],
)
def test_supported_python_rejects_incompatible_interpreters(version, bits):
    assert not is_supported_python(version, bits)


def test_minimum_python_version_is_310():
    assert MIN_PYTHON_VERSION == (3, 10)


def test_parse_py_launcher_paths_handles_multiple_versions_and_spaces():
    output = """
 -V:3.13 *        Q:\\Python313\\python.exe
 -V:3.11          R:\\Portable Python\\python.exe
 -V:3.9           Q:\\Python39\\python.exe
"""
    assert parse_py_launcher_paths(output) == [
        Path(r"Q:\Python313\python.exe"),
        Path(r"R:\Portable Python\python.exe"),
        Path(r"Q:\Python39\python.exe"),
    ]


def test_complete_candidate_wins_over_earlier_incomplete_candidate():
    incomplete = PythonCandidate(Path("Q:/Python310/python.exe"), "saved", "3.10.14", 64, True, "缺少：onnx")
    complete = PythonCandidate(
        Path("R:/Conda/python.exe"), "conda", "3.13.5", 64, True, "运行依赖完整", True
    )
    assert select_best_python_candidate((incomplete, complete)) is complete
