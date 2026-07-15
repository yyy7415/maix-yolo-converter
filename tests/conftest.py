from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_DATA_ROOT = PROJECT_ROOT / "maix_yolo_data" / "test_runtime" / "pytest" / "app_data"
TEST_TEMP = TEST_DATA_ROOT / "temp"
TEST_TEMP.mkdir(parents=True, exist_ok=True)
os.environ["MAIX_YOLO_PROJECT_ROOT"] = str(PROJECT_ROOT)
os.environ["MAIX_YOLO_DATA_ROOT"] = str(TEST_DATA_ROOT)
os.environ["MAIX_DISABLE_ONBOARDING"] = "1"
os.environ["YOLO_OFFLINE"] = "true"

from maix_yolo_converter.storage import ProjectStorageLayout, runtime_environment


TEST_LAYOUT = ProjectStorageLayout.from_project(PROJECT_ROOT, TEST_DATA_ROOT)
TEST_ENVIRONMENT = runtime_environment(TEST_LAYOUT)
for key, value in TEST_ENVIRONMENT.items():
    os.environ[key] = value
tempfile.tempdir = str(TEST_TEMP)


@pytest.fixture(autouse=True)
def isolate_project_storage_environment(monkeypatch):
    for key, value in TEST_ENVIRONMENT.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("MAIX_DISABLE_ONBOARDING", "1")
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    tempfile.tempdir = str(TEST_TEMP)
    yield
    tempfile.tempdir = str(TEST_TEMP)
