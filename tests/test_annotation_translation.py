from __future__ import annotations

import io
import hashlib
import zipfile
from pathlib import Path

import pytest

from maix_yolo_converter.annotation.models import AnnotationProject, ClassSpec
from maix_yolo_converter.annotation.translation import (
    HybridPromptTranslator,
    LocalCTranslate2Backend,
    TranslationError,
    TranslationModelRequired,
    glossary_prompt,
    normalize_detection_prompt,
)
import maix_yolo_converter.annotation.translation as translation_module


@pytest.mark.parametrize(
    ("name", "description", "expected"),
    [
        ("球", "", "a ball"),
        ("球", "这是一个粉蓝色小球", "a small pink and blue ball"),
        ("安全帽", "黄色塑料安全帽", "a plastic yellow safety helmet"),
        ("杯子", "透明小杯子", "a small transparent cup"),
    ],
)
def test_glossary_builds_detection_oriented_prompt(name, description, expected):
    assert glossary_prompt(name, description) == expected


def test_unknown_description_requests_local_model(tmp_path: Path):
    translator = HybridPromptTranslator(LocalCTranslate2Backend(tmp_path / "missing"))
    with pytest.raises(TranslationModelRequired, match="约 75MB"):
        translator.translate("工业零件", "带有特殊纹路的工业零件")


def test_prompt_normalization_removes_sentence_wrapper():
    assert normalize_detection_prompt("This is a small red ball.") == "a small red ball"


def test_v2_chinese_prompt_migrates_to_auto_glossary(tmp_path: Path):
    path = tmp_path / "project.json"
    path.write_text(
        '{"format_version":2,"source_dir":"src","output_root":"out",'
        '"classes_confirmed":true,"classes":[{"name":"球","text_prompt":"这是一个粉蓝色小球"}]}',
        encoding="utf-8",
    )
    project = AnnotationProject.load(path)
    assert project.format_version == 4
    assert project.classes[0].source_description == "这是一个粉蓝色小球"
    assert project.classes[0].text_prompt == "a small pink and blue ball"
    assert project.classes[0].prompt_mode == "auto"


def test_v2_english_prompt_is_preserved_as_manual(tmp_path: Path):
    path = tmp_path / "project.json"
    path.write_text(
        '{"format_version":2,"source_dir":"src","output_root":"out",'
        '"classes":[{"name":"球","text_prompt":"a toy ball","class_id":"stable"}]}',
        encoding="utf-8",
    )
    item = AnnotationProject.load(path).classes[0]
    assert item.class_id == "stable" and item.text_prompt == "a toy ball"
    assert item.prompt_mode == "manual"


def test_safe_extractor_rejects_path_traversal(monkeypatch, tmp_path: Path):
    package = tmp_path / "bad.argosmodel"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("../escape.txt", "bad")
    monkeypatch.setattr(LocalCTranslate2Backend, "_verify_package", staticmethod(lambda _path: None))
    with pytest.raises(TranslationError, match="不安全路径"):
        LocalCTranslate2Backend(tmp_path / "model").install_package(package)
    assert not (tmp_path / "escape.txt").exists()


def test_safe_extractor_ignores_stanza_pt(monkeypatch, tmp_path: Path):
    package = tmp_path / "safe.argosmodel"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("translate/metadata.json", "{}")
        archive.writestr("translate/sentencepiece.model", "sp")
        archive.writestr("translate/model/config.json", "{}")
        archive.writestr("translate/model/model.bin", "ct2")
        archive.writestr("translate/model/shared_vocabulary.json", "{}")
        archive.writestr("translate/stanza/zh/tokenize/model.pt", "unsafe")
    monkeypatch.setattr(LocalCTranslate2Backend, "_verify_package", staticmethod(lambda _path: None))
    target = LocalCTranslate2Backend(tmp_path / "model").install_package(package)
    assert (target / "model" / "model.bin").read_text() == "ct2"
    assert not list(target.rglob("*.pt"))


def test_package_verification_rejects_wrong_hash(monkeypatch, tmp_path: Path):
    package = tmp_path / "package.argosmodel"; package.write_bytes(b"known")
    monkeypatch.setattr(translation_module, "TRANSLATION_PACKAGE_SIZE", 5)
    monkeypatch.setattr(translation_module, "TRANSLATION_PACKAGE_SHA256", hashlib.sha256(b"other").hexdigest())
    with pytest.raises(TranslationError, match="SHA-256"):
        LocalCTranslate2Backend._verify_package(package)


def test_translation_download_resumes_partial(monkeypatch, tmp_path: Path):
    payload = b"safe-translation-package"
    monkeypatch.setattr(translation_module, "TRANSLATION_PACKAGE_SIZE", len(payload))
    calls = []

    class Response:
        status = 206
        def __init__(self, start, end): self.data = io.BytesIO(payload[start:end + 1]); self.headers = {"Content-Range": f"bytes {start}-{end}/{len(payload)}"}
        def getcode(self): return self.status
        def read(self, size=-1): return self.data.read(size)
        def __enter__(self): return self
        def __exit__(self, *_args): return False

    def urlopen(request, timeout):
        start, end = map(int, request.headers["Range"].removeprefix("bytes=").split("-")); calls.append((start, end, timeout)); return Response(start, end)

    backend = LocalCTranslate2Backend(tmp_path / "model")
    package_dir = backend.cache_dir.parent / "packages"; package_dir.mkdir(parents=True)
    partial = package_dir / (translation_module.TRANSLATION_PACKAGE_NAME + ".partial"); partial.write_bytes(payload[:5])
    installed = []
    monkeypatch.setattr(translation_module.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(backend, "install_package", lambda path: installed.append(path.read_bytes()) or backend.cache_dir)
    backend.download_and_install()
    assert calls[0][0] == 5
    assert installed == [payload]
