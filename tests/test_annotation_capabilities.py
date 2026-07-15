from __future__ import annotations

import json
from pathlib import Path

import pytest

from maix_yolo_converter.annotation.capabilities import (
    AnnotationCapabilityProbe,
    AnnotationCapabilityVerificationService,
    CapabilityCancellationToken,
    CapabilityVerificationCancelled,
    require_capability,
)
from maix_yolo_converter.storage import ProjectStorageLayout


def _python_data(*, cuda: bool = True, missing: tuple[str, ...] = ()) -> dict[str, object]:
    packages = {
        name: name not in missing
        for name in ("torch", "transformers", "PIL", "safetensors", "ctranslate2", "sentencepiece")
    }
    return {
        "packages": packages,
        "python_version": "3.11.15",
        "torch_version": "2.5.1+cu121",
        "transformers_version": "4.53.0",
        "cuda_available": cuda,
        "cuda_devices": ["Test GPU"] if cuda else [],
    }


def _snapshot(root: Path, name: str, model_type: str) -> Path:
    path = root / "safe_snapshots" / name
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps({"model_type": model_type}), encoding="utf-8")
    (path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"safe")
    if model_type == "grounding-dino":
        (path / "tokenizer.json").write_text("{}", encoding="utf-8")
    elif model_type == "sam2_video":
        (path / "video_preprocessor_config.json").write_text("{}", encoding="utf-8")
    elif model_type == "clip":
        (path / "vocab.json").write_text("{}", encoding="utf-8")
    return path


def _translation(root: Path) -> Path:
    path = root / "translation" / "zh_en_1_9"
    (path / "model").mkdir(parents=True)
    (path / "sentencepiece.model").write_bytes(b"sp")
    (path / "model" / "config.json").write_text("{}", encoding="utf-8")
    (path / "model" / "model.bin").write_bytes(b"ct2")
    return path


def _complete_probe(tmp_path: Path, *, cuda: bool = True, clip_required: bool = True):
    layout = ProjectStorageLayout.from_project(tmp_path)
    cache = tmp_path / "models"
    _snapshot(cache, "ground", "grounding-dino")
    _snapshot(cache, "sam", "sam2_video")
    _snapshot(cache, "clip", "clip")
    _translation(cache)
    probe = AnnotationCapabilityProbe(
        layout, "D:/env/python.exe", grounding_model=str(cache / "safe_snapshots" / "ground"),
        sam2_model=str(cache / "safe_snapshots" / "sam"),
        clip_model=str(cache / "safe_snapshots" / "clip"), cache_dir=cache,
        clip_required=clip_required, inspector=lambda _path: _python_data(cuda=cuda),
    )
    return probe, probe.probe()


def test_fast_probe_classifies_complete_models_without_writing_report(tmp_path: Path):
    probe, result = _complete_probe(tmp_path)
    assert result.python_executable == "D:/env/python.exe"
    assert result.cuda_available
    assert result.get("grounding_dino").state == "installed_unverified"
    assert result.get("sam2").state == "installed_unverified"
    assert result.get("clip").state == "installed_unverified"
    assert result.get("translation").state == "installed_unverified"
    assert not probe.report_path.exists()


def test_fast_probe_distinguishes_cuda_optional_clip_and_wrong_model(tmp_path: Path):
    probe, result = _complete_probe(tmp_path, cuda=False, clip_required=False)
    assert result.get("sam2").state == "cuda_unavailable"
    assert result.get("clip").state == "not_required"
    config = Path(result.get("grounding_dino").model_path) / "config.json"
    config.write_text(json.dumps({"model_type": "clip"}), encoding="utf-8")
    changed = probe.probe()
    assert changed.get("grounding_dino").state == "incompatible"


def test_fast_probe_reports_missing_dependency_and_corrupt_files(tmp_path: Path):
    probe, _result = _complete_probe(tmp_path)
    probe.inspector = lambda _path: _python_data(missing=("transformers",))
    missing = probe.probe()
    assert missing.get("grounding_dino").state == "dependency_missing"
    probe.inspector = lambda _path: _python_data()
    Path(missing.get("clip").model_path, "model.safetensors").write_bytes(b"")
    corrupt = probe.probe()
    assert corrupt.get("clip").state == "corrupt"


def test_verification_uses_selected_python_and_persists_matching_fingerprint(tmp_path: Path):
    probe, snapshot = _complete_probe(tmp_path)
    commands: list[list[str]] = []

    def runner(command, env, _token):
        commands.append(list(command))
        assert env["HF_HUB_OFFLINE"] == "1"
        assert env["TRANSFORMERS_OFFLINE"] == "1"
        return 0, json.dumps({"detail": "offline smoke ok"}), ""

    service = AnnotationCapabilityVerificationService(probe.layout, runner)
    report = service.verify(snapshot, ("grounding_dino", "translation"))
    assert all(item.success for item in report.results)
    assert all(command[0] == snapshot.python_executable for command in commands)
    assert all("maix_yolo_converter.verify_annotation_capability" in command for command in commands)
    refreshed = probe.probe()
    assert refreshed.get("grounding_dino").state == "verified"
    assert refreshed.get("translation").state == "verified"
    assert refreshed.get("sam2").state == "installed_unverified"


def test_changed_model_fingerprint_invalidates_previous_verification(tmp_path: Path):
    probe, snapshot = _complete_probe(tmp_path)
    service = AnnotationCapabilityVerificationService(
        probe.layout, lambda _command, _env, _token: (0, '{"detail":"ok"}', ""),
    )
    service.verify(snapshot, ("grounding_dino",))
    assert probe.probe().get("grounding_dino").state == "verified"
    Path(snapshot.get("grounding_dino").model_path, "tokenizer.json").write_text('{"changed":true}', encoding="utf-8")
    assert probe.probe().get("grounding_dino").state == "installed_unverified"


def test_cancelled_verification_stops_before_running_component(tmp_path: Path):
    probe, snapshot = _complete_probe(tmp_path)
    token = CapabilityCancellationToken(); token.cancel()
    service = AnnotationCapabilityVerificationService(
        probe.layout, lambda _command, _env, _token: pytest.fail("runner must not execute"),
    )
    with pytest.raises(CapabilityVerificationCancelled):
        service.verify(snapshot, ("grounding_dino",), token)


def test_one_verification_failure_does_not_skip_remaining_components(tmp_path: Path):
    probe, snapshot = _complete_probe(tmp_path)
    calls = 0

    def runner(_command, _env, _token):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("worker could not start")
        return 0, '{"detail":"second passed"}', ""

    report = AnnotationCapabilityVerificationService(probe.layout, runner).verify(
        snapshot, ("grounding_dino", "translation"),
    )
    assert calls == 2
    assert [item.success for item in report.results] == [False, True]


def test_capability_gate_explains_sam2_is_unavailable_without_cuda(tmp_path: Path):
    _probe, snapshot = _complete_probe(tmp_path, cuda=False)
    with pytest.raises(RuntimeError, match="SAM2.*CUDA"):
        require_capability(snapshot, "sam2")
