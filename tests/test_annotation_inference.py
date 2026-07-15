from __future__ import annotations

import pytest

from maix_yolo_converter.annotation.inference import (
    ClipReferenceFilter,
    GroundingDinoBackend,
    ModelCompatibilityError,
    _clip_feature_tensor,
    _download_with_resume,
)


class FakeModel:
    def to(self, _device): return self
    def eval(self): return self


def test_clip_requires_safetensors(monkeypatch, tmp_path):
    import transformers

    (tmp_path / "model.safetensors").write_bytes(b"safe")
    captured = {}
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *_args, **_kwargs: object())

    def load_model(*_args, **kwargs):
        captured.update(kwargs)
        return FakeModel()

    monkeypatch.setattr(transformers.CLIPModel, "from_pretrained", load_model)
    backend = ClipReferenceFilter(str(tmp_path), tmp_path / "cache")
    backend.prepare()
    assert captured["use_safetensors"] is True
    assert backend.require_safetensors is True


def test_bin_only_clip_gets_actionable_error(monkeypatch, tmp_path):
    import transformers

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        transformers.CLIPModel,
        "from_pretrained",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("no file named model.safetensors found")),
    )
    with pytest.raises(ModelCompatibilityError, match="PyTorch BIN"):
        ClipReferenceFilter(str(tmp_path), tmp_path / "cache").prepare()


def test_grounding_dino_also_requires_safetensors(monkeypatch, tmp_path):
    import transformers

    (tmp_path / "model.safetensors").write_bytes(b"safe")
    captured = {}
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *_args, **_kwargs: object())

    def load_model(*_args, **kwargs):
        captured.update(kwargs)
        return FakeModel()

    monkeypatch.setattr(transformers.AutoModelForZeroShotObjectDetection, "from_pretrained", load_model)
    GroundingDinoBackend(str(tmp_path), tmp_path / "cache").prepare()
    assert captured["use_safetensors"] is True


def test_safetensors_policy_cannot_be_disabled(tmp_path):
    with pytest.raises(ValueError, match="不能关闭"):
        ClipReferenceFilter("unsafe", tmp_path, require_safetensors=False)


def test_structured_clip_features_are_projected():
    import torch

    class Output:
        pooler_output = torch.tensor([[3.0, 4.0]])

    class Model:
        visual_projection = staticmethod(lambda value: value * 2)

    result = _clip_feature_tensor(Model(), Output())
    assert result.tolist() == [[6.0, 8.0]]


def test_safe_http_downloader_resets_oversized_partial(monkeypatch, tmp_path):
    import io

    payload = b"safe-model"
    calls = []

    class Response:
        status = 206
        def __init__(self, data, content_range):
            self.stream = io.BytesIO(data)
            self.headers = {"Content-Range": content_range, "Content-Length": str(len(data))}
        def getcode(self): return self.status
        def read(self, size=-1): return self.stream.read(size)
        def __enter__(self): return self
        def __exit__(self, *_args): return False

    def fake_urlopen(request, timeout):
        byte_range = request.headers["Range"]
        calls.append(byte_range)
        if byte_range == "bytes=0-0":
            return Response(payload[:1], f"bytes 0-0/{len(payload)}")
        return Response(payload, f"bytes 0-{len(payload) - 1}/{len(payload)}")

    target = tmp_path / "model.safetensors"
    target.with_suffix(".safetensors.partial").write_bytes(b"corrupt-overflow")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    assert _download_with_resume("https://example.test/model.safetensors", target, True)
    assert target.read_bytes() == payload
    assert calls == ["bytes=0-0", f"bytes=0-{len(payload) - 1}"]
