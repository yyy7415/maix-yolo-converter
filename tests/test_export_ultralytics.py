from pathlib import Path

import maix_yolo_converter.export_ultralytics as exporter


def test_export_stages_pt_inside_output_directory(tmp_path: Path, monkeypatch):
    source_dir = tmp_path / "model_data"
    source_dir.mkdir()
    source = source_dir / "model.pt"
    source.write_bytes(b"weights")
    output = tmp_path / "output"
    loaded_paths: list[Path] = []

    class FakeYOLO:
        def __init__(self, path: str):
            self.path = Path(path)
            loaded_paths.append(self.path)

        def export(self, **_kwargs):
            exported = self.path.with_suffix(".onnx")
            exported.write_bytes(b"onnx")
            return str(exported)

    monkeypatch.setattr(exporter, "YOLO", FakeYOLO)

    assert exporter.main([str(source), "320", "224", str(output)]) == 0
    assert (output / "model.onnx").read_bytes() == b"onnx"
    assert not (source_dir / "model.onnx").exists()
    assert loaded_paths[0].parent.parent == output.resolve()
    assert not any(path.suffix == ".pt" for path in output.rglob("*"))


def test_export_prefers_gpu_and_retries_cpu(tmp_path: Path, monkeypatch, capsys):
    source = tmp_path / "model.pt"
    source.write_bytes(b"weights")
    output = tmp_path / "output"
    devices: list[object] = []

    class FakeYOLO:
        def __init__(self, path: str):
            self.path = Path(path)

        def export(self, **kwargs):
            device = kwargs["device"]
            devices.append(device)
            if device == 0:
                raise RuntimeError("simulated CUDA export failure")
            exported = self.path.with_suffix(".onnx")
            exported.write_bytes(b"onnx")
            return str(exported)

    monkeypatch.setattr(exporter, "YOLO", FakeYOLO)
    monkeypatch.setattr(exporter.torch.cuda, "is_available", lambda: True)

    assert exporter.main([str(source), "320", "224", str(output)]) == 0
    assert devices == [0, "cpu"]
    assert "[EXPORT_DEVICE]=cpu_fallback" in capsys.readouterr().out
    assert (output / "model.onnx").exists()
