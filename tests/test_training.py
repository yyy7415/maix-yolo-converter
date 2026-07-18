import json
from pathlib import Path

from maix_yolo_converter.config import AppSettings, ToolTemplates
from maix_yolo_converter.training import TrainingPreflightResult, TrainingRequest, TrainingService, build_training_continuation, find_training_artifacts, preflight_training, preflight_training_result, render_training_command, training_repair_args


def test_render_ultralytics_training_template(tmp_path: Path):
    data = tmp_path / "data.yaml"
    data.write_text("path: .\n", encoding="utf-8")
    req = TrainingRequest(data_yaml=data, train_model="yolov8n.pt", yolo_type="yolov8", imgsz=640, epochs=3, batch=2, train_project=tmp_path / "runs", train_name="cards", run_command=False)
    cmd = render_training_command(req, AppSettings(python_executable=r"C:\Python\python.exe"))
    assert "-m maix_yolo_converter.train_ultralytics" in cmd
    assert "-m ultralytics" not in cmd
    assert "--model yolov8n.pt" in cmd
    assert "--imgsz 640" in cmd
    assert "--epochs 3" in cmd


def test_render_yolo26_uses_ultralytics_template(tmp_path: Path):
    data = tmp_path / "data.yaml"
    data.write_text("path: .\n", encoding="utf-8")
    settings = AppSettings(python_executable=r"C:\Python\python.exe", yolov5_train_py=r"C:\missing\train.py")
    req = TrainingRequest(data_yaml=data, train_model="yolo26n.pt", yolo_type="yolo26", train_project=tmp_path / "runs", train_name="cards", run_command=False)
    cmd = render_training_command(req, settings)
    assert "-m maix_yolo_converter.train_ultralytics" in cmd
    assert "-m ultralytics" not in cmd
    assert "--model yolo26n.pt" in cmd
    assert "train.py" not in cmd


def test_managed_wrapper_does_not_append_cli_exist_ok(tmp_path: Path):
    data = tmp_path / "data.yaml"; data.write_text("path: .\n", encoding="utf-8")
    model = tmp_path / "model.pt"; model.write_bytes(b"model")
    request = TrainingRequest(data, model, "yolov8", managed_workspace=True)
    command = render_training_command(request, AppSettings())
    assert "exist_ok=" not in command


def test_render_yolov5_training_template(tmp_path: Path):
    data = tmp_path / "data.yaml"
    data.write_text("path: .\n", encoding="utf-8")
    settings = AppSettings(python_executable=r"C:\Python\python.exe", yolov5_train_py=str(tmp_path / "train.py"))
    req = TrainingRequest(data_yaml=data, train_model="yolov5s.pt", yolo_type="yolov5", train_project=tmp_path / "runs", train_name="cards", run_command=False)
    cmd = render_training_command(req, settings)
    assert "--weights yolov5s.pt" in cmd
    assert "--data" in cmd
    assert "--img 640" in cmd


def test_find_training_artifacts(tmp_path: Path):
    run = tmp_path / "runs" / "cards" / "weights"
    run.mkdir(parents=True)
    best = run / "best.pt"
    last = run / "last.pt"
    best.write_text("best", encoding="utf-8")
    last.write_text("last", encoding="utf-8")
    (tmp_path / "runs" / "cards" / "results.csv").write_text("x", encoding="utf-8")
    found_best, found_last, artifacts = find_training_artifacts(tmp_path / "runs", "cards")
    assert found_best == best
    assert found_last == last
    assert best in artifacts


def test_training_preflight_missing_data(tmp_path: Path):
    req = TrainingRequest(data_yaml=tmp_path / "missing.yaml", train_model="yolov8n.pt", yolo_type="yolov8")
    issues = preflight_training(req, AppSettings(python_executable=r"C:\missing\python.exe"), ultralytics_available=False)
    assert any("data.yaml" in x for x in issues)
    assert any("Python" in x for x in issues)
    assert any("ultralytics" in x for x in issues)


def test_yolo26_preflight_does_not_check_yolov5_train_py(tmp_path: Path):
    data = tmp_path / "data.yaml"
    data.write_text("path: .\n", encoding="utf-8")
    req = TrainingRequest(data_yaml=data, train_model="yolo26n.pt", yolo_type="yolo26")
    issues = preflight_training(req, AppSettings(python_executable=r"C:\missing\python.exe", yolov5_train_py=r"C:\missing\train.py"), ultralytics_available=True)
    assert not any("train.py" in x for x in issues)


def test_training_service_uses_numbered_model_workspace(tmp_path: Path):
    data = tmp_path / "dataset" / "data.yaml"
    data.parent.mkdir()
    data.write_text("path: .\n", encoding="utf-8")
    model = tmp_path / "models" / "cards.pt"
    model.parent.mkdir()
    model.write_bytes(b"x")
    settings = AppSettings(output_mode="model_workspace")
    request = TrainingRequest(data, model, "yolov8", run_command=False)

    result = TrainingService(settings).train(request)

    assert result.output_dir == Path(settings.workspace_root_dir) / "cards" / "training" / "yolov8" / "001"
    assert result.log_path.parent == result.output_dir
    assert (result.output_dir / "training_params.json").exists()
    assert request.managed_workspace
    assert request.train_name == "001"


def test_training_command_is_logged_once(monkeypatch, tmp_path: Path):
    data = tmp_path / "data.yaml"; data.write_text("path: .\n", encoding="utf-8")
    model = tmp_path / "model.pt"; model.write_bytes(b"model")

    class FakeRunner:
        def run(self, command, cwd, on_log):
            on_log(f"$ {command}\n")
            return 0

    monkeypatch.setattr(
        "maix_yolo_converter.training.preflight_training_result",
        lambda *_args, **_kwargs: TrainingPreflightResult(),
    )
    request = TrainingRequest(
        data, model, "yolov8", train_project=tmp_path / "runs", train_name="001", run_command=True,
    )
    result = TrainingService(AppSettings(output_mode="custom"), runner=FakeRunner()).train(request)
    assert result.log_path.read_text(encoding="utf-8").count("$ ") == 1


def test_best_checkpoint_continuation_uses_source_epoch_and_next_workspace_number(tmp_path: Path):
    root = tmp_path / "maix_yolo_workspace" / "ball"
    root.mkdir(parents=True); (root / "workspace.json").write_text("{}", encoding="utf-8")
    parent = root / "training" / "yolo11" / "002"; (parent / "weights").mkdir(parents=True)
    best = parent / "weights" / "best.pt"; best.write_bytes(b"best")
    (parent / "results.csv").write_text(
        "epoch,metrics/mAP50-95(B)\n" + "\n".join(f"{i},{1-abs(i-8)*.05}" for i in range(1, 11)), encoding="utf-8",
    )
    (parent / "training_params.json").write_text(
        '{"request":{"data_yaml":"data.yaml","yolo_type":"yolo11","imgsz":320,"batch":16,"workers":0},"best_pt":"' + str(best).replace("\\", "\\\\") + '"}',
        encoding="utf-8",
    )
    continuation, _params = build_training_continuation(parent, 20, "parent-id")
    assert continuation.source_epoch == 8
    assert continuation.parent_completed_epochs == 10
    assert continuation.additional_epochs == 12
    request = TrainingRequest(tmp_path / "data.yaml", best, "yolo11", epochs=12, continuation=continuation)
    run_dir, workspace = TrainingService(AppSettings()).prepare_request(request)
    assert run_dir == root / "training" / "yolo11" / "003"
    assert workspace == root


def test_chained_continuation_uses_equivalent_cumulative_epoch(tmp_path: Path):
    parent = tmp_path / "training" / "yolo11" / "003"
    (parent / "weights").mkdir(parents=True)
    best = parent / "weights" / "best.pt"
    best.write_bytes(b"best")
    (parent / "results.csv").write_text(
        "epoch,metrics/mAP50-95(B)\n1,0.9\n", encoding="utf-8",
    )
    (parent / "training_params.json").write_text(
        json.dumps({
            "request": {
                "data_yaml": "data.yaml", "yolo_type": "yolo11",
                "continuation": {"source_epoch": 15, "target_total_epochs": 16},
            },
            "best_pt": str(best),
        }),
        encoding="utf-8",
    )

    continuation, _params = build_training_continuation(parent, 20)

    assert continuation.parent_completed_epochs == 16
    assert continuation.source_epoch == 16
    assert continuation.additional_epochs == 4


def test_gpu_training_is_blocked_for_cpu_only_torch(tmp_path: Path):
    data = tmp_path / "data.yaml"
    data.write_text("path: .\n", encoding="utf-8")
    request = TrainingRequest(data, "yolov8n.pt", "yolov8", train_device="0")
    environment = {
        "torch": "OK", "torch_version": "2.0.1+cpu", "cuda_build": "",
        "cuda_available": False, "ultralytics": "OK",
    }

    result = preflight_training_result(request, AppSettings(), environment)

    assert any("无法使用 CUDA" in error for error in result.errors)
    assert result.repair_action == "install_cuda_torch"


def test_explicit_cpu_training_does_not_require_cuda(tmp_path: Path):
    data = tmp_path / "data.yaml"
    data.write_text("path: .\n", encoding="utf-8")
    request = TrainingRequest(data, "yolov8n.pt", "yolov8", train_device="cpu")
    environment = {"torch": "OK", "cuda_available": False, "ultralytics": "OK"}

    result = preflight_training_result(request, AppSettings(), environment)

    assert not result.errors
    assert result.notices == ["已明确选择 CPU 训练"]


def test_gpu_index_must_exist(tmp_path: Path):
    data = tmp_path / "data.yaml"
    data.write_text("path: .\n", encoding="utf-8")
    request = TrainingRequest(data, "yolov8n.pt", "yolov8", train_device="0,1")
    environment = {
        "torch": "OK", "cuda_available": True, "cuda_device_count": 1,
        "cuda_devices": ["GPU 0"], "ultralytics": "OK",
    }

    result = preflight_training_result(request, AppSettings(), environment)

    assert any("GPU 索引不存在" in error for error in result.errors)


def test_training_repair_commands_use_selected_python_pip():
    ultra_args = training_repair_args("install_ultralytics")
    assert "--only-binary=:all:" in ultra_args
    assert "ultralytics>=8.3.169" in ultra_args
    assert "dill>=0.3.8" in ultra_args
    cuda_args = training_repair_args("install_cuda_torch")
    assert "torch" in cuda_args
    assert "--only-binary=:all:" in cuda_args
    assert "https://download.pytorch.org/whl/cu121" in cuda_args
