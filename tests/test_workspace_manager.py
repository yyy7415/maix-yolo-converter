from pathlib import Path

from maix_yolo_converter.workspace_manager import WorkspaceManager


def test_workspace_follows_normal_model_directory(tmp_path: Path):
    model = tmp_path / "models" / "cards.pt"
    model.parent.mkdir()
    model.write_bytes(b"x")
    manager = WorkspaceManager()
    assert manager.workspace_root(model) == model.parent / "maix_yolo_workspace" / "cards"


def test_workspace_avoids_model_data(tmp_path: Path):
    model = tmp_path / "app" / "model_data" / "cards.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"x")
    manager = WorkspaceManager()
    root = manager.workspace_root(model)
    assert root == tmp_path / "app" / "maix_yolo_workspace" / "cards"
    assert not root.is_relative_to(model.parent)


def test_workspace_allocates_numbered_runs_without_overwrite(tmp_path: Path):
    model = tmp_path / "cards.pt"
    model.write_bytes(b"x")
    manager = WorkspaceManager()
    first = manager.allocate_training(model, "yolov8")
    (first.run_dir.parent / "notes").mkdir()
    second = manager.allocate_training(model, "yolov8")
    conversion = manager.allocate_conversion(model, "MaixCAM", "yolov8")
    assert first.sequence_name == "001"
    assert second.sequence_name == "002"
    assert conversion.run_dir.name == "001"
    assert (first.workspace_root / "workspace.json").exists()


def test_best_pt_reuses_existing_workspace(tmp_path: Path):
    model = tmp_path / "cards.pt"
    model.write_bytes(b"x")
    manager = WorkspaceManager()
    training = manager.allocate_training(model, "yolov8")
    best = training.run_dir / "weights" / "best.pt"
    best.parent.mkdir()
    best.write_bytes(b"x")
    assert manager.workspace_root(best) == training.workspace_root


def test_nonlocal_model_uses_fallback_anchor(tmp_path: Path):
    manager = WorkspaceManager()
    root = manager.workspace_root("yolov8n.pt", tmp_path / "dataset")
    assert root == tmp_path / "dataset" / "maix_yolo_workspace" / "yolov8n"


def test_managed_root_keeps_external_model_outputs_inside_project(tmp_path: Path):
    external = tmp_path / "external" / "model.pt"; external.parent.mkdir(); external.write_bytes(b"x")
    managed = tmp_path / "project" / "maix_yolo_data" / "workspaces"
    manager = WorkspaceManager(managed_root=managed)
    assert manager.workspace_root(external) == managed / "model"
