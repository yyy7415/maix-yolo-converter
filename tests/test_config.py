from pathlib import Path

from maix_yolo_converter.config import AppSettings, DEFAULT_CLIP_MODEL, DEFAULT_MAIXCAM2_DOCKER_TEMPLATE, DEFAULT_MAIXCAM2_TEMPLATE, DEFAULT_MAIXCAM_DOCKER_TEMPLATE, DEFAULT_MAIXCAM_TEMPLATE, DEFAULT_TRAIN_ULTRALYTICS, DEFAULT_TRAIN_YOLOV5, OLD_DEFAULT_TRAIN_ULTRALYTICS, PREVIOUS_DEFAULT_MAIXCAM2_DOCKER_TEMPLATE, PREVIOUS_DEFAULT_TRAIN_ULTRALYTICS, SUPPORTED_YOLO_TYPES, load_settings, save_settings


def test_settings_migration_updates_templates(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    path = tmp_path / "settings.yaml"
    path.write_text("""
conda_env: py311_env
templates:
  maixcam: old-maixcam
  maixcam2: old-maixcam2
""", encoding="utf-8")
    settings = load_settings(path)
    assert settings.settings_version == 22
    assert settings.output_mode == "model_workspace"
    assert settings.workspace_directory_name == "maix_yolo_workspace"
    assert settings.theme_mode == "night"
    assert settings.templates.maixcam == DEFAULT_MAIXCAM_TEMPLATE
    assert settings.templates.maixcam2 == DEFAULT_MAIXCAM2_TEMPLATE
    saved = path.read_text(encoding="utf-8")
    assert "settings_version: 22" in saved
    assert settings.data_root == str((tmp_path / "maix_yolo_data").resolve())
    assert settings.output_dir == str((tmp_path / "maix_yolo_data" / "outputs").resolve())
    assert "theme_mode: night" in saved


def test_default_templates_include_required_flags():
    s = AppSettings()
    assert "--mlir" in s.templates.maixcam
    assert "run_calibration.py" in s.templates.maixcam
    assert "--test_reference" in s.templates.maixcam
    assert "--target_hardware AX620E" in s.templates.maixcam2
    assert "{npu_config_path}" in s.templates.maixcam2
    assert "{vnpu_config_path}" in s.templates.maixcam2
    assert "docker exec" in s.templates.maixcam_docker
    assert "docker exec" in s.templates.maixcam2_docker
    assert "bash -c" in s.templates.maixcam2_docker
    assert "bash -lc" not in s.templates.maixcam2_docker


def test_v21_migrates_only_previous_pulsar2_default_template(tmp_path: Path):
    old_path = tmp_path / "old.yaml"
    old_path.write_text(
        "settings_version: 21\ntemplates:\n  maixcam2_docker: "
        + repr(PREVIOUS_DEFAULT_MAIXCAM2_DOCKER_TEMPLATE)
        + "\n",
        encoding="utf-8",
    )
    migrated = load_settings(old_path)
    assert migrated.settings_version == 22
    assert migrated.templates.maixcam2_docker == DEFAULT_MAIXCAM2_DOCKER_TEMPLATE

    custom_path = tmp_path / "custom.yaml"
    custom_path.write_text(
        "settings_version: 21\ntemplates:\n  maixcam2_docker: custom-pulsar2-command\n",
        encoding="utf-8",
    )
    custom = load_settings(custom_path)
    assert custom.templates.maixcam2_docker == "custom-pulsar2-command"


def test_settings_v5_adds_training_defaults(tmp_path: Path):
    path = tmp_path / "settings.yaml"
    path.write_text("settings_version: 3\ntemplates: {}\n", encoding="utf-8")
    settings = load_settings(path)
    assert settings.settings_version == 22
    assert settings.annotation_box_threshold == 0.35
    assert settings.annotation_grounding_model == "IDEA-Research/grounding-dino-tiny"
    assert settings.theme_mode == "night"
    assert settings.yolov5_train_py == "train.py"
    assert settings.default_train_imgsz == 640
    assert settings.templates.train_yolov5 == DEFAULT_TRAIN_YOLOV5
    assert settings.templates.train_ultralytics == DEFAULT_TRAIN_ULTRALYTICS
    assert settings.templates.maixcam_docker == DEFAULT_MAIXCAM_DOCKER_TEMPLATE
    assert settings.templates.maixcam2_docker == DEFAULT_MAIXCAM2_DOCKER_TEMPLATE
    assert settings.offline_augmentation_default is False
    assert settings.default_yolo_models["yolo11"] == "yolo11n.pt"


def test_supported_yolo_types_match_sipeed_docs():
    assert SUPPORTED_YOLO_TYPES == ["yolov5", "yolov8", "yolo11", "yolo26"]
    assert "yolo12" not in SUPPORTED_YOLO_TYPES


def test_theme_mode_persists(tmp_path: Path):
    path = tmp_path / "settings.yaml"
    settings = AppSettings(theme_mode="day")
    save_settings(settings, path)

    loaded = load_settings(path)
    assert loaded.theme_mode == "day"


def test_v10_migrates_only_the_old_default_clip_model(tmp_path: Path):
    old_path = tmp_path / "old.yaml"
    old_path.write_text("settings_version: 10\nannotation_clip_model: openai/clip-vit-base-patch32\n", encoding="utf-8")
    assert load_settings(old_path).annotation_clip_model == DEFAULT_CLIP_MODEL

    custom_path = tmp_path / "custom.yaml"
    custom_path.write_text("settings_version: 10\nannotation_clip_model: local/safe-clip\n", encoding="utf-8")
    assert load_settings(custom_path).annotation_clip_model == "local/safe-clip"


def test_v12_migrates_only_invalid_default_ultralytics_command(tmp_path: Path):
    old_path = tmp_path / "old.yaml"
    old_path.write_text(
        "settings_version: 12\ntemplates:\n  train_ultralytics: "
        + repr(OLD_DEFAULT_TRAIN_ULTRALYTICS)
        + "\n",
        encoding="utf-8",
    )
    assert load_settings(old_path).templates.train_ultralytics == DEFAULT_TRAIN_ULTRALYTICS

    custom_path = tmp_path / "custom.yaml"
    custom_path.write_text(
        "settings_version: 12\ntemplates:\n  train_ultralytics: custom-trainer {train_model}\n",
        encoding="utf-8",
    )
    assert load_settings(custom_path).templates.train_ultralytics == "custom-trainer {train_model}"

    previous_path = tmp_path / "previous.yaml"
    previous_path.write_text(
        "settings_version: 13\ntemplates:\n  train_ultralytics: " + repr(PREVIOUS_DEFAULT_TRAIN_ULTRALYTICS) + "\n",
        encoding="utf-8",
    )
    migrated = load_settings(previous_path)
    assert migrated.templates.train_ultralytics == DEFAULT_TRAIN_ULTRALYTICS
    assert migrated.default_train_patience == 10


def test_settings_v19_to_v20_preserves_toolchain_records(tmp_path: Path):
    path = tmp_path / "settings.yaml"
    path.write_text(
        "settings_version: 18\n"
        "toolchain_validations:\n"
        "  MaixCAM2:\n"
        "    container: objective_poitra\n"
        "    version: Pulsar2 7.0\n"
        "    fingerprint: abc\n",
        encoding="utf-8",
    )
    settings = load_settings(path)
    assert settings.settings_version == 22
    assert settings.toolchain_validations["MaixCAM2"]["container"] == "objective_poitra"
    assert settings.toolchain_validations["MaixCAM2"]["fingerprint"] == "abc"
    assert settings.environment_snapshot_schema == 1
    assert settings.environment_snapshot_path.endswith("environment_snapshot.json")
    assert settings.environment_probe_policy["allow_network"] is False
    assert settings.deep_probe_status == "not_requested"
    assert settings.deep_probe_policy["request_elevation"] is True


def test_environment_snapshot_path_cannot_escape_data_root(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    path = tmp_path / "settings.yaml"
    data_root = tmp_path / "managed"
    path.write_text(
        "settings_version: 20\n"
        f"data_root: {data_root.as_posix()}\n"
        f"environment_snapshot_path: {(tmp_path / 'outside.json').as_posix()}\n",
        encoding="utf-8",
    )
    settings = load_settings(path)
    assert Path(settings.environment_snapshot_path) == data_root / "config" / "environment_snapshot.json"

