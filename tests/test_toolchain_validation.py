from maix_yolo_converter.toolchain_validation import validate_toolchain_container


def _runner(outputs):
    values = iter(outputs)
    return lambda _command, _timeout: next(values)


def test_higher_tpu_mlir_version_with_required_capabilities_is_reused():
    result = validate_toolchain_container("MaixCAM", "arbitrary-name", "custom/image:4", _runner((
        (0, "/usr/bin/model_transform.py\n/usr/bin/run_calibration.py\n/usr/bin/model_deploy.py"),
        (0, "tpu_mlir 1.35.0"),
        (0, "--processor PROCESSOR; supported chips: cv181x"),
    )))
    assert result.ready
    assert result.detected_version == "tpu-mlir 1.35.0"
    assert result.compatibility == "compatible"


def test_tpu_mlir_below_minimum_is_rejected():
    result = validate_toolchain_container("MaixCAM", "legacy", runner=_runner((
        (0, "tools"), (0, "tpu_mlir 1.20.0"), (0, "--processor PROCESSOR cv181x"),
    )))
    assert not result.ready
    assert "低于最低兼容版本" in result.detail


def test_higher_pulsar2_with_ax620e_build_interface_is_reused():
    result = validate_toolchain_container("MaixCAM2", "custom-pulsar", "vendor/pulsar:7.1", _runner((
        (0, "/opt/pulsar2/pulsar2"), (0, "Pulsar2 7.1"),
        (0, "build --target_hardware TARGET --input MODEL; supports AX620E"),
    )))
    assert result.ready
    assert result.detected_version == "Pulsar2 7.1"


def test_newer_tool_without_required_interface_is_rejected():
    result = validate_toolchain_container("MaixCAM2", "future", runner=_runner((
        (0, "pulsar2"), (0, "Pulsar2 9.0"), (0, "build --chip CHIP"),
    )))
    assert not result.ready
    assert "target_hardware" in result.detail


def test_pulsar2_without_chip_enumeration_is_deferred_to_first_conversion():
    result = validate_toolchain_container("MaixCAM2", "pulsar-seven", "pulsar2:7.0", _runner((
        (0, "/opt/pulsar2/pulsar2"), (0, "Pulsar2 version 7.0.0"),
        (0, "pulsar2 build --target_hardware VALUE --input MODEL --output_dir DIR"),
    )))
    assert result.ready
    assert result.detected_version == "Pulsar2 7.0.0"
    assert result.capability_state == "first_conversion"
    assert "首次转换" in result.detail


def test_future_pulsar_version_is_not_limited_to_seven():
    result = validate_toolchain_container("MaixCAM2", "future", "vendor/pulsar:12.4", _runner((
        (0, "/usr/local/bin/pulsar2"), (0, ""),
        (0, "build --target_hardware TARGET --input MODEL; AX620E"),
    )))
    assert result.ready
    assert result.detected_version == "Pulsar2 12.4"
    assert result.capability_state == "verified"


def test_maixcam_missing_chip_enumeration_is_not_a_false_negative():
    result = validate_toolchain_container("MaixCAM", "new-tpu", "vendor/tpu:4", _runner((
        (0, "tools"), (0, "tpu_mlir 1.40.0"), (0, "--processor PROCESSOR --quantize MODE"),
    )))
    assert result.ready
    assert result.capability_state == "first_conversion"


def test_maixcam2_validation_preserves_container_path_with_non_login_shell():
    commands: list[list[str]] = []
    outputs = iter((
        (0, "/opt/pulsar2/pulsar2"),
        (0, "Pulsar2 7.0"),
        (0, "build --target_hardware AX620E"),
    ))

    def runner(command, _timeout):
        commands.append(command)
        return next(outputs)

    result = validate_toolchain_container("MaixCAM2", "maix-yolo-pulsar2-v7", "pulsar2:7.0", runner)

    assert result.ready
    assert all(command[3:5] == ["sh", "-c"] for command in commands)


def test_maixcam2_import_failure_is_reported_as_toolchain_failure():
    result = validate_toolchain_container("MaixCAM2", "broken-pulsar", "pulsar2:7.0", _runner((
        (0, "/opt/pulsar2/pulsar2"),
        (1, "ModuleNotFoundError: No module named 'google.protobuf'"),
    )))
    assert not result.ready
    assert "容器内 Pulsar2 Python 导入失败" in result.detail
    assert "google.protobuf" in result.detail
