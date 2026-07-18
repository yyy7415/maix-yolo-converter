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
