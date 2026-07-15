from pathlib import Path

from maix_yolo_converter.analysis_dependencies import analysis_install_args, check_analysis_dependencies


def test_missing_python_reports_all_analysis_dependencies():
    status = check_analysis_dependencies(str(Path("missing-python")))
    assert status == {"numpy": False, "matplotlib": False, "Pillow": False}
    assert analysis_install_args() == ["-m", "pip", "install", "numpy", "matplotlib", "Pillow"]
