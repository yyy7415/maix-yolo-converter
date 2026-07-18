from pathlib import Path

from maix_yolo_converter.analysis_dependencies import analysis_install_args, check_analysis_dependencies


def test_missing_python_reports_all_analysis_dependencies():
    status = check_analysis_dependencies(str(Path("missing-python")))
    assert status == {"numpy": False, "matplotlib": False, "Pillow": False}
    args = analysis_install_args()
    assert args[:3] == ["-m", "pip", "install"]
    assert "--only-binary=:all:" in args
    assert "--prefer-binary" in args
    assert "numpy>=2.1.3" in args
