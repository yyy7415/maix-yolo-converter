from pathlib import Path


def test_no_powershell_question_mark_encoding_pollution():
    bad_patterns = ["??:", "???PT", "????"]
    offenders = []
    for path in Path("src").rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in bad_patterns:
            if pattern in text:
                offenders.append(f"{path}: contains {pattern}")
    assert not offenders, "\n".join(offenders)


def test_ui_module_imports():
    import maix_yolo_converter.ui  # noqa: F401
