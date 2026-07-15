from maix_yolo_converter.templates import render_template


def test_render_template_brace_vars():
    assert render_template("echo {model_name} {device}", {"model_name": "a", "device": "MaixCAM"}) == "echo a MaixCAM"


def test_render_template_keeps_unknown():
    assert render_template("echo {missing}", {}) == "echo {missing}"
