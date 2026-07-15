from maix_yolo_converter.mud import MudSpec, generate_mud, parse_labels


def test_parse_labels_commas_and_lines():
    assert parse_labels("cat, dog\nbird") == ["cat", "dog", "bird"]


def test_generate_maixcam_yolov5_mud():
    text = generate_mud(MudSpec(
        device="MaixCAM",
        yolo_type="yolov5",
        model_file="m.cvimodel",
        labels=["cat", "dog"],
        mean="0,0,0",
        scale="0.003,0.003,0.003",
        anchors="1,2, 3,4",
    ))
    assert "type = cvimodel" in text
    assert "model_type = yolov5" in text
    assert "anchors = 1,2, 3,4" in text
    assert "labels = cat, dog" in text


def test_generate_maixcam2_yolov8_mud():
    text = generate_mud(MudSpec(
        device="MaixCAM2",
        yolo_type="yolov8",
        model_file="m_npu.axmodel",
        model_vnpu_file="m_vnpu.axmodel",
        labels=["cat"],
        mean="0,0,0",
        scale="0.003,0.003,0.003",
    ))
    assert "type = axmodel" in text
    assert "model_npu = m_npu.axmodel" in text
    assert "model_vnpu = m_vnpu.axmodel" in text
    assert "model_type = yolov8" in text
    assert "type=detector" in text
