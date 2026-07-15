from pathlib import Path

from maix_yolo_converter.training_analysis import TrainingAnalyzer, TrainingMetricsReader, collect_training_images, initial_epoch_recommendation, recommend_epochs


def write_ultralytics_csv(path: Path, rows: list[list[float]]) -> Path:
    header = "epoch,train/box_loss,train/cls_loss,val/box_loss,val/cls_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
    path.write_text(header + "\n".join(",".join(str(value) for value in row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_reader_normalizes_ultralytics_columns(tmp_path: Path):
    path = write_ultralytics_csv(tmp_path / "results.csv", [[1, 1, 2, 1.2, 2.2, .7, .8, .75, .5]])
    metrics = TrainingMetricsReader().read(path)
    assert metrics.series["train_box_loss"] == [1.0]
    assert metrics.series["recall"] == [.8]
    assert metrics.series["map5095"] == [.5]


def test_reader_normalizes_yolov5_columns(tmp_path: Path):
    path = tmp_path / "results.csv"
    path.write_text("epoch, train/box_loss, val/box_loss, metrics/precision, metrics/recall, metrics/mAP_0.5, metrics/mAP_0.5:0.95\n0,1,1.2,.7,.8,.75,.5\n", encoding="utf-8")
    metrics = TrainingMetricsReader().read(path)
    assert metrics.series["precision"] == [.7]
    assert metrics.series["map50"] == [.75]


def test_analyzer_detects_overfit_and_box_quality(tmp_path: Path):
    rows = []
    for epoch in range(20):
        train = 1.0 - epoch * .025
        val = .8 + max(0, epoch - 14) * .03
        map5095 = .55 + min(epoch, 14) * .01 - max(0, epoch - 14) * .008
        rows.append([epoch, train, train, val, val, .8, .62, .90, map5095])
    metrics = TrainingMetricsReader().read(write_ultralytics_csv(tmp_path / "results.csv", rows))
    analysis = TrainingAnalyzer().analyze(metrics)
    codes = {finding.code for finding in analysis.findings}
    assert "overfit" in codes
    assert "box_quality" in codes
    assert "recall" in codes


def test_analyzer_reports_insufficient_epochs(tmp_path: Path):
    rows = [[epoch, 1, 1, 1, 1, .8, .8, .8, .6] for epoch in range(5)]
    analysis = TrainingAnalyzer().analyze(TrainingMetricsReader().read(write_ultralytics_csv(tmp_path / "results.csv", rows)))
    assert analysis.findings[0].code == "insufficient"


def test_collect_training_images(tmp_path: Path):
    for name in ["results.png", "PR_curve.png", "notes.png"]:
        (tmp_path / name).write_bytes(b"x")
    assert {path.name for path in collect_training_images(tmp_path)} == {"results.png", "PR_curve.png"}


def test_epoch_advisor_uses_dataset_size_and_recent_best(tmp_path: Path):
    assert initial_epoch_recommendation(159).recommended == 30
    rows = [[epoch, 1, 1, 1, 1, .8, .8, .8, .4 + epoch * .02] for epoch in range(1, 16)]
    metrics = TrainingMetricsReader().read(write_ultralytics_csv(tmp_path / "results.csv", rows))
    recommendation = recommend_epochs(metrics, 159)
    assert (recommendation.minimum, recommendation.recommended, recommendation.maximum) == (20, 25, 30)
    assert recommendation.action == "extend"
