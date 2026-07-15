from maix_yolo_converter.annotation.models import (
    AnnotationProject, Detection, ImageRecord, ObjectTrack, SequenceSpec, TrackFrame,
)
from maix_yolo_converter.annotation.workflow import AnnotationWorkflowController, AnnotationWorkflowStage


def make_state():
    project = AnnotationProject("src", "out")
    record = ImageRecord("a.jpg", 100, 80, "a", sequence_id="seq")
    project.images = [record]; project.sequences = [SequenceSpec("seq", ["a"])]
    return project, record


def test_workflow_progressively_reveals_primary_action():
    controller = AnnotationWorkflowController(); project, record = make_state()
    assert controller.derive(project, None, None).stage == AnnotationWorkflowStage.SELECT_FRAME
    draw = controller.derive(project, record, None)
    assert draw.stage == AnnotationWorkflowStage.DRAW_BOX and draw.show_candidate_action
    record.detections = [Detection("ball", 1, 1, 20, 20, 1)]
    ready = controller.derive(project, record, None)
    assert ready.stage == AnnotationWorkflowStage.READY_TO_TRACK
    track = ObjectTrack("seq", "ball", frames=[TrackFrame(0, "a", (1, 1, 20, 20), .9)])
    assert controller.derive(project, record, track).stage == AnnotationWorkflowStage.REVIEW
    track.review_status = "accepted"
    assert controller.derive(project, record, track).stage == AnnotationWorkflowStage.ACCEPTED


def test_sequence_status_uses_chinese_user_facing_states():
    controller = AnnotationWorkflowController(); project, _record = make_state(); sequence = project.sequences[0]
    assert controller.sequence_status(project, sequence) == "未开始"
    track = ObjectTrack("seq", "ball"); project.tracks = [track]
    assert controller.sequence_status(project, sequence) == "未开始"
    track.frames = [TrackFrame(0, "a", (1, 1, 2, 2), .9, quality_flags=["area_jump"])]
    assert controller.sequence_status(project, sequence) == "有异常"
