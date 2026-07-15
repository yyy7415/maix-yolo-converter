from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .models import AnnotationProject, ImageRecord, ObjectTrack, SequenceSpec


class AnnotationWorkflowStage(str, Enum):
    SELECT_FRAME = "select_frame"
    DRAW_BOX = "draw_box"
    READY_TO_TRACK = "ready_to_track"
    RUNNING = "running"
    REVIEW = "review"
    ACCEPTED = "accepted"


@dataclass(frozen=True)
class AnnotationWorkflowView:
    stage: AnnotationWorkflowStage
    step_index: int
    title: str
    instruction: str
    primary_label: str
    primary_enabled: bool
    show_candidate_action: bool = False
    show_review_filters: bool = False


class AnnotationWorkflowController:
    STEPS = ("1 选择清晰帧", "2 框住目标", "3 自动跟踪", "4 审核异常")

    def derive(
        self,
        project: AnnotationProject | None,
        record: ImageRecord | None,
        track: ObjectTrack | None,
        task_running: bool = False,
    ) -> AnnotationWorkflowView:
        if task_running:
            return AnnotationWorkflowView(
                AnnotationWorkflowStage.RUNNING, 3, "正在自动处理",
                "任务运行时可以查看进度或安全取消。", "处理中…", False,
            )
        if project is None or record is None:
            return AnnotationWorkflowView(
                AnnotationWorkflowStage.SELECT_FRAME, 1, "选择一张清晰帧",
                "先选择序列，再从左侧选一张目标最清晰的图片。", "请选择图片", False,
            )
        if track is not None and track.review_status == "accepted":
            return AnnotationWorkflowView(
                AnnotationWorkflowStage.ACCEPTED, 4, "本段已完成",
                "轨迹已接受，可以继续处理下一段或前往导出。", "处理下一段", True, show_review_filters=True,
            )
        if track is not None and track.frames:
            flagged = len(track.flagged_frames)
            instruction = (
                f"发现 {flagged} 个异常帧，请优先检查；确认无误后接受整段。"
                if flagged else "起始、中间和结束帧均已生成，请确认后接受整段。"
            )
            return AnnotationWorkflowView(
                AnnotationWorkflowStage.REVIEW, 4, "审核跟踪结果", instruction,
                "接受本段", True, show_review_filters=True,
            )
        if record.detections:
            return AnnotationWorkflowView(
                AnnotationWorkflowStage.READY_TO_TRACK, 3, "目标框已准备",
                "点击一次即可设置种子并自动跟踪整个序列。", "开始自动跟踪本段", True,
            )
        return AnnotationWorkflowView(
            AnnotationWorkflowStage.DRAW_BOX, 2, "框住要识别的目标",
            "在图片上按住鼠标拖动，画一个贴合目标的框。识别困难时可让应用推荐候选。",
            "请在图片上画框", False, show_candidate_action=True,
        )

    @staticmethod
    def sequence_status(project: AnnotationProject, sequence: SequenceSpec) -> str:
        tracks = [item for item in project.tracks if item.sequence_id == sequence.sequence_id]
        if any(item.review_status == "accepted" for item in tracks):
            return "已完成"
        if any(item.review_status == "needs_review" or item.flagged_frames for item in tracks):
            return "有异常"
        if any(item.frames for item in tracks):
            return "等待审核"
        if any(item.seeds for item in tracks):
            return "等待跟踪"
        return "未开始"
