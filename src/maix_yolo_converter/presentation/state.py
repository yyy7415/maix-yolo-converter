from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal


class PageId(str, Enum):
    HOME = "home"
    CONVERT = "convert"
    NODES = "nodes"
    ANNOTATION = "annotation"
    HISTORY = "history"
    TRAINING = "training"
    SETTINGS = "settings"
    PREVIEW = "preview"
    LOGS = "logs"
    GUIDE = "guide"


Tone = Literal["info", "busy", "success", "warning", "error"]


@dataclass(frozen=True)
class PageDescriptor:
    page_id: PageId
    title: str
    subtitle: str
    group: str
    icon: str
    compact_title: str


@dataclass(frozen=True)
class FeatureEntry:
    feature_id: str
    title: str
    description: str
    keywords: tuple[str, ...]
    page_id: PageId
    focus_target: str | None = None
    guide_id: str = ""

    @property
    def search_text(self) -> str:
        return " ".join((self.title, self.description, *self.keywords)).casefold()


PAGE_DESCRIPTORS = (
    PageDescriptor(PageId.HOME, "任务首页", "常用任务与当前状态", "开始", "home", "首页"),
    PageDescriptor(PageId.CONVERT, "模型转换", "部署包生成流水线", "模型工作流", "convert", "转换"),
    PageDescriptor(PageId.NODES, "ONNX 节点", "节点检索与输出回填", "模型工作流", "nodes", "节点"),
    PageDescriptor(PageId.ANNOTATION, "数据集标注", "自动标注、审核与 YOLO 数据集", "训练", "training", "标注"),
    PageDescriptor(PageId.HISTORY, "历史记录", "数据集、训练与转换成果", "训练", "logs", "历史"),
    PageDescriptor(PageId.PREVIEW, "命令预览", "执行前检查与命令确认", "模型工作流", "preview", "预览"),
    PageDescriptor(PageId.LOGS, "任务日志", "训练与转换运行输出", "模型工作流", "logs", "日志"),
    PageDescriptor(PageId.TRAINING, "模型训练", "训练参数与结果管理", "训练", "training", "训练"),
    PageDescriptor(PageId.SETTINGS, "环境设置", "Python、Docker 与模板", "系统", "settings", "设置"),
    PageDescriptor(PageId.GUIDE, "使用指南", "分步教程与常见问题", "开始", "preview", "指南"),
)

PAGE_BY_ID = {item.page_id: item for item in PAGE_DESCRIPTORS}
LEGACY_PAGE_ORDER = (
    PageId.CONVERT,
    PageId.NODES,
    PageId.TRAINING,
    PageId.SETTINGS,
    PageId.PREVIEW,
    PageId.LOGS,
)


class FeatureRegistry:
    entries = (
        FeatureEntry("convert.model", "选择模型", "导入 .pt 或 .onnx 模型", ("模型", "导入", "pt", "onnx"), PageId.CONVERT, "model_path_edit"),
        FeatureEntry("convert.device", "目标设备", "选择 MaixCAM 或 MaixCAM2", ("设备", "maixcam", "maixcam2"), PageId.CONVERT, "device_combo"),
        FeatureEntry("convert.labels", "Labels 与输出配置", "配置类别、输入节点和输出节点", ("labels", "input", "output", "节点"), PageId.CONVERT, "labels_edit"),
        FeatureEntry("convert.preflight", "转换前检查", "检查阻断问题和 Docker 安全目录", ("检查", "preflight", "安全"), PageId.PREVIEW, "command_preview_text"),
        FeatureEntry("nodes.search", "搜索 ONNX 节点", "按名称、类型、输入或输出过滤节点", ("node", "节点", "搜索", "output"), PageId.NODES, "node_search_edit"),
        FeatureEntry("annotation.dataset", "自动标注数据集", "文本检测、示例筛选、视觉 API 复核与人工审核", ("标注", "annotation", "dataset", "grounding dino", "clip", "识图"), PageId.ANNOTATION, "source_edit"),
        FeatureEntry("annotation.capabilities", "检测自动标注模型", "检查 Grounding DINO、SAM2、CLIP 和本地翻译的实际职责与可用性", ("sam2", "grounding dino", "clip", "模型检测", "没有框", "cuda不可用", "自动标注环境"), PageId.ANNOTATION, "annotation_capability_panel", "annotation_models"),
        FeatureEntry("annotation.append", "追加图片文件夹", "向已有标注项目追加并审核新图片", ("追加图片", "添加图片", "扩充标注", "append images"), PageId.ANNOTATION),
        FeatureEntry("history.records", "历史记录", "恢复数据集、训练和转换成果", ("历史", "记录", "恢复", "best.pt"), PageId.HISTORY),
        FeatureEntry("history.incremental", "扩充或合并训练集", "从历史数据集继续标注，或合并另一个 YOLO data.yaml", ("扩充数据集", "合并训练集", "增量数据集", "incremental dataset"), PageId.HISTORY),
        FeatureEntry("training.start", "模型训练", "配置并启动 YOLO 训练", ("训练", "train", "epochs", "batch"), PageId.TRAINING, "train_data_edit"),
        FeatureEntry("settings.python", "Python 与 Conda", "选择任务使用的 Python 环境", ("python", "conda", "环境"), PageId.SETTINGS, "python_executable_edit"),
        FeatureEntry("settings.setup", "环境准备向导", "检测新电脑环境并准备所选设备工具链", ("环境准备", "Python 3.10+", "Docker Desktop", "WSL2", "tpu-mlir", "Pulsar2", "离线工具链"), PageId.SETTINGS, "environment_setup_button", "environment_setup"),
        FeatureEntry("settings.deep_probe", "深度只读环境检测", "使用按需管理员权限检查 Docker、WSL2、Hyper-V、GPU 和磁盘", ("深度检测", "管理员", "UAC", "Docker Engine", "Hyper-V", "GPU"), PageId.SETTINGS, "deep_environment_probe"),
        FeatureEntry("settings.docker", "Docker 后端", "配置 MaixCAM 和 MaixCAM2 容器", ("docker", "native", "backend", "后端"), PageId.SETTINGS, "maixcam_backend_combo"),
        FeatureEntry("settings.cleanup", "清理项目缓存", "清理安全缓存、Docker 暂存并优化模型重复存储", ("清理缓存", "清理", "缓存", "空间", "cleanup", "storage"), PageId.SETTINGS, "cleanup_cache_btn"),
        FeatureEntry("settings.templates", "高级命令模板", "编辑导出、训练和转换命令", ("模板", "template", "命令"), PageId.SETTINGS, "advanced_toggle"),
        FeatureEntry("preview.commands", "命令预览", "查看转换、训练和环境检查输出", ("预览", "preview", "command"), PageId.PREVIEW, "command_preview_text"),
        FeatureEntry("logs.output", "任务日志", "查看后台任务实时输出", ("日志", "log", "错误", "输出"), PageId.LOGS, "log_text"),
        FeatureEntry("guide.help", "使用指南", "查看完整流程教程和常见问题排查", ("教程", "帮助", "新手", "F1", "guide", "help"), PageId.GUIDE, "guide_search_edit"),
        FeatureEntry("guide.review", "异常帧怎么处理", "本帧正确、修正本帧、目标不可见的选择方法", ("异常帧", "没有框", "漂移", "运动模糊", "出画"), PageId.GUIDE, guide_id="review_anomalies"),
        FeatureEntry("guide.annotation_models", "自动标注模型能力教程", "区分目标检测、种子跟踪、外观筛选和中文翻译", ("sam2是什么", "grounding dino", "clip", "检测功能", "模型未验证"), PageId.GUIDE, guide_id="annotation_models"),
        FeatureEntry("guide.incremental", "增量训练集教程", "追加图片、合并 data.yaml 和新数据微调", ("追加图片", "合并训练集", "incremental dataset", "新数据"), PageId.GUIDE, guide_id="dataset_export"),
        FeatureEntry("guide.training", "训练与续训教程", "轮数建议、早停、OOM、训练中和 best.pt", ("OOM", "过拟合", "轮数", "续训", "训练中", "patience"), PageId.GUIDE, guide_id="training"),
        FeatureEntry("guide.conversion", "best.pt 转换教程", "校准集、MaixCAM/MaixCAM2 和部署产物", ("找不到 best.pt", "校准集", "cvimodel", "axmodel"), PageId.GUIDE, guide_id="conversion"),
        FeatureEntry("guide.troubleshooting", "常见错误排查", "从日志定位 GPU、下载和 Docker 问题", ("报错", "GPU", "CUDA", "下载失败", "Docker", "日志"), PageId.GUIDE, guide_id="troubleshooting"),
    )

    @classmethod
    def search(cls, query: str) -> list[FeatureEntry]:
        words = tuple(part.casefold() for part in query.split() if part)
        if not words:
            return list(cls.entries)
        matches = [entry for entry in cls.entries if all(word in entry.search_text for word in words)]

        def relevance(entry: FeatureEntry) -> tuple[int, int]:
            title = entry.title.casefold()
            exact_keywords = {keyword.casefold() for keyword in entry.keywords}
            score = 0
            for word in words:
                if word == title:
                    score += 0
                elif word in title:
                    score += 1
                elif word in exact_keywords:
                    score += 2
                elif word in entry.description.casefold():
                    score += 3
                else:
                    score += 4
            return score, cls.entries.index(entry)

        return sorted(matches, key=relevance)
