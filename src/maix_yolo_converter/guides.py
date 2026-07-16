from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Iterable, Literal


GUIDE_CONTENT_VERSION = 3
GuideStatus = Literal["not_started", "in_progress", "completed", "skipped"]


@dataclass(frozen=True)
class GuideStep:
    page_id: str
    anchor: str
    title: str
    body: str
    note: str = ""


@dataclass(frozen=True)
class GuideSpec:
    guide_id: str
    title: str
    summary: str
    category: str
    keywords: tuple[str, ...]
    steps: tuple[GuideStep, ...]
    flow: tuple[str, ...] = ()

    @property
    def search_text(self) -> str:
        step_text = " ".join(f"{step.title} {step.body} {step.note}" for step in self.steps)
        return " ".join((self.title, self.summary, self.category, *self.keywords, step_text)).casefold()


@dataclass
class GuideProgress:
    guide_id: str
    step_index: int = 0
    status: GuideStatus = "not_started"
    content_version: int = GUIDE_CONTENT_VERSION
    updated_at: str = ""

    @property
    def completed(self) -> bool:
        return self.status in {"completed", "skipped"}

    def touch(self) -> None:
        self.updated_at = datetime.now().astimezone().isoformat(timespec="seconds")

    def to_dict(self) -> dict:
        self.touch()
        return asdict(self)

    @classmethod
    def from_dict(cls, guide_id: str, value: object) -> "GuideProgress":
        if not isinstance(value, dict):
            return cls(guide_id)
        allowed = {"step_index", "status", "content_version", "updated_at"}
        data = {key: item for key, item in value.items() if key in allowed}
        status = str(data.get("status") or "not_started")
        if status not in {"not_started", "in_progress", "completed", "skipped"}:
            status = "not_started"
        data["status"] = status
        try:
            data["step_index"] = max(0, int(data.get("step_index") or 0))
            data["content_version"] = max(1, int(data.get("content_version") or 1))
        except (TypeError, ValueError):
            data["step_index"] = 0
            data["content_version"] = GUIDE_CONTENT_VERSION
        return cls(guide_id=guide_id, **data)


class GuideRegistry:
    def __init__(self, guides: Iterable[GuideSpec] | None = None) -> None:
        values = tuple(guides or BUILTIN_GUIDES)
        self._guides = {item.guide_id: item for item in values}
        if len(self._guides) != len(values):
            raise ValueError("教程 ID 不能重复")

    def all(self) -> tuple[GuideSpec, ...]:
        return tuple(self._guides.values())

    def get(self, guide_id: str) -> GuideSpec:
        try:
            return self._guides[guide_id]
        except KeyError as exc:
            raise KeyError(f"未知教程：{guide_id}") from exc

    def search(self, query: str) -> list[GuideSpec]:
        words = tuple(part.casefold() for part in query.split() if part)
        if not words:
            return list(self.all())
        return [item for item in self.all() if all(word in item.search_text for word in words)]


BUILTIN_GUIDES = (
    GuideSpec(
        "quick_start", "五步快速入门", "认识从图片到设备模型的完整本地工作流。", "快速入门",
        ("新手", "完整流程", "workflow", "从哪里开始"),
        (
            GuideStep("home", "home_task_grid", "先选择你的实际任务", "环境准备完成后，有原始图片时从数据集标注开始；已有 best.pt 或 ONNX 时可以直接进入模型转换。"),
            GuideStep("history", "history_table", "成果不会因关闭软件丢失", "数据集、训练和转换成功后都会进入历史记录，可以恢复、续训或再次转换。"),
            GuideStep("home", "home_workflow", "理解完整链路", "标准链路是标注并审核图片、导出 YOLO 数据集、训练得到 best.pt、转换为 MaixCAM 或 MaixCAM2 产物。"),
            GuideStep("logs", "log_text", "遇到问题先看任务日志", "日志保留当前动作和具体错误；也可以按 Ctrl+K 搜索功能或错误关键词。"),
            GuideStep("home", "home_beginner_button", "开始实际任务", "返回首页选择任务。教程只负责导航，不会替你执行任何操作。"),
        ),
        ("采集图片", "自动标注与审核", "导出 YOLO 数据集", "训练 best.pt", "转换并部署"),
    ),
    GuideSpec(
        "environment_setup", "新电脑环境与设备工具链", "优先复用兼容环境，必要时再创建独立环境并准备所选设备工具链。", "快速入门",
        ("Python 3.11 及以上", "Docker Desktop", "WSL2", "tpu-mlir", "Pulsar2", "离线工具链", "环境准备"),
        (
            GuideStep("home", "home_environment_setup", "先运行统一环境检测", "应用检测现有 Python/Conda、项目转换环境、Docker/WSL2、Docker 数据盘和已有兼容工具链。依赖完整的现有环境会直接复用。"),
            GuideStep("convert", "conversion_toolchain_gate", "先选设备，再准备对应工具链", "只选 MaixCAM 时不会下载 Pulsar2，只选 MaixCAM2 时不会下载 tpu-mlir；已有环境验证通过后直接复用。"),
            GuideStep("settings", "environment_setup_button", "随时修复或准备另一设备", "设置页可以重新检测、修复项目转换环境、导入官方离线包或准备另一设备。大文件下载必须由你确认后开始。"),
        ),
        ("安装 Python 3.11 及以上", "检测 Docker/WSL2", "选择设备", "确认空间与下载", "命令级验证"),
    ),
    GuideSpec(
        "annotation_basics", "采集图片与像素级标注", "从扫描图片到选择清晰种子、精调矩形框。", "数据标注",
        ("EXIF", "横竖屏", "画框", "撤销", "缩放", "没有框"),
        (
            GuideStep("annotation", "annotation_source", "扫描并自动分段", "选择图片目录后扫描。应用按拍摄时间和画面方向分段，同方向不同分辨率会安全归一。"),
            GuideStep("annotation", "annotation_sequence", "每段选择一张清晰帧", "优先选择目标完整、边界清楚的帧，每段通常只需一个可靠种子框。"),
            GuideStep("annotation", "annotation_canvas", "把框精确到原图像素", "使用 Ctrl+滚轮缩放、8 个手柄和方向键微调；Ctrl+Z 撤销，Delete 删除误框。"),
        ),
        ("扫描图片", "确认中文类别", "选择清晰帧", "画框并精调", "开始自动跟踪"),
    ),
    GuideSpec(
        "annotation_models", "自动标注模型能力", "确认本地模型完整，并理解每个组件实际负责什么。", "数据标注",
        ("Grounding DINO", "SAM2", "CLIP", "检测功能", "CUDA", "模型未验证"),
        (
            GuideStep("annotation", "annotation_capability_panel", "先看快速能力检测", "快速检测只检查训练/SAM2 Python、CUDA 和本地模型文件，不加载权重、占用显存或联网。"),
            GuideStep("annotation", "annotation_capability_panel", "Grounding DINO 才负责找目标", "它根据英文文本提示生成候选框；SAM2 不会独立识别任意目标，而是从人工种子框分割和跟踪。"),
            GuideStep("annotation", "annotation_capability_panel", "按需使用 CLIP 与翻译", "CLIP 只按示例图筛选外观，本地翻译只生成英文提示词；两者都不是目标检测器。"),
            GuideStep("annotation", "annotation_capability_panel", "需要时手动深度验证", "深度验证在后台强制离线逐个加载模型并运行小样本推理，完成后立即释放显存。"),
        ),
        ("快速检测", "确认模型职责", "准备缺失文件", "离线深度验证", "开始自动标注"),
    ),
    GuideSpec(
        "review_anomalies", "SAM2 异常帧审核", "判断异常原因并选择本帧正确、修正或目标不可见。", "数据标注",
        ("异常帧", "漂移", "运动模糊", "出画", "没有框", "目标不可见"),
        (
            GuideStep("annotation", "annotation_review_actions", "先判断框是否真的错误", "球靠近镜头、运动模糊或出画造成面积变化，但框仍正确时，点击“本帧正确”。"),
            GuideStep("annotation", "annotation_canvas", "框漂移时修正本帧", "编辑成准确矩形后点击“修正本帧”，系统会保存修正种子并局部重新跟踪。"),
            GuideStep("annotation", "annotation_review_actions", "确认目标确实不可见", "点击“目标不可见”会安全排除该帧，不会把它导出为空标签负样本。"),
        ),
        ("检查异常框", "正确则确认", "漂移则修正", "不可见则安全排除", "异常归零后接受整段"),
    ),
    GuideSpec(
        "dataset_export", "安全导出与增量数据集", "避免假阴性，并在旧训练集基础上追加新数据。", "数据集",
        ("导出", "假阴性", "负样本", "追加图片", "合并训练集", "incremental dataset"),
        (
            GuideStep("annotation", "annotation_export", "只导出已确认标签", "未解决异常和已知含目标但跟踪不确定的图片不会进入训练集；目标不可见会安全排除。"),
            GuideStep("history", "history_expand_dataset", "从历史数据集继续扩充", "选择数据集后点击“扩充数据集”，可以追加并标注新图片，或合并另一个 data.yaml。"),
            GuideStep("history", "history_table", "基础数据集保持只读", "增量版本引用基础图片，类别发生变化时只复制和重写新增数据。"),
        ),
        ("确认轨迹", "检查导出摘要", "生成数据集", "从历史扩充", "选择训练起点"),
    ),
    GuideSpec(
        "training", "训练、轮数建议与续训", "准备官方权重，理解早停、续训和新数据微调。", "模型训练",
        ("训练中", "OOM", "轮数", "过拟合", "patience", "继续训练", "best.pt"),
        (
            GuideStep("training", "training_dataset", "先确认 data.yaml", "训练页会读取 train/val 数量并给出建议轮数；小数据集不要盲目设置很大 epoch。"),
            GuideStep("training", "training_model", "准备对应 YOLO 官方权重", "选择 YOLO 系列和规格。未准备时先下载或离线导入，不会错误下载其他系列模型。"),
            GuideStep("training", "training_start", "使用早停控制过拟合", "patience 会在验证指标长期不改善时停止训练，最终优先使用 best.pt。"),
            GuideStep("history", "history_continue_training", "区分两种继续训练", "同数据集续训按 best.pt 来源 epoch 计算新增轮数；新数据集微调只把 best.pt 当初始化权重。"),
        ),
        ("选择数据集", "准备权重", "采用轮数建议", "观察验证曲线", "续训或停止"),
    ),
    GuideSpec(
        "conversion", "best.pt 转换与部署", "把训练结果转换为 MaixCAM 或 MaixCAM2 可部署产物。", "模型转换",
        ("找不到 best.pt", "校准集", "MaixCAM", "MaixCAM2", "Docker", "cvimodel", "axmodel"),
        (
            GuideStep("training", "training_best_convert", "训练完成后直接使用 best.pt", "顶部结果条会显示当前运行的最佳模型，点击后只回填转换页，不会立即开始转换。"),
            GuideStep("convert", "conversion_model", "核对模型与 YOLO 类型", "解析 PT 后以模型结构校验 YOLO 类型，并恢复类别名称。"),
            GuideStep("convert", "conversion_calibration", "选择真实部署场景校准图", "INT8 校准图应接近相机实际背景、光照和目标尺度，不是训练图片越多越好。"),
            GuideStep("convert", "conversion_start", "确认设备后开始转换", "MaixCAM 输出 cvimodel，MaixCAM2 输出对应 axmodel；结果会自动写入历史记录。"),
        ),
        ("选择 best.pt", "核对设备和类型", "准备校准集", "转换前检查", "生成部署包"),
    ),
    GuideSpec(
        "storage_history", "历史记录与项目存储", "恢复成果、查看依赖并安全清理缓存。", "维护与恢复",
        ("历史", "关闭软件", "缓存", "磁盘空间", "C盘", "清理"),
        (
            GuideStep("history", "history_table", "从历史记录恢复工作", "成功的数据集、训练和转换成果会在任务完成时落盘，关闭 GUI 后仍可继续使用。"),
            GuideStep("settings", "cleanup_cache_btn", "只清理安全缓存", "缓存清理不会删除有效模型、当前数据集、训练权重或转换产物，也会保护组合数据集的来源。"),
            GuideStep("settings", "data_root_edit", "所有受管理输出留在所选数据目录", "模型、缓存、历史、训练和转换都存放在用户选择的非系统盘数据根，不继承开发者电脑路径。"),
        ),
        ("完成任务", "写入历史", "重启后恢复", "按需清理缓存"),
    ),
    GuideSpec(
        "troubleshooting", "常见问题排查", "按错误现象定位 GPU、模型下载、Docker 和日志问题。", "故障排查",
        ("OOM", "GPU", "CUDA", "下载失败", "Docker", "没有框", "训练中", "报错", "日志"),
        (
            GuideStep("logs", "log_text", "先保留完整错误", "查看失败前最后一个命令和错误摘要，不要只根据进度文字判断任务状态。"),
            GuideStep("settings", "python_executable_edit", "确认 Python 与 CUDA 环境", "训练和本地模型推理使用所选 Python。GPU 不可用或缺包时先执行环境检查。"),
            GuideStep("settings", "maixcam_backend_combo", "确认转换后端", "Windows PATH 缺少工具不代表 Docker 不可用；检查容器和项目内安全工作目录。"),
        ),
        ("查看日志", "搜索错误关键词", "检查环境或后端", "修复后重试"),
    ),
)
