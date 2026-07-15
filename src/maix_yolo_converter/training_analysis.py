from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean, pstdev

import yaml


@dataclass(frozen=True)
class TrainingMetrics:
    source: Path
    epochs: list[float]
    series: dict[str, list[float]]
    raw_columns: list[str] = field(default_factory=list)

    @property
    def epoch_count(self) -> int:
        return len(self.epochs)


@dataclass(frozen=True)
class MetricSummary:
    best_epoch: int | None
    best_map5095: float | None
    final_precision: float | None
    final_recall: float | None
    final_map50: float | None
    final_map5095: float | None


@dataclass(frozen=True)
class DiagnosticFinding:
    code: str
    severity: str
    title: str
    evidence: str
    impact: str
    suggestion: str
    confidence: str


@dataclass(frozen=True)
class TrainingAnalysis:
    summary: MetricSummary
    findings: list[DiagnosticFinding]
    disclaimer: str = "基于训练曲线的规则性提示，不能替代独立测试集评估。"

    def write_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass(frozen=True)
class EpochRecommendation:
    minimum: int
    recommended: int
    maximum: int
    patience: int
    action: str
    rationale: str
    confidence: str = "中"


@dataclass(frozen=True)
class TrainingRunSnapshot:
    run_dir: Path
    metrics: TrainingMetrics | None
    analysis: TrainingAnalysis | None
    images: list[Path]
    recommendation: EpochRecommendation | None = None


ALIASES: dict[str, tuple[str, ...]] = {
    "train_box_loss": ("train/box_loss", "train/box_loss(B)", "train_box_loss"),
    "train_cls_loss": ("train/cls_loss", "train/cls_loss(B)", "train_cls_loss"),
    "train_dfl_loss": ("train/dfl_loss", "train/dfl_loss(B)", "train_dfl_loss"),
    "train_obj_loss": ("train/obj_loss", "train_obj_loss"),
    "val_box_loss": ("val/box_loss", "val/box_loss(B)", "val_box_loss"),
    "val_cls_loss": ("val/cls_loss", "val/cls_loss(B)", "val_cls_loss"),
    "val_dfl_loss": ("val/dfl_loss", "val/dfl_loss(B)", "val_dfl_loss"),
    "val_obj_loss": ("val/obj_loss", "val_obj_loss"),
    "precision": ("metrics/precision(B)", "metrics/precision", "metrics/precision_b", "precision"),
    "recall": ("metrics/recall(B)", "metrics/recall", "metrics/recall_b", "recall"),
    "map50": ("metrics/mAP50(B)", "metrics/mAP_0.5", "metrics/map50", "map50"),
    "map5095": ("metrics/mAP50-95(B)", "metrics/mAP_0.5:0.95", "metrics/map50-95", "map50-95"),
    "learning_rate": ("lr/pg0", "x/lr0", "learning_rate"),
    "time": ("time",),
}


def _clean_column(value: str) -> str:
    return value.strip().replace(" ", "")


def _float(value: str | None) -> float:
    try:
        return float(value or "nan")
    except (TypeError, ValueError):
        return math.nan


class TrainingMetricsReader:
    def read(self, path: str | Path) -> TrainingMetrics:
        csv_path = Path(path)
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            raw_columns = list(reader.fieldnames or [])
            rows = list(reader)
        if not raw_columns or not rows:
            return TrainingMetrics(csv_path, [], {}, raw_columns)
        lookup = {_clean_column(column).lower(): column for column in raw_columns}
        epoch_column = lookup.get("epoch", raw_columns[0])
        epochs = [_float(row.get(epoch_column)) for row in rows]
        series: dict[str, list[float]] = {}
        for canonical, aliases in ALIASES.items():
            original = next((lookup.get(alias.lower()) for alias in aliases if lookup.get(alias.lower())), None)
            if original:
                series[canonical] = [_float(row.get(original)) for row in rows]
        return TrainingMetrics(csv_path, epochs, series, raw_columns)


def _finite(values: list[float]) -> list[float]:
    return [value for value in values if math.isfinite(value)]


def _last(values: list[float] | None) -> float | None:
    clean = _finite(values or [])
    return clean[-1] if clean else None


def _sum_series(metrics: TrainingMetrics, prefix: str) -> list[float]:
    candidates = [values for key, values in metrics.series.items() if key.startswith(prefix) and key.endswith("_loss")]
    if not candidates:
        return []
    length = min(len(values) for values in candidates)
    result: list[float] = []
    for index in range(length):
        values = [series[index] for series in candidates]
        result.append(sum(values) if all(math.isfinite(value) for value in values) else math.nan)
    return result


def _relative_change(values: list[float], window: int) -> float | None:
    clean = _finite(values[-window:])
    if len(clean) < 2 or abs(clean[0]) < 1e-12:
        return None
    return (clean[-1] - clean[0]) / abs(clean[0])


def initial_epoch_recommendation(train_images: int) -> EpochRecommendation:
    if train_images <= 200:
        return EpochRecommendation(20, 30, 60, 8, "initial", f"训练集约 {train_images} 张，属于小数据集", "中")
    if train_images <= 1000:
        return EpochRecommendation(30, 60, 100, 12, "initial", f"训练集约 {train_images} 张", "中")
    return EpochRecommendation(50, 100, 150, 20, "initial", f"训练集约 {train_images} 张", "中")


def recommend_epochs(metrics: TrainingMetrics | None, train_images: int) -> EpochRecommendation:
    base = initial_epoch_recommendation(train_images)
    if not metrics or not metrics.epoch_count:
        return base
    analysis = TrainingAnalyzer().analyze(metrics)
    current = metrics.epoch_count
    best = analysis.summary.best_epoch or current
    codes = {item.code for item in analysis.findings}
    if current < 10:
        return EpochRecommendation(max(10, current + 1), max(20, current + 10), min(base.maximum, 30), 6, "extend", "有效曲线少于 10 轮，暂不足以判断收敛趋势", "高")
    if "overfit" in codes:
        return EpochRecommendation(best, best, current, 5, "stop", f"验证曲线已出现过拟合迹象，优先使用第 {best} 轮的 best.pt", "高")
    if "plateau" in codes:
        return EpochRecommendation(best, max(best, current), min(base.maximum, current + 5), 5, "plateau", "验证指标进入平台期，仅建议少量追加或停止", "中")
    tail = max(2, min(5, current // 4))
    recent_best = best >= current - tail + 1
    if recent_best:
        return EpochRecommendation(current + 5, min(base.maximum, current + 10), min(base.maximum, current + 15), base.patience, "extend", f"最佳指标仍出现在末段第 {best} 轮，可小幅增加轮数", "中")
    return EpochRecommendation(current, min(base.maximum, current + 5), min(base.maximum, current + 10), base.patience, "observe", f"最佳指标位于第 {best} 轮，建议谨慎增加", "中")


def count_training_images(data_yaml: Path) -> int:
    try:
        data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
        root = Path(data.get("path") or data_yaml.parent)
        if not root.is_absolute(): root = (data_yaml.parent / root).resolve()
        train = data.get("train")
        paths = train if isinstance(train, list) else [train]
        count = 0
        for value in paths:
            if not value: continue
            path = Path(value); path = path if path.is_absolute() else root / path
            if path.is_dir(): count += sum(1 for item in path.rglob("*") if item.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
            elif path.is_file() and path.suffix.lower() == ".txt": count += sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        return count
    except (OSError, ValueError, TypeError):
        return 0


class TrainingAnalyzer:
    def analyze(self, metrics: TrainingMetrics) -> TrainingAnalysis:
        map_values = metrics.series.get("map5095", [])
        finite_maps = [(index, value) for index, value in enumerate(map_values) if math.isfinite(value)]
        best_index, best_map = max(finite_maps, key=lambda item: item[1]) if finite_maps else (None, None)
        best_epoch = int(metrics.epochs[best_index]) if best_index is not None and best_index < len(metrics.epochs) and math.isfinite(metrics.epochs[best_index]) else None
        summary = MetricSummary(
            best_epoch, best_map, _last(metrics.series.get("precision")), _last(metrics.series.get("recall")),
            _last(metrics.series.get("map50")), _last(map_values),
        )
        findings: list[DiagnosticFinding] = []
        if metrics.epoch_count < 10:
            findings.append(DiagnosticFinding("insufficient", "info", "数据不足以判断趋势", f"当前只有 {metrics.epoch_count} 个有效 epoch", "暂不判断过拟合或收敛", "至少训练 10 个 epoch 后再观察趋势", "高"))
            return TrainingAnalysis(summary, findings)

        window = max(5, min(20, metrics.epoch_count // 4))
        train_change = _relative_change(_sum_series(metrics, "train_"), window)
        val_change = _relative_change(_sum_series(metrics, "val_"), window)
        map_drop = (best_map - summary.final_map5095) if best_map is not None and summary.final_map5095 is not None else None
        loss_diverges = train_change is not None and val_change is not None and train_change < 0 and val_change > 0.05
        metric_drops = map_drop is not None and map_drop > 0.02
        if loss_diverges and metric_drops:
            findings.append(DiagnosticFinding("overfit", "high", "过拟合风险较高", f"末段训练 loss 下降 {abs(train_change):.1%}，验证 loss 上升 {val_change:.1%}，mAP50-95 较最佳下降 {map_drop:.3f}", "继续训练可能降低泛化能力", "优先使用 best.pt，并增加数据或增强正则化/早停", "高"))
        elif loss_diverges or metric_drops:
            findings.append(DiagnosticFinding("overfit", "medium", "存在过拟合迹象", "末段 loss 分叉或验证指标从最佳点回落", "泛化能力可能开始下降", "对比 best.pt 与 last.pt，并检查验证集代表性", "中"))

        if finite_maps:
            plateau_window = max(10, int(metrics.epoch_count * 0.2))
            recent = _finite(map_values[-plateau_window:])
            if len(recent) >= 2 and max(recent) - min(recent) <= 0.005:
                findings.append(DiagnosticFinding("plateau", "medium", "训练进入平台期", f"最近 {len(recent)} 个 epoch 的 mAP50-95 改善不超过 0.005", "继续增加轮数的收益可能有限", "考虑早停、调整学习率或提高数据质量", "中"))
            tail = _finite(map_values[-window:])
            if len(tail) >= 3 and pstdev(tail) > 0.03:
                findings.append(DiagnosticFinding("unstable", "high", "验证指标波动较大", f"末段 mAP50-95 标准差为 {pstdev(tail):.3f}", "训练结果对 epoch 较敏感", "检查学习率、batch、数据质量与类别不平衡", "中"))
        if any(not math.isfinite(value) for values in metrics.series.values() for value in values):
            findings.append(DiagnosticFinding("nonfinite", "high", "指标包含 NaN/Inf", "CSV 中存在非有限数值", "可能存在数值不稳定或损坏行", "检查日志、学习率和输入标注", "高"))

        recall = summary.final_recall
        if recall is not None:
            if recall >= 0.85:
                level, title, suggestion = "good", "召回率表现较强", "继续结合 Precision 和独立测试集确认误检水平"
            elif recall >= 0.65:
                level, title, suggestion = "info", "召回率处于中等水平", "重点查看漏检类别和小目标样本"
            else:
                level, title, suggestion = "medium", "召回率偏低", "增加漏检类别样本并检查标注、置信度和类别不平衡"
            findings.append(DiagnosticFinding("recall", level, title, f"最终 Recall={recall:.3f}，Precision={summary.final_precision if summary.final_precision is not None else float('nan'):.3f}", "Recall 反映漏检控制能力", suggestion, "高"))

        if summary.final_map50 is not None and summary.final_map5095 is not None:
            gap = summary.final_map50 - summary.final_map5095
            if gap > 0.20:
                findings.append(DiagnosticFinding("box_quality", "medium", "高 IoU 定位能力可能偏弱", f"mAP50 与 mAP50-95 差距为 {gap:.3f}", "模型能检出目标，但边框贴合度可能不足", "检查框标注质量、输入尺寸和 box loss 趋势", "中"))
        if not findings:
            findings.append(DiagnosticFinding("healthy", "good", "未发现明显训练风险", "主要指标与 loss 未触发风险阈值", "当前曲线整体稳定", "仍需使用独立测试集验证", "中"))
        return TrainingAnalysis(summary, findings)


IMAGE_PATTERNS = ("results.png", "confusion_matrix*.png", "F1_curve.png", "PR_curve.png", "P_curve.png", "R_curve.png", "labels*.jpg", "labels*.png", "train_batch*.jpg", "val_batch*.jpg")


def collect_training_images(run_dir: Path) -> list[Path]:
    images: list[Path] = []
    for pattern in IMAGE_PATTERNS:
        images.extend(run_dir.glob(pattern))
    return sorted(set(images), key=lambda path: (path.name.lower(), str(path)))


def snapshot_training_run(run_dir: Path) -> TrainingRunSnapshot:
    csv_path = run_dir / "results.csv"
    metrics = TrainingMetricsReader().read(csv_path) if csv_path.exists() else None
    analysis = TrainingAnalyzer().analyze(metrics) if metrics else None
    train_images = 0
    args_path = run_dir / "args.yaml"
    if args_path.is_file():
        try:
            args = yaml.safe_load(args_path.read_text(encoding="utf-8")) or {}
            if args.get("data"): train_images = count_training_images(Path(args["data"]))
        except (OSError, ValueError, TypeError): pass
    return TrainingRunSnapshot(run_dir, metrics, analysis, collect_training_images(run_dir), recommend_epochs(metrics, train_images))
