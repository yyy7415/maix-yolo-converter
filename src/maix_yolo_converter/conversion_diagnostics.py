from __future__ import annotations

import re
from dataclasses import dataclass, field


_RESULT_RE = re.compile(r"^\[(?P<name>.+?)\]\s+.+?\[(?P<result>PASSED|FAILED)\]\s*$")
_COUNT_RE = re.compile(r"^\s*(?P<count>\d+)\s+(?P<kind>compared|passed|failed)\s*$")
_METRIC_RE = re.compile(r"^\s*(?P<name>cosine_similarity|euclidean_similarity)\s*=\s*(?P<value>[-+0-9.eE]+)")


@dataclass(frozen=True)
class TransformValidationDiagnostic:
    failed_nodes: list[str] = field(default_factory=list)
    passed_nodes: list[str] = field(default_factory=list)
    compared_count: int | None = None
    passed_count: int | None = None
    failed_count: int | None = None
    failed_cosine_similarity: float | None = None
    failed_euclidean_similarity: float | None = None
    expected_sigmoid_key: str = ""
    selected_output_keys: list[str] = field(default_factory=list)
    selected_outputs_passed: bool = False
    can_exclude_sigmoid: bool = False


def parse_transform_validation(
    output: str,
    expected_sigmoid_key: str = "",
    selected_output_keys: list[str] | None = None,
) -> TransformValidationDiagnostic:
    failed: list[str] = []
    passed: list[str] = []
    counts: dict[str, int] = {}
    metrics: dict[str, float] = {}
    current_failed = False

    for raw in output.splitlines():
        line = raw.strip("\r\n")
        result = _RESULT_RE.match(line)
        if result:
            name = result.group("name").strip()
            current_failed = result.group("result") == "FAILED"
            (failed if current_failed else passed).append(name)
            continue
        count = _COUNT_RE.match(line)
        if count:
            counts[count.group("kind")] = int(count.group("count"))
            continue
        metric = _METRIC_RE.match(line)
        if metric and current_failed:
            metrics[metric.group("name")] = float(metric.group("value"))

    selected = selected_output_keys or []
    selected_passed = bool(selected) and all(key in passed for key in selected)
    single_expected_failure = (
        bool(expected_sigmoid_key)
        and failed == [expected_sigmoid_key]
        and counts.get("failed", len(failed)) == 1
    )
    return TransformValidationDiagnostic(
        failed_nodes=failed,
        passed_nodes=passed,
        compared_count=counts.get("compared"),
        passed_count=counts.get("passed"),
        failed_count=counts.get("failed"),
        failed_cosine_similarity=metrics.get("cosine_similarity"),
        failed_euclidean_similarity=metrics.get("euclidean_similarity"),
        expected_sigmoid_key=expected_sigmoid_key,
        selected_output_keys=selected,
        selected_outputs_passed=selected_passed,
        can_exclude_sigmoid=single_expected_failure and selected_passed,
    )
