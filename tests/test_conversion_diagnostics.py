from maix_yolo_converter.conversion_diagnostics import parse_transform_validation


SIGMOID = "/model.22/Sigmoid_output_0_Sigmoid"
OUTPUTS = [
    "/model.22/Concat_1_output_0_Concat",
    "/model.22/Concat_2_output_0_Concat",
    "output0_Concat",
]


def validation_log(extra_failure: str = "") -> str:
    return f"""
[{OUTPUTS[0]}] CLOSE [PASSED]
[{SIGMOID}] NOT_SIMLIAR [FAILED]
    cosine_similarity = 0.995499
    euclidean_similarity = 0.904496
[{OUTPUTS[1]}] CLOSE [PASSED]
[{OUTPUTS[2]}] SIMILAR [PASSED]
{extra_failure}
184 compared
183 passed
1 failed
"""


def test_single_sigmoid_failure_with_all_outputs_passed_can_be_excluded():
    result = parse_transform_validation(validation_log(), SIGMOID, OUTPUTS)

    assert result.failed_nodes == [SIGMOID]
    assert result.failed_cosine_similarity == 0.995499
    assert result.failed_euclidean_similarity == 0.904496
    assert result.selected_outputs_passed
    assert result.can_exclude_sigmoid


def test_multiple_failures_cannot_be_excluded():
    text = validation_log("[other_node] NOT_SIMLIAR [FAILED]").replace("1 failed", "2 failed")
    result = parse_transform_validation(text, SIGMOID, OUTPUTS)

    assert not result.can_exclude_sigmoid


def test_failed_selected_output_cannot_be_excluded():
    text = validation_log().replace(f"[{OUTPUTS[2]}] SIMILAR [PASSED]", f"[{OUTPUTS[2]}] NOT_SIMLIAR [FAILED]").replace("1 failed", "2 failed")
    result = parse_transform_validation(text, SIGMOID, OUTPUTS)

    assert not result.selected_outputs_passed
    assert not result.can_exclude_sigmoid
