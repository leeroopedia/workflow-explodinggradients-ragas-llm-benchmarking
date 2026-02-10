"""Discount accuracy metric for benchmarking LLM responses.

Uses the Ragas @discrete_metric decorator to define a pass/fail metric
that compares predicted discount percentages against expected values.
"""

import json
import logging

from ragas.metrics.discrete import discrete_metric
from ragas.metrics.result import MetricResult

logger = logging.getLogger(__name__)


@discrete_metric(name="discount_accuracy", allowed_values=["correct", "incorrect"])
def discount_accuracy(prediction: str, expected_discount) -> MetricResult:
    """Check whether the LLM's predicted discount matches the expected value.

    Parses the model's JSON response and compares the ``discount_percentage``
    field against the ground-truth value.

    Args:
        prediction: Raw JSON string from the model containing
            ``discount_percentage``.
        expected_discount: The expected discount percentage (int or str).

    Returns:
        A ``MetricResult`` with value ``"correct"`` or ``"incorrect"``
        and a reason explaining the comparison.
    """
    try:
        parsed_json = json.loads(prediction)
    except (json.JSONDecodeError, TypeError) as exc:
        return MetricResult(
            value="incorrect",
            reason=f"Failed to parse model response as JSON: {exc}",
        )

    predicted_discount = parsed_json.get("discount_percentage")
    expected_discount_int = int(expected_discount)

    if predicted_discount == expected_discount_int:
        return MetricResult(
            value="correct",
            reason=f"Correctly calculated discount={expected_discount_int}%",
        )
    else:
        return MetricResult(
            value="incorrect",
            reason=(
                f"Expected discount={expected_discount_int}%; "
                f"Got discount={predicted_discount}%"
            ),
        )
