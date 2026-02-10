"""Experiment runner for per-model LLM benchmarking.

Uses the Ragas @experiment decorator to run asynchronous evaluations
across a dataset, collecting results with metrics for each model.
"""

import json
import logging

from ragas import experiment

from src.experiment.prompt import run_prompt
from src.metrics.accuracy import discount_accuracy

logger = logging.getLogger(__name__)


@experiment()
async def benchmark_experiment(row: dict, model_name: str) -> dict:
    """Run a single benchmark evaluation for one dataset row.

    Sends the customer profile to the specified model, scores the response
    using the discount accuracy metric, and returns all relevant fields.

    Args:
        row: A dataset row dict with keys ``customer_profile``,
            ``expected_discount``, ``description``, ``id``.
        model_name: The OpenAI model identifier to benchmark.

    Returns:
        A dict containing the original row fields plus ``model``,
        ``response``, ``predicted_discount``, ``score``, and
        ``score_reason``.
    """
    response = await run_prompt(row["customer_profile"], model=model_name)

    try:
        parsed_json = json.loads(response)
        predicted_discount = parsed_json.get("discount_percentage")
    except Exception:
        predicted_discount = None

    score = discount_accuracy.score(
        prediction=response,
        expected_discount=row["expected_discount"],
    )

    return {
        **row,
        "model": model_name,
        "response": response,
        "predicted_discount": predicted_discount,
        "score": score.value,
        "score_reason": score.reason,
    }
