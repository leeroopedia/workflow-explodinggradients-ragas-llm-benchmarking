"""Tests for the discount accuracy metric."""

import json

from src.metrics.accuracy import discount_accuracy


def test_correct_discount():
    """Metric scores 'correct' when prediction matches expected."""
    prediction = json.dumps({"discount_percentage": 15, "reason": "Senior"})
    result = discount_accuracy.score(prediction=prediction, expected_discount="15")
    assert result.value == "correct"


def test_incorrect_discount():
    """Metric scores 'incorrect' when prediction does not match."""
    prediction = json.dumps({"discount_percentage": 10, "reason": "Wrong"})
    result = discount_accuracy.score(prediction=prediction, expected_discount="15")
    assert result.value == "incorrect"


def test_invalid_json():
    """Metric scores 'incorrect' when prediction is not valid JSON."""
    result = discount_accuracy.score(prediction="not json", expected_discount="15")
    assert result.value == "incorrect"
    assert "JSON" in result.reason


def test_zero_discount():
    """Metric handles zero discount correctly."""
    prediction = json.dumps({"discount_percentage": 0, "reason": "No rules apply"})
    result = discount_accuracy.score(prediction=prediction, expected_discount="0")
    assert result.value == "correct"
