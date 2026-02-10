"""Dataset loading and preparation for LLM benchmarking.

Loads benchmark datasets from CSV files using the Ragas Dataset class.
Each row contains a test case with input data and expected outputs.
"""

import logging
import os
from pathlib import Path
from typing import Optional

from ragas.dataset import Dataset

logger = logging.getLogger(__name__)


def load_dataset(
    name: str = "discount_benchmark",
    backend: str = "local/csv",
    root_dir: Optional[str] = None,
) -> Dataset:
    """Load a benchmark dataset from a CSV file.

    Uses the Ragas Dataset class to load data with backend persistence.
    The dataset is expected to have columns: id, customer_profile,
    expected_discount, description.

    Args:
        name: Name of the dataset (maps to ``{name}.csv`` in root_dir).
        backend: Storage backend identifier (default: ``"local/csv"``).
        root_dir: Directory containing the dataset file. Defaults to the
            ``data/`` directory relative to the project root.

    Returns:
        A Ragas ``Dataset`` instance ready for iteration by experiments.

    Raises:
        FileNotFoundError: If the dataset CSV file does not exist.

    Example:
        >>> dataset = load_dataset()
        >>> print(f"Loaded {len(dataset)} samples")
    """
    if root_dir is None:
        root_dir = str(Path(__file__).resolve().parent.parent.parent / "data")

    csv_path = os.path.join(root_dir, f"{name}.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset file not found: {csv_path}\n"
            f"Make sure the CSV file exists in the data/ directory."
        )

    logger.info("Loading dataset '%s' from %s", name, root_dir)
    dataset = Dataset.load(name=name, backend=backend, root_dir=root_dir)
    logger.info("Loaded %d samples", len(dataset))
    return dataset
