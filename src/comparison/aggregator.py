"""Aggregation and comparison of benchmark results across multiple models.

Reads per-model experiment CSVs and merges them into a single comparison
table aligned by sample ID.
"""

import datetime
import logging
import os
from pathlib import Path
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def compare_experiments(
    input_paths: List[str],
    output_path: Optional[str] = None,
    output_dir: str = "experiments",
) -> str:
    """Compare results from multiple model experiments.

    Reads experiment CSV files, aligns rows by the ``id`` column, and
    produces a combined CSV with per-model response, score, and reason
    columns side-by-side.

    Args:
        input_paths: List of paths to experiment CSV files (one per model).
            Each must contain ``id``, ``model``, ``response``, ``score``,
            and ``score_reason`` columns.
        output_path: Optional explicit output path. If ``None``, a
            timestamped file is created in ``output_dir``.
        output_dir: Directory for output files when ``output_path`` is
            not provided.

    Returns:
        The path to the generated comparison CSV.

    Raises:
        ValueError: If fewer than two input files are provided, or if
            required columns are missing.
    """
    if not input_paths or len(input_paths) < 2:
        raise ValueError("At least two input CSV files are required for comparison")

    dataframes: List[pd.DataFrame] = []
    experiment_names: List[str] = []

    for path in input_paths:
        df = pd.read_csv(path)
        if "model" not in df.columns:
            raise ValueError(f"Missing 'model' column in {path}")
        exp_name = str(df["model"].iloc[0])
        experiment_names.append(exp_name)
        dataframes.append(df)
        logger.info("Loaded %d rows from %s (model=%s)", len(df), path, exp_name)

    # Validate alignment columns
    if not all("id" in df.columns for df in dataframes):
        raise ValueError(
            "All input CSVs must contain an 'id' column for row alignment."
        )

    # Check for duplicate IDs
    for idx, df in enumerate(dataframes):
        keys = df["id"].astype(str)
        if keys.duplicated().any():
            dupes = keys[keys.duplicated()].head(3).tolist()
            raise ValueError(
                f"Input {input_paths[idx]} contains duplicate id values: {dupes}"
            )

    # Validate ID sets match
    base_keys = set(dataframes[0]["id"].astype(str))
    for i, df in enumerate(dataframes[1:], start=1):
        other_keys = set(df["id"].astype(str))
        if other_keys != base_keys:
            raise ValueError(
                f"ID sets differ between file 0 and file {i}. "
                f"Ensure all experiments used the same dataset."
            )

    # Build combined dataframe
    canonical_cols = ["customer_profile", "description", "expected_discount"]
    base_df = dataframes[0]
    missing = [c for c in canonical_cols if c not in base_df.columns]
    if missing:
        raise ValueError(f"First CSV missing required columns: {missing}")

    base_ids = base_df["id"].astype(str)
    combined = base_df[["id"] + canonical_cols].copy()

    for df, exp_name in zip(dataframes, experiment_names):
        df = df.copy()
        df["id"] = df["id"].astype(str)
        df = df.set_index("id")
        for col in ["response", "score", "score_reason"]:
            if col not in df.columns:
                raise ValueError(f"Column '{col}' not found in experiment for {exp_name}")
            combined[f"{exp_name}_{col}"] = base_ids.map(df[col])

    # Determine output path
    os.makedirs(output_dir, exist_ok=True)
    if output_path is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        output_path = os.path.join(output_dir, f"{timestamp}-comparison.csv")
    elif not os.path.isabs(output_path):
        output_path = os.path.join(output_dir, output_path)

    combined = combined.sort_values(by="id").reset_index(drop=True)
    combined.to_csv(output_path, index=False)
    logger.info("Comparison saved to %s", output_path)

    # Print accuracy summary
    print("\n--- Accuracy Summary ---")
    for df, exp_name in zip(dataframes, experiment_names):
        try:
            accuracy = (df["score"] == "correct").mean()
            print(f"  {exp_name}: {accuracy:.2%}")
        except Exception:
            print(f"  {exp_name}: (could not compute accuracy)")
    print()

    return output_path
