#!/usr/bin/env python3
"""Compare results from multiple LLM benchmark experiments.

Reads per-model experiment CSVs and produces a side-by-side comparison
table with per-model accuracy scores.

Usage:
    # Compare two experiment results
    python scripts/compare_results.py \\
        --inputs experiments/run1-gpt-4o-mini.csv experiments/run2-gpt-4o.csv

    # Specify custom output file
    python scripts/compare_results.py \\
        --inputs experiments/run1-gpt-4o-mini.csv experiments/run2-gpt-4o.csv \\
        --output comparison.csv

    # Show all options
    python scripts/compare_results.py --help
"""

import argparse
import logging
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.comparison.aggregator import compare_experiments

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Paths to experiment CSV files to compare.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV path. Defaults to experiments/<timestamp>-comparison.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"),
        help="Directory for comparison output when --output is not given.",
    )
    args = parser.parse_args()

    # Validate input files exist
    for path in args.inputs:
        if not os.path.exists(path):
            print(f"Error: Input file not found: {path}")
            sys.exit(1)

    output_path = compare_experiments(
        input_paths=args.inputs,
        output_path=args.output,
        output_dir=args.output_dir,
    )
    print(f"Comparison saved to: {output_path}")


if __name__ == "__main__":
    main()
