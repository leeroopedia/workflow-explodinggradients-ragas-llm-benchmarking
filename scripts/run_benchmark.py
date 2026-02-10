#!/usr/bin/env python3
"""Run an LLM benchmark experiment for one or more models.

Usage:
    # Benchmark a single model
    python scripts/run_benchmark.py --model gpt-4o-mini

    # Benchmark multiple models in sequence
    python scripts/run_benchmark.py --model gpt-4o-mini --model gpt-4o

    # Specify a custom experiment name
    python scripts/run_benchmark.py --model gpt-4o-mini --name my_experiment

    # Use a different dataset
    python scripts/run_benchmark.py --model gpt-4o --data-dir data

    # Show all options
    python scripts/run_benchmark.py --help
"""

import argparse
import asyncio
import datetime
import logging
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset.loader import load_dataset
from src.experiment.runner import benchmark_experiment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


async def run_single_model(
    model: str,
    name: str | None,
    data_dir: str,
    output_dir: str,
) -> None:
    """Run the benchmark for a single model."""
    dataset = load_dataset(root_dir=data_dir)
    logger.info("Dataset loaded with %d samples", len(dataset))

    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    exp_name = name or model
    full_name = f"{run_id}-{exp_name}"

    os.makedirs(output_dir, exist_ok=True)

    logger.info("Running benchmark for model=%s (experiment=%s)", model, full_name)
    results = await benchmark_experiment.arun(
        dataset,
        name=full_name,
        model_name=model,
    )

    correct = sum(1 for r in results if r.get("score") == "correct")
    total = max(1, len(results))
    accuracy = correct / total

    logger.info("%s: %d/%d correct (%.2f%% accuracy)", model, correct, total, accuracy * 100)
    print(f"\nResults: {model} accuracy = {accuracy:.2%} ({correct}/{total})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        action="append",
        required=True,
        help="Model name(s) to benchmark. Can be specified multiple times.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Custom experiment name (only for single-model runs).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"),
        help="Directory containing the benchmark CSV dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"),
        help="Directory for experiment result CSVs.",
    )
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable is not set.")
        print("  export OPENAI_API_KEY=your_key_here")
        sys.exit(1)

    for model in args.model:
        asyncio.run(
            run_single_model(
                model=model,
                name=args.name if len(args.model) == 1 else None,
                data_dir=args.data_dir,
                output_dir=args.output_dir,
            )
        )


if __name__ == "__main__":
    main()
