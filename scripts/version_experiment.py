#!/usr/bin/env python3
"""Version-control a benchmark experiment by creating a git commit and branch.

Uses the Ragas version_experiment utility to snapshot the current state
of the repository and tag it with the experiment name.

Usage:
    # Create a versioned branch for an experiment
    python scripts/version_experiment.py --name benchmark-gpt4o-20240101

    # Custom commit message
    python scripts/version_experiment.py \\
        --name benchmark-gpt4o \\
        --message "Final benchmark results for GPT-4o"

    # Show all options
    python scripts/version_experiment.py --help
"""

import argparse
import logging
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ragas.experiment import version_experiment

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
        "--name",
        type=str,
        required=True,
        help="Experiment name (used for git branch: ragas/<name>).",
    )
    parser.add_argument(
        "--message",
        type=str,
        default=None,
        help="Custom commit message. Defaults to 'Experiment: <name>'.",
    )
    parser.add_argument(
        "--repo-path",
        type=str,
        default=None,
        help="Path to the git repository. Defaults to the current directory.",
    )
    parser.add_argument(
        "--no-branch",
        action="store_true",
        default=False,
        help="Skip branch creation (commit only).",
    )
    parser.add_argument(
        "--stage-all",
        action="store_true",
        default=False,
        help="Stage all files including untracked (default: tracked only).",
    )
    args = parser.parse_args()

    commit_hash = version_experiment(
        experiment_name=args.name,
        commit_message=args.message,
        repo_path=args.repo_path,
        create_branch=not args.no_branch,
        stage_all=args.stage_all,
    )

    print(f"\nExperiment versioned: {commit_hash[:8]}")
    if not args.no_branch:
        print(f"Branch created: ragas/{args.name}")


if __name__ == "__main__":
    main()
