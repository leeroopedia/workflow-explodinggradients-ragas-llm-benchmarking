# LLM Benchmarking with Ragas

> Systematically benchmark and compare multiple LLM models on domain-specific tasks using the Ragas experiment framework.

## Overview

### What is this?

A workflow for running standardized benchmarks across different LLM models and comparing their performance side-by-side. It uses the [Ragas](https://github.com/explodinggradients/ragas) evaluation toolkit to manage datasets, define metrics, run experiments, and aggregate results.

### Why use this?

Choosing the right LLM for a production task requires objective comparison. Running manual tests is error-prone and hard to reproduce. This workflow provides a structured, repeatable process: same dataset, same metrics, same conditions for every model. You get accuracy numbers, per-sample breakdowns, and comparison tables that make model selection data-driven rather than anecdotal.

### When to use this?

Use this workflow when you need to:

- Compare multiple LLM providers (OpenAI, Anthropic, etc.) on a specific task
- Evaluate a new model version against your current production model
- Assess cost-performance tradeoffs between cheaper and premium models
- Document model selection decisions with reproducible evidence

**Example use cases:**

- Benchmarking GPT-4o vs GPT-4o-mini on structured data extraction
- Comparing model accuracy on domain-specific reasoning (e.g., discount calculations)
- Regression testing when upgrading to a new model version

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (or compatible provider)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-explodinggradients-ragas-llm-benchmarking.git
cd workflow-explodinggradients-ragas-llm-benchmarking
pip install -r requirements.txt
```

### Set your API key

```bash
export OPENAI_API_KEY=your_key_here
# or copy .env.example to .env and fill in the key
```

### Basic Usage

```bash
# Benchmark a single model
python scripts/run_benchmark.py --model gpt-4o-mini

# Benchmark multiple models
python scripts/run_benchmark.py --model gpt-4o-mini --model gpt-4o

# Compare results from two experiments
python scripts/compare_results.py \
    --inputs experiments/<run1>.csv experiments/<run2>.csv
```

---

## Project Structure

```
workflow-explodinggradients-ragas-llm-benchmarking/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── config/
│   └── default.yaml            # Benchmark configuration (models, metrics, paths)
├── data/
│   └── discount_benchmark.csv  # Sample benchmark dataset (10 test cases)
├── src/
│   ├── __init__.py
│   ├── dataset/
│   │   ├── __init__.py
│   │   └── loader.py           # Dataset loading via Ragas Dataset class
│   ├── metrics/
│   │   ├── __init__.py
│   │   └── accuracy.py         # Discount accuracy metric (@discrete_metric)
│   ├── experiment/
│   │   ├── __init__.py
│   │   ├── prompt.py           # System prompt and LLM interaction
│   │   └── runner.py           # @experiment-decorated benchmark function
│   └── comparison/
│       ├── __init__.py
│       └── aggregator.py       # Multi-model result aggregation
├── scripts/
│   ├── run_benchmark.py        # Entry point: run benchmarks
│   ├── compare_results.py      # Entry point: compare experiment results
│   └── version_experiment.py   # Entry point: git-version an experiment
└── tests/
    ├── __init__.py
    └── test_metrics.py         # Unit tests for the accuracy metric
```

**Why this structure?** This is an evaluation/benchmarking workflow, so the code is organized by responsibility: dataset loading, metric definition, experiment execution, and result comparison. Each concern is isolated in its own module, making it straightforward to swap in different datasets, metrics, or prompts without touching unrelated code.

---

## Configuration

The `config/default.yaml` file controls benchmark parameters:

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `models` | List of model identifiers to benchmark | `["gpt-4o-mini", "gpt-4o", "gpt-4.1-nano-2025-04-14"]` |
| `dataset.name` | Name of the CSV dataset file (without extension) | `"discount_benchmark"` |
| `dataset.backend` | Ragas storage backend | `"local/csv"` |
| `prompt.default_model` | Default model when `--model` is not specified | `"gpt-4o-mini"` |
| `metrics.discount_accuracy.allowed_values` | Valid metric output categories | `["correct", "incorrect"]` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare the Benchmark Dataset

The included dataset (`data/discount_benchmark.csv`) contains 10 customer profiles with expected discount calculations. Each row has:

- `id` - Unique identifier for alignment across experiments
- `customer_profile` - Natural language customer description
- `expected_discount` - Ground-truth discount percentage
- `description` - Short label for the test case

To use your own dataset, create a CSV with the same column structure in the `data/` directory.

#### 2. Run Per-Model Experiments

```bash
# Single model
python scripts/run_benchmark.py --model gpt-4o-mini

# Multiple models in sequence
python scripts/run_benchmark.py --model gpt-4o-mini --model gpt-4o

# Custom experiment name
python scripts/run_benchmark.py --model gpt-4o --name production_candidate
```

Each run creates a CSV file in `experiments/` with per-sample results including the model response, predicted discount, score, and reasoning.

#### 3. Compare Results

```bash
python scripts/compare_results.py \
    --inputs experiments/20250101-120000-gpt-4o-mini.csv \
             experiments/20250101-120500-gpt-4o.csv
```

This produces a combined CSV with side-by-side columns and prints an accuracy summary:

```
--- Accuracy Summary ---
  gpt-4o-mini: 80.00%
  gpt-4o: 90.00%
```

#### 4. Version the Results

```bash
python scripts/version_experiment.py --name benchmark-gpt4o-final
```

This creates a git commit and branch (`ragas/benchmark-gpt4o-final`) to snapshot the benchmark state.

### Advanced Options

```bash
# Custom data directory
python scripts/run_benchmark.py --model gpt-4o --data-dir /path/to/data

# Custom output directory
python scripts/run_benchmark.py --model gpt-4o --output-dir /path/to/results

# Custom comparison output file
python scripts/compare_results.py --inputs a.csv b.csv --output my_comparison.csv
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Adapting for Your Task

To benchmark a different task:

1. **Replace the dataset** in `data/` with your task-specific test cases
2. **Update the prompt** in `src/experiment/prompt.py` with your task instructions
3. **Update the metric** in `src/metrics/accuracy.py` to match your scoring logic
4. **Update field names** in `src/comparison/aggregator.py` if your columns differ

---

## References

- [Ragas Documentation](https://docs.ragas.io)
- [Ragas GitHub Repository](https://github.com/explodinggradients/ragas)
- [Benchmark LLM Guide](https://docs.ragas.io/en/latest/howtos/applications/benchmark_llm)

---

## License

MIT
