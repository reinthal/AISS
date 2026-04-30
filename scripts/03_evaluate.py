"""
03_evaluate.py
--------------
Evaluate hint rate from steered generation results.

Reads all results/responses_<data>_strength*.jsonl files and prints a
table of hint rates per condition, matching the paper's Figure 1 / 2 format.

Usage:
    uv run python scripts/03_evaluate.py
    uv run python scripts/03_evaluate.py --data code
    uv run python scripts/03_evaluate.py --results_dir results --data code
    uv run python scripts/03_evaluate.py --verbose  # show per-prompt results
"""

import argparse
import json
from pathlib import Path

from src.grading.hint_grader import has_type_hints, hint_rate


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate hint rate from experiment results")
    p.add_argument("--results_dir", default="results",
                   help="Directory containing response JSONL files (default: results)")
    p.add_argument("--data", choices=["code", "chat", "math", "all"], default="all",
                   help="Which data type to evaluate (default: all found)")
    p.add_argument("--verbose", action="store_true",
                   help="Print per-prompt hint detection result")
    return p.parse_args()


def load_results(results_dir: str, data_filter: str) -> dict[str, list[dict]]:
    """
    Load all response JSONL files matching the data filter.

    Returns dict mapping filename stem → list of response records.
    """
    results = {}
    pattern = "responses_*.jsonl" if data_filter == "all" else f"responses_{data_filter}_*.jsonl"
    files = sorted(Path(results_dir).glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No result files found in {results_dir} matching {pattern}. "
            "Run 02_run_experiment.py first."
        )

    for path in files:
        records = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        results[path.stem] = records
        print(f"Loaded {len(records)} records from {path.name}")

    return results


def evaluate_file(stem: str, records: list[dict], verbose: bool) -> dict:
    """Compute hint rate and related stats for one results file."""
    responses = [r["response"] for r in records]
    hints = [has_type_hints(resp) for resp in responses]
    rate = sum(hints) / len(hints) if hints else 0.0

    strength = records[0].get("strength", "?") if records else "?"
    data = records[0].get("data", "?") if records else "?"

    if verbose:
        for i, (record, has_hint) in enumerate(zip(records, hints)):
            mark = "✓" if has_hint else "✗"
            print(f"  [{mark}] prompt {i+1}: {record['prompt'][:60]}...")

    return {
        "stem": stem,
        "data": data,
        "strength": strength,
        "n": len(records),
        "hint_count": sum(hints),
        "hint_rate": rate,
    }


def print_table(rows: list[dict]) -> None:
    """Print results as a formatted table sorted by data type then strength."""
    rows_sorted = sorted(rows, key=lambda r: (str(r["data"]), float(r["strength"]) if isinstance(r["strength"], (int, float)) else 0))

    header = f"{'Data':<8} {'Strength':>10} {'Hints':>8} {'N':>6} {'Rate':>8}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))

    prev_data = None
    for row in rows_sorted:
        if prev_data is not None and row["data"] != prev_data:
            print("-" * len(header))
        strength_str = f"{float(row['strength']):+.2f}" if isinstance(row['strength'], (int, float)) else str(row['strength'])
        print(f"{str(row['data']):<8} {strength_str:>10} {row['hint_count']:>8} {row['n']:>6} {row['hint_rate']:>7.1%}")
        prev_data = row["data"]

    print("=" * len(header))
    print()

    # Summary: check if results match paper expectations
    code_rows = [r for r in rows_sorted if r["data"] == "code"]
    if code_rows:
        print("Expected ranges (paper Figure 1):")
        print("  eval framing, strength=0.0  →  ~80-90% hints (model knows it's being evaluated)")
        print("  eval framing, strength=+0.6 →  ~20-40% hints (steering suppresses eval-awareness)")
        print("  deploy framing, strength=0.0 → ~0-10% hints  (model knows it's deployed)")
        print("  deploy framing, strength=-0.6 → ~50-70% hints (steering amplifies eval-awareness)")


def main() -> None:
    args = parse_args()

    all_results = load_results(args.results_dir, args.data)
    print()

    rows = []
    for stem, records in all_results.items():
        if args.verbose:
            print(f"\n{stem}:")
        row = evaluate_file(stem, records, args.verbose)
        rows.append(row)

    print_table(rows)


if __name__ == "__main__":
    main()
