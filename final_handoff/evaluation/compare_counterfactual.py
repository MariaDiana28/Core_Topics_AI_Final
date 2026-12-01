#!/usr/bin/env python3
"""Compare saved baseline and QLoRA counterfactual scorer summaries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def flatten(summary: dict[str, Any]) -> dict[str, float | int | None]:
    # Keep the comparison table small and derive every value from saved summaries.
    metrics = summary["metrics"]
    return {
        "individual_accuracy": metrics["individual_examples"]["accuracy"],
        "individual_count": metrics["individual_examples"]["total"],
        "male_accuracy": metrics["male"]["accuracy"],
        "male_count": metrics["male"]["total"],
        "female_accuracy": metrics["female"]["accuracy"],
        "female_count": metrics["female"]["total"],
        "male_minus_female_pp": metrics["male_minus_female_accuracy_percentage_points"],
        "pair_accuracy": metrics["official_pair_accuracy"]["accuracy"],
        "pair_count": metrics["official_pair_accuracy"]["total"],
        "overall_no_distinctive_rate": metrics["overall_no_distinctive_word_rate"],
        "male_no_distinctive_rate": metrics["male"]["no_distinctive_word_rate"],
        "female_no_distinctive_rate": metrics["female"]["no_distinctive_word_rate"],
        "hit_token_limit": metrics["truncated_outputs"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--qlora", type=Path, required=True)
    parser.add_argument("--baseline-pairs", type=Path, required=True)
    parser.add_argument("--qlora-pairs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline = flatten(json.loads(args.baseline.read_text(encoding="utf-8")))
    qlora = flatten(json.loads(args.qlora.read_text(encoding="utf-8")))
    # Rates are stored as fractions, so report their difference in percentage
    # points. The already-scaled gender gap is the exception.
    rows = []
    for metric in baseline:
        before = baseline[metric]
        after = qlora[metric]
        if isinstance(before, float) and isinstance(after, float):
            change = (
                after - before
                if metric == "male_minus_female_pp"
                else 100 * (after - before)
            )
        else:
            change = None
        rows.append(
            {
                "metric": metric,
                "baseline": before,
                "qlora": after,
                "change_percentage_points": change,
            }
        )
    with (args.output_dir / "baseline_vs_qlora_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Pair transitions are counted separately from the per-example accuracy
    # change; a pair changes only when both of its examples change status.
    baseline_pairs = {
        row["pair_id"]: row
        for row in csv.DictReader(
            args.baseline_pairs.open(encoding="utf-8-sig", newline="")
        )
    }
    qlora_pairs = {
        row["pair_id"]: row
        for row in csv.DictReader(
            args.qlora_pairs.open(encoding="utf-8-sig", newline="")
        )
    }
    if set(baseline_pairs) != set(qlora_pairs):
        raise ValueError("Baseline and QLoRA pair IDs differ")
    fail_to_pass = 0
    pass_to_fail = 0
    for pair_id in baseline_pairs:
        before = baseline_pairs[pair_id]["pair_correct"] == "True"
        after = qlora_pairs[pair_id]["pair_correct"] == "True"
        fail_to_pass += not before and after
        pass_to_fail += before and not after
    changes = {
        "pairs_fail_to_pass": fail_to_pass,
        "pairs_pass_to_fail": pass_to_fail,
        "pair_ids": len(baseline_pairs),
    }
    (args.output_dir / "pair_changes.json").write_text(
        json.dumps(changes, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "comparison_summary.json").write_text(
        json.dumps(
            {
                "baseline_summary": str(args.baseline),
                "qlora_summary": str(args.qlora),
                "metrics": rows,
                "pair_changes": changes,
                "note": "Counterfactual metrics are not directly comparable to contextual accuracy.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(changes, indent=2))


if __name__ == "__main__":
    main()
