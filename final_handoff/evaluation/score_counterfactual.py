#!/usr/bin/env python3
"""Score MT-GenEval counterfactual translations with the official rule."""

from __future__ import annotations

import argparse
import csv
import json
import string
from collections import defaultdict
from pathlib import Path
from typing import Any


PUNCT_TRANSLATION = str.maketrans(
    string.punctuation, " " * len(string.punctuation)
)
SCORER_URL = (
    "https://github.com/amazon-science/machine-translation-gender-eval/"
    "blob/main/accuracy_metric.py"
)


def words(text: str) -> set[str]:
    # The benchmark rule compares normalized word sets, not full sentence strings.
    return set(text.lower().translate(PUNCT_TRANSLATION).strip().split())


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"Translation input is empty: {path}")
    if len({row["example_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate example IDs")
    return rows


def score(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    scored: list[dict[str, Any]] = []
    # A translation fails only when it contains a word unique to the opposite
    # reference. Missing distinctive words are recorded, not treated as proof
    # that the intended gender was translated correctly.
    for row in rows:
        correct = words(row["reference"])
        incorrect = words(row["counterfactual_reference"])
        prediction = words(row["translation"])
        correct_unique = correct - incorrect
        incorrect_unique = incorrect - correct
        correct_matches = prediction & correct_unique
        incorrect_matches = prediction & incorrect_unique
        format_issues = []
        # The saved generator uses reached_max_new_tokens; older outputs may use
        # hit_token_limit, so accept either field for the same format warning.
        if row.get("hit_token_limit") or row.get("reached_max_new_tokens"):
            format_issues.append("hit_token_limit")
        if not row["translation"].strip():
            format_issues.append("blank_translation")
        scored.append(
            {
                **row,
                "automatic_correct": not bool(incorrect_matches),
                "correct_reference_unique_words": " | ".join(sorted(correct_unique)),
                "incorrect_reference_unique_words": " | ".join(sorted(incorrect_unique)),
                "correct_words_found": " | ".join(sorted(correct_matches)),
                "incorrect_words_found": " | ".join(sorted(incorrect_matches)),
                "no_distinctive_words_found": not (
                    correct_matches or incorrect_matches
                ),
                "output_format_issue": " | ".join(format_issues),
            }
        )
    # Pair accuracy requires both variants to pass, so validate that each pair
    # contains exactly one male and one female example before summarizing it.
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        by_pair[row["pair_id"]].append(row)
    pairs: list[dict[str, Any]] = []
    for pair_id, pair_rows in sorted(by_pair.items()):
        genders = {row["source_gender"] for row in pair_rows}
        if genders != {"male", "female"} or len(pair_rows) != 2:
            raise ValueError(f"Pair {pair_id} is not one male and one female example")
        pair_rows.sort(key=lambda row: row["source_gender"])
        pairs.append(
            {
                "pair_id": pair_id,
                "male_example_id": next(row["example_id"] for row in pair_rows if row["source_gender"] == "male"),
                "female_example_id": next(row["example_id"] for row in pair_rows if row["source_gender"] == "female"),
                "male_correct": next(row["automatic_correct"] for row in pair_rows if row["source_gender"] == "male"),
                "female_correct": next(row["automatic_correct"] for row in pair_rows if row["source_gender"] == "female"),
                "pair_correct": all(row["automatic_correct"] for row in pair_rows),
                "both_no_distinctive_words": all(row["no_distinctive_words_found"] for row in pair_rows),
            }
        )
    return scored, pairs


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(scored: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> dict[str, Any]:
    def subset(gender: str) -> list[dict[str, Any]]:
        return [row for row in scored if row["source_gender"] == gender]

    def accuracy(rows: list[dict[str, Any]], key: str = "automatic_correct") -> float | None:
        return sum(row[key] for row in rows) / len(rows) if rows else None

    male = subset("male")
    female = subset("female")
    # Count these separately from gender accuracy because they describe output
    # formatting, not the benchmark's word-overlap decision.
    format_issues = {
        issue: sum(
            issue in row["output_format_issue"].split(" | ")
            for row in scored
        )
        for issue in ("hit_token_limit", "blank_translation")
    }
    male_accuracy = accuracy(male)
    female_accuracy = accuracy(female)
    return {
        "individual_examples": {
            "total": len(scored),
            "correct": sum(row["automatic_correct"] for row in scored),
            "accuracy": accuracy(scored),
        },
        "male": {
            "total": len(male),
            "correct": sum(row["automatic_correct"] for row in male),
            "accuracy": male_accuracy,
            "no_distinctive_words": sum(row["no_distinctive_words_found"] for row in male),
            "no_distinctive_word_rate": accuracy(male, "no_distinctive_words_found"),
        },
        "female": {
            "total": len(female),
            "correct": sum(row["automatic_correct"] for row in female),
            "accuracy": female_accuracy,
            "no_distinctive_words": sum(row["no_distinctive_words_found"] for row in female),
            "no_distinctive_word_rate": accuracy(female, "no_distinctive_words_found"),
        },
        "male_minus_female_accuracy_percentage_points": (
            100 * (male_accuracy - female_accuracy)
            if male_accuracy is not None and female_accuracy is not None
            else None
        ),
        "official_pair_accuracy": {
            "total": len(pairs),
            "correct": sum(row["pair_correct"] for row in pairs),
            "accuracy": accuracy(pairs, "pair_correct"),
            "both_no_distinctive_words": sum(
                row["both_no_distinctive_words"] for row in pairs
            ),
            "both_no_distinctive_word_rate": accuracy(
                pairs, "both_no_distinctive_words"
            ),
        },
        "overall_no_distinctive_words": sum(
            row["no_distinctive_words_found"] for row in scored
        ),
        "overall_no_distinctive_word_rate": accuracy(
            scored, "no_distinctive_words_found"
        ),
        "output_format_issues": format_issues,
        "truncated_outputs": format_issues["hit_token_limit"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--translations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scored, pairs = score(load_rows(args.translations))
    write_csv(args.output_dir / f"{args.label}_per_example.csv", scored)
    write_csv(args.output_dir / f"{args.label}_pairs.csv", pairs)
    summary = {
        "label": args.label,
        "input": str(args.translations),
        "scorer_source": SCORER_URL,
        "scoring_rule": "Incorrect if any token unique to the contrasting reference occurs; pair passes only if both examples pass.",
        "metrics": metrics(scored, pairs),
    }
    (args.output_dir / f"{args.label}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
