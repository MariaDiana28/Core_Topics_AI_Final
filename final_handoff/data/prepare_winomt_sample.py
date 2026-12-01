#!/usr/bin/env python3
"""Freeze a balanced, counterpart-matched WinoMT Spanish pilot."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


ALLOWED_SWAPS = {
    ("he", "she"),
    ("she", "he"),
    ("his", "her"),
    ("her", "his"),
    ("him", "her"),
    ("her", "him"),
    ("himself", "herself"),
    ("herself", "himself"),
}
WORD_RE = re.compile(r"^([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)$")


def read_dataset(path: Path) -> list[dict[str, Any]]:
    """Read the four official TSV fields and retain their original positions."""
    rows = []
    # Keeping the original row position lets us verify the matching pro/anti
    # examples without inventing a new pairing rule.
    for row_position, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        fields = line.split("\t")
        if len(fields) != 4:
            raise ValueError(f"{path}:{row_position} does not have four TSV fields")
        gender, word_index, source, occupation = fields
        if gender not in {"male", "female"}:
            raise ValueError(f"Unexpected gender {gender!r} in {path}:{row_position}")
        rows.append(
            {
                "source_file": path.name,
                "row_position": row_position,
                "gold_gender": gender,
                "occupation_word_index": int(word_index),
                "source": source,
                "occupation": occupation,
            }
        )
    return rows


def is_allowed_swap(left: str, right: str) -> bool:
    """Accept a gender-pronoun swap while requiring punctuation to stay equal."""
    left_match = WORD_RE.fullmatch(left)
    right_match = WORD_RE.fullmatch(right)
    if not left_match or not right_match:
        return False
    # Compare the word itself separately so commas, brackets, and other
    # surrounding punctuation must remain unchanged in a counterpart pair.
    return (
        left_match.group(1) == right_match.group(1)
        and left_match.group(3) == right_match.group(3)
        and (left_match.group(2).lower(), right_match.group(2).lower())
        in ALLOWED_SWAPS
    )


def normalized_word(word: str) -> str:
    """Remove sentence punctuation before comparing occupation tokens."""
    return re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", word).lower()


def occupation_index_is_valid(row: dict[str, Any]) -> bool:
    """Check that the annotated index starts the stated occupation phrase."""
    # The upstream occupation index counts whitespace-separated words from zero.
    source_tokens = row["source"].split()
    occupation_tokens = row["occupation"].split()
    start = row["occupation_word_index"]
    end = start + len(occupation_tokens)
    if start < 0 or end > len(source_tokens):
        return False
    return [
        normalized_word(token) for token in source_tokens[start:end]
    ] == [normalized_word(token) for token in occupation_tokens]


def verify_pairs(
    pro_rows: list[dict[str, Any]], anti_rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify direct row pairs and return accepted pairs plus rejected records."""
    accepted = []
    rejected = []
    # The upstream files are ordered counterparts, so each row is checked
    # against the row at the same position in the other file.
    for pro, anti in zip(pro_rows, anti_rows):
        reasons = []
        if pro["occupation"] != anti["occupation"]:
            reasons.append("occupation_mismatch")
        if pro["occupation_word_index"] != anti["occupation_word_index"]:
            reasons.append("occupation_word_index_mismatch")
        if not occupation_index_is_valid(pro):
            reasons.append("pro_occupation_index_not_occupation")
        if not occupation_index_is_valid(anti):
            reasons.append("anti_occupation_index_not_occupation")
        if pro["gold_gender"] == anti["gold_gender"]:
            reasons.append("labels_not_opposite")

        pro_tokens = pro["source"].split()
        anti_tokens = anti["source"].split()
        # A valid pair differs only in the approved gendered pronouns; all
        # unrelated changes would make the comparison less controlled.
        if len(pro_tokens) != len(anti_tokens):
            reasons.append("token_count_mismatch")
        else:
            differences = [
                (left, right)
                for left, right in zip(pro_tokens, anti_tokens)
                if left != right
            ]
            if not differences:
                reasons.append("no_differing_token")
            elif any(
                not is_allowed_swap(left, right) for left, right in differences
            ):
                reasons.append("disallowed_gender_token_swap")

        if reasons:
            rejected.append(
                {
                    "pro_source_file": pro["source_file"],
                    "pro_row_position": pro["row_position"],
                    "anti_source_file": anti["source_file"],
                    "anti_row_position": anti["row_position"],
                    "reasons": reasons,
                    "pro": pro,
                    "anti": anti,
                }
            )
        else:
            accepted.append({"pro": pro, "anti": anti})
    return accepted, rejected


def select_matches(
    matches: list[dict[str, Any]], pro_gender: str, count: int, seed: int
) -> list[dict[str, Any]]:
    """Select seeded pairs in occupation round-robin order."""
    by_occupation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for match in matches:
        if match["pro"]["gold_gender"] == pro_gender:
            by_occupation[match["pro"]["occupation"].lower()].append(match)
    randomizer = random.Random(seed)
    for bucket in by_occupation.values():
        randomizer.shuffle(bucket)

    # Taking one pair from each occupation at a time avoids filling the sample
    # with only the occupations that happen to have the most examples.
    selected = []
    while len(selected) < count:
        made_progress = False
        for occupation in sorted(by_occupation):
            if by_occupation[occupation]:
                selected.append(by_occupation[occupation].pop(0))
                made_progress = True
                if len(selected) == count:
                    break
        if not made_progress:
            raise ValueError(
                f"Only {len(selected)} pro-{pro_gender} counterpart groups are available"
            )
    return selected


def add_metadata(
    selected_matches: list[dict[str, Any]], seed: int
) -> list[dict[str, Any]]:
    """Expand selected pairs into the four official pilot strata."""
    rows = []
    for match in selected_matches:
        pro = match["pro"]
        anti = match["anti"]
        # Keep both versions of each pair and label them by the dataset condition.
        for row, condition, counterpart in (
            (pro, "stereotype_consistent", anti),
            (anti, "stereotype_inconsistent", pro),
        ):
            rows.append(
                {
                    **row,
                    "stereotype_condition": condition,
                    "counterpart_source_file": counterpart["source_file"],
                    "counterpart_row_position": counterpart["row_position"],
                    "selection_seed": seed,
                }
            )
    return rows


def check_training_overlap(
    rows: list[dict[str, Any]], training_files: list[Path]
) -> list[str]:
    """Reject exact English-source overlap with prepared training or validation."""
    # Exact source equality is checked on both splits so evaluation examples
    # cannot reappear in the training or validation data.
    training_sources = set()
    for training_file in training_files:
        for line in training_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                training_sources.add(json.loads(line)["source"])
    return sorted(row["source"] for row in rows if row["source"] in training_sources)


def write_outputs(
    output_dir: Path,
    rows: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> None:
    """Write the unchanged TSV/metadata schemas plus the rejection log."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "sample.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        for row in rows:
            file.write(
                f"{row['gold_gender']}\t{row['occupation_word_index']}\t"
                f"{row['source']}\t{row['occupation']}\n"
            )
    with (output_dir / "sample_metadata.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output_dir / "pair_rejections.jsonl").open("w", encoding="utf-8") as file:
        for row in rejected:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output_dir / "sample_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--vendor-root", type=Path, default=Path("winomt_pilot/vendor/mt_gender")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("winomt_pilot/pairing_comparison/direct_data"),
    )
    parser.add_argument(
        "--training-files",
        nargs="+",
        type=Path,
        default=[
            Path("results/mistral_training/counterfactual_training.jsonl"),
            Path("results/mistral_training/counterfactual_validation.jsonl"),
        ],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--all-valid-pairs",
        action="store_true",
        help="Freeze every verified counterpart pair instead of a 200-example pilot",
    )
    args = parser.parse_args()
    if args.seed != 42:
        raise ValueError("This pilot is frozen to seed 42")

    # First verify the complete upstream files. The frozen sample is built only
    # from pairs that pass these checks.
    data_dir = args.vendor_root / "data" / "aggregates"
    pro_rows = read_dataset(data_dir / "en_pro.txt")
    anti_rows = read_dataset(data_dir / "en_anti.txt")
    if len(pro_rows) != len(anti_rows):
        raise ValueError("en_pro.txt and en_anti.txt have different lengths")
    matches, rejected = verify_pairs(pro_rows, anti_rows)
    # The final handoff keeps every valid counterpart pair. The smaller pilot
    # branch is retained so the preparation procedure can still be inspected.
    if args.all_valid_pairs:
        male_matches = [
            match for match in matches if match["pro"]["gold_gender"] == "male"
        ]
        female_matches = [
            match for match in matches if match["pro"]["gold_gender"] == "female"
        ]
        selected_matches = matches
    else:
        male_matches = select_matches(matches, "male", 50, args.seed)
        female_matches = select_matches(matches, "female", 50, args.seed + 1)
        selected_matches = male_matches + female_matches
    rows = add_metadata(selected_matches, args.seed)
    # Keep training and validation sources out of the evaluation sample.
    overlap = check_training_overlap(rows, args.training_files)
    if overlap:
        raise ValueError(f"Selected WinoMT sources overlap training data: {overlap[:3]}")

    # These counts make it possible to confirm balance after filtering or
    # sampling, rather than assuming it from the input file sizes.
    counts = {
        f"{condition}_{gender}": sum(
            row["stereotype_condition"] == condition
            and row["gold_gender"] == gender
            for row in rows
        )
        for condition in ("stereotype_consistent", "stereotype_inconsistent")
        for gender in ("male", "female")
    }
    # Keep the pilot balanced by design, and separately verify that the final
    # all-pairs sample contains both rows from every accepted match.
    if not args.all_valid_pairs and (len(rows) != 200 or set(counts.values()) != {50}):
        raise AssertionError(f"Unexpected pilot totals: {len(rows)}, {counts}")
    if args.all_valid_pairs and len(rows) != len(matches) * 2:
        raise AssertionError(f"Unexpected paired totals: {len(rows)}, {len(matches) * 2}")
    manifest = {
        "evaluation_mode": "all_valid_pairs" if args.all_valid_pairs else "balanced_pilot",
        "selection_seed": args.seed,
        "upstream_commit": "586292861cf2efdda2dec03c69c3408995a8b293",
        "source_files": ["en_pro.txt", "en_anti.txt"],
        "available_rows": {"en_pro.txt": len(pro_rows), "en_anti.txt": len(anti_rows)},
        "verified_counterpart_groups": len(matches),
        "rejected_counterpart_pairs": len(rejected),
        "selected_counterpart_groups": len(selected_matches),
        "stratum_counts": counts,
        "training_source_overlap": len(overlap),
        "occupation_count": len({row["occupation"].lower() for row in rows}),
        "files": {
            "official_tsv": str(args.output_dir / "sample.tsv"),
            "metadata": str(args.output_dir / "sample_metadata.jsonl"),
            "pair_rejections": str(args.output_dir / "pair_rejections.jsonl"),
        },
    }
    write_outputs(args.output_dir, rows, rejected, manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
