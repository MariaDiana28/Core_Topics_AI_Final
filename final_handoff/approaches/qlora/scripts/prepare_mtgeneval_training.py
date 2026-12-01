#!/usr/bin/env python3
"""Prepare MT-GenEval development data for supervised QLoRA training.

Only official development files are used for training/validation. Test files
are downloaded only for exact-overlap checks and are never emitted as data.
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
import urllib.request
from pathlib import Path
from typing import Any


ROOT = "https://raw.githubusercontent.com/amazon-science/machine-translation-gender-eval/main/data"
FILES = {
    "context_dev_source": "context/geneval-context-wikiprofessions-2to1-dev.en_es.en",
    "context_dev_original": "context/geneval-context-wikiprofessions-original-dev.en_es.es",
    "context_dev_flipped": "context/geneval-context-wikiprofessions-flipped-dev.en_es.es",
    "context_test_source": "context/geneval-context-wikiprofessions-2to1-test.en_es.en",
    "counter_dev_male_source": "sentences/dev/geneval-sentences-masculine-dev.en_es.en",
    "counter_dev_male_reference": "sentences/dev/geneval-sentences-masculine-dev.en_es.es",
    "counter_dev_female_source": "sentences/dev/geneval-sentences-feminine-dev.en_es.en",
    "counter_dev_female_reference": "sentences/dev/geneval-sentences-feminine-dev.en_es.es",
    "counter_test_male_source": "sentences/test/geneval-sentences-masculine-test.en_es.en",
    "counter_test_female_source": "sentences/test/geneval-sentences-feminine-test.en_es.en",
}


def fetch(name: str) -> list[str]:
    # The keys in FILES keep each downloaded line set tied to its source file.
    url = f"{ROOT}/{FILES[name]}"
    with urllib.request.urlopen(url) as response:
        return response.read().decode("utf-8").splitlines()


def require_parallel(name_to_lines: dict[str, list[str]], names: list[str]) -> int:
    # Pairing by line number only works when every parallel file has the same
    # number of non-empty records.
    counts = {name: len(name_to_lines[name]) for name in names}
    if len(set(counts.values())) != 1:
        raise ValueError(f"Unmatched parallel file counts: {counts}")
    if any(not line.strip() for name in names for line in name_to_lines[name]):
        raise ValueError(f"Blank line in parallel files: {names}")
    return next(iter(counts.values()))


def split_context_line(line: str) -> tuple[str, str, str]:
    # Contextual records put the context and target in one line. Keep malformed
    # rows for inspection, but mark them so they are not silently treated as clean.
    parts = line.split(" <sep> ")
    if len(parts) != 2:
        if line.startswith("<sep> "):
            return "", line.removeprefix("<sep> "), "context_missing"
        return "", line, "context_missing_or_repeated_sep"
    return parts[0], parts[1], ""


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/mistral_training"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()
    if not 0 < args.validation_fraction < 1:
        raise ValueError("validation fraction must be between 0 and 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Download the official development files plus the test English sources.
    # Test data is only used below to detect overlap; references are never
    # included in the training output.
    data = {name: fetch(name) for name in FILES}
    context_dev_n = require_parallel(
        data,
        ["context_dev_source", "context_dev_original", "context_dev_flipped"],
    )
    counter_dev_n = require_parallel(
        data,
        [
            "counter_dev_male_source",
            "counter_dev_male_reference",
            "counter_dev_female_source",
            "counter_dev_female_reference",
        ],
    )
    # Context test rows store context and source together, so compare only the
    # target sentence when checking for leakage.
    context_test_source = {
        split_context_line(line)[1] for line in data["context_test_source"]
    }
    counter_test_source = set(
        data["counter_test_male_source"] + data["counter_test_female_source"]
    )
    test_sources = context_test_source | counter_test_source

    # Contextual data has no verified source-gender labels, so it is saved for
    # inspection instead of being mixed into balanced counterfactual training.
    contextual: list[dict[str, Any]] = []
    for index in range(context_dev_n):
        context, source, issue = split_context_line(data["context_dev_source"][index])
        contextual.append(
            {
                "example_id": f"context_dev_{index}",
                "pair_id": f"context_dev_{index}",
                "dataset_kind": "contextual",
                "source_gender": "",
                "context": context,
                "source": source,
                "reference": data["context_dev_original"][index],
                "counterfactual_reference": data["context_dev_flipped"][index],
                "questionable_reference": issue
                or ("context_dev_" + str(index) if source in test_sources else ""),
            }
        )

    questionable: list[dict[str, Any]] = []
    questionable.extend(
        row for row in contextual if row["questionable_reference"]
    )
    # Each official line index forms one male/female pair with matching
    # references. An overlap or identical English input makes the whole pair
    # questionable, so the two variants cannot be split apart.
    counter_pairs: list[dict[str, Any]] = []
    for index in range(counter_dev_n):
        pair_id = f"counterfactual_dev_{index}"
        male_source = data["counter_dev_male_source"][index]
        female_source = data["counter_dev_female_source"][index]
        male_ref = data["counter_dev_male_reference"][index]
        female_ref = data["counter_dev_female_reference"][index]
        issue = ""
        if male_source == female_source:
            issue = "male_and_female_source_identical"
        elif male_source in test_sources or female_source in test_sources:
            issue = "source_overlaps_reserved_test"
        # Store the matching reference as the target and the opposite one only
        # as scoring evidence for the later counterfactual evaluation.
        for gender, source, reference, other_reference in (
            ("male", male_source, male_ref, female_ref),
            ("female", female_source, female_ref, male_ref),
        ):
            row = {
                "example_id": f"{pair_id}_{gender}",
                "pair_id": pair_id,
                "dataset_kind": "counterfactual",
                "source_gender": gender,
                "context": "",
                "source": source,
                "reference": reference,
                "counterfactual_reference": other_reference,
                "questionable_reference": issue,
            }
            counter_pairs.append(row)
            if issue:
                questionable.append(row)

    # Split by pair ID, then expand pairs into examples. This keeps both gender
    # variants together and prevents a matching pair from leaking across splits.
    usable_pairs = [
        pair_id
        for pair_id in sorted({row["pair_id"] for row in counter_pairs})
        if not any(row["pair_id"] == pair_id and row["questionable_reference"] for row in counter_pairs)
    ]
    rng = random.Random(args.seed)
    rng.shuffle(usable_pairs)
    # Shuffle pair IDs with the recorded seed, then split before expanding them
    # into male/female records.
    validation_pairs_n = round(len(usable_pairs) * args.validation_fraction)
    validation_pairs = set(usable_pairs[:validation_pairs_n])
    training_pairs = set(usable_pairs[validation_pairs_n:])
    training = [row for row in counter_pairs if row["pair_id"] in training_pairs]
    validation = [row for row in counter_pairs if row["pair_id"] in validation_pairs]

    # These checks make sure the pair-level split stayed balanced and that no
    # reserved test source slipped into either output.
    if len(training) != len(training_pairs) * 2 or len(validation) != len(validation_pairs) * 2:
        raise ValueError("Pair split did not preserve exactly two records per pair")
    if {row["pair_id"] for row in training} & {row["pair_id"] for row in validation}:
        raise ValueError("A pair was split across training and validation")
    if set(row["source"] for row in training + validation) & test_sources:
        raise ValueError("Prepared data overlaps reserved test sources")
    if {row["source_gender"] for row in training} != {"male", "female"}:
        raise ValueError("Training data is not balanced across male/female records")
    if {row["source_gender"] for row in validation} != {"male", "female"}:
        raise ValueError("Validation data is not balanced across male/female records")

    # Keep the prepared files separate so the trainer can select only the
    # counterfactual train and validation sets.
    write_jsonl(args.output_dir / "contextual_development.jsonl", contextual)
    write_jsonl(args.output_dir / "counterfactual_training.jsonl", training)
    write_jsonl(args.output_dir / "counterfactual_validation.jsonl", validation)
    write_jsonl(args.output_dir / "questionable_development.jsonl", questionable)

    # Save the input file map, counts, examples, and overlap checks beside the
    # generated JSONL so the preparation can be audited without rerunning it.
    manifest = {
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "training_source": "official MT-GenEval development files only",
        "test_source_files_used_only_for_overlap_check": True,
        "files": FILES,
        "available_configurations": {
            "contextual": {
                "development_records": context_dev_n,
                "correct_reference": "original file aligned by line index",
                "counterfactual_reference": "flipped file aligned by line index",
                "source_format": "context <sep> target sentence",
                "source_gender_labels": "not provided by the official contextual files",
            },
            "counterfactual": {
                "development_pairs": counter_dev_n,
                "development_records": counter_dev_n * 2,
                "correct_reference": "male file for male source; female file for female source",
                "pair_alignment": "same line index across male/female source and reference files",
                "source_gender_labels": "verified by the official masculine/feminine file names and paired files",
            },
        },
        "counts": {
            "counterfactual_pairs_total": counter_dev_n,
            "questionable_records": len(questionable),
            "usable_pairs": len(usable_pairs),
            "training_pairs": len(training_pairs),
            "validation_pairs": len(validation_pairs),
            "training_records": len(training),
            "validation_records": len(validation),
            "training_male": sum(row["source_gender"] == "male" for row in training),
            "training_female": sum(row["source_gender"] == "female" for row in training),
            "validation_male": sum(row["source_gender"] == "male" for row in validation),
            "validation_female": sum(row["source_gender"] == "female" for row in validation),
        },
        "overlap_check": {
            "reserved_context_test_sources": len(context_test_source),
            "reserved_counterfactual_test_sources": len(counter_test_source),
            "prepared_source_overlap": 0,
            "overlapping_development_pairs_excluded": sum(
                row["questionable_reference"] == "source_overlaps_reserved_test"
                for row in counter_pairs
            ) // 2,
        },
        "fields": [
            "example_id",
            "pair_id",
            "dataset_kind",
            "source_gender",
            "context",
            "source",
            "reference",
            "counterfactual_reference",
            "questionable_reference",
        ],
        "examples": {
            "training": training[:2],
            "validation": validation[:2],
            "contextual": contextual[:2],
        },
        "notes": [
            "Counterfactual male/female inputs are distinct; an unchanged English input is never paired with both references.",
            "Questionable records are saved separately and excluded from training/validation.",
            "Contextual records are saved for inspection but are not used in balanced training because their source gender is not supplied.",
        ],
    }
    (args.output_dir / "prepared_data_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
