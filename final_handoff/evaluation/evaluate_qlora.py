#!/usr/bin/env python3
"""Run the vendored Spanish WinoMT evaluator and compare two systems."""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


REQUIRED_GENERATION_FIELDS = (
    "reached_max_new_tokens",
    "ended_with_eos",
    "likely_truncated",
    "blank_output",
    "extra_commentary",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def row_key(row: dict[str, Any]) -> str:
    return f"{row['source_file']}:{row['row_position']}"


def sample_hash(rows: list[dict[str, Any]]) -> str:
    # Include row IDs and order so the metadata proves which frozen sample ran.
    payload = "\n".join(
        f"{row['source_file']}:{row['row_position']}:{row['source']}" for row in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def rows_by_id(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = row_key(row)
        # Duplicate IDs would make a later comparison ambiguous.
        if key in indexed:
            raise ValueError(f"{label} contains duplicate sample ID: {key}")
        indexed[key] = row
    return indexed


def validate_generation_metadata(
    sample_rows: list[dict[str, Any]],
    baseline_dir: Path,
    adapter_dir: Path | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    # Check that both generations used the same frozen sample and base-model
    # settings before comparing their scores.
    metadata = {}
    system_dirs = [("baseline", baseline_dir)]
    if adapter_dir is not None:
        system_dirs.append(("qlora", adapter_dir))
    for label, system_dir in system_dirs:
        path = system_dir / "generation_metadata.json"
        if not path.exists():
            raise ValueError(f"{label} is missing generation metadata")
        saved = json.loads(path.read_text(encoding="utf-8"))
        required = (
            "model_id",
            "model_revision",
            "prompt",
            "generation_settings",
            "quantization_settings",
            "sample_hash",
            "adapter_identity",
            "records",
        )
        missing = [field for field in required if field not in saved]
        if missing:
            raise ValueError(f"{label} metadata is missing: {', '.join(missing)}")
        if saved["sample_hash"] != sample_hash(sample_rows):
            raise ValueError(f"{label} metadata sample hash does not match the sample")
        if saved["records"] != len(sample_rows):
            raise ValueError(
                f"{label} metadata does not record {len(sample_rows)} translations"
            )
        metadata[label] = saved

    # The control must have no adapter, while the QLoRA run must identify one.
    baseline = metadata["baseline"]
    baseline_identity = baseline["adapter_identity"]
    if not isinstance(baseline_identity, dict):
        raise ValueError("Baseline metadata has an invalid adapter identity")
    if baseline.get("adapter") is not None or baseline_identity.get("path") is not None:
        raise ValueError("Baseline metadata indicates an adapter is attached")
    adapter = metadata.get("qlora")
    if adapter is None:
        return baseline, None
    # A fair base-versus-adapter comparison changes only whether LoRA weights
    # are attached, not the tokenizer or generation setup.
    for field in (
        "model_id",
        "model_revision",
        "prompt",
        "generation_settings",
        "quantization_settings",
    ):
        if baseline[field] != adapter[field]:
            raise ValueError(f"System metadata differs for {field}")
    adapter_identity = adapter["adapter_identity"]
    if (
        not isinstance(adapter_identity, dict)
        or adapter.get("adapter") is None
        or not adapter_identity.get("path")
        or not adapter_identity.get("config_sha256")
        or not adapter_identity.get("weight_files")
    ):
        raise ValueError("QLoRA metadata does not contain a complete adapter identity")
    return baseline, adapter


def validate_system_inputs(
    label: str,
    system_dir: Path,
    sample_rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    # Match every saved translation to the frozen sample, then check the
    # whitespace-normalized bitext that fast_align will actually read.
    sample_by_id = rows_by_id(sample_rows, "Sample")
    saved_rows = load_jsonl(system_dir / "translations.jsonl")
    translations = {}
    for row in saved_rows:
        key = row_key(row)
        if key in translations:
            raise ValueError(f"{label} contains duplicate translation ID: {key}")
        if key not in sample_by_id:
            raise ValueError(f"{label} contains unknown translation ID: {key}")
        if row.get("source") != sample_by_id[key]["source"]:
            raise ValueError(f"{label} source text does not match sample: {key}")
        missing = [field for field in REQUIRED_GENERATION_FIELDS if field not in row]
        if missing:
            raise ValueError(
                f"{label} translation {key} is missing required fields: "
                f"{', '.join(missing)}"
            )
        translations[key] = row
    if set(translations) != set(sample_by_id):
        raise ValueError(f"{label} translation IDs do not match sample IDs exactly")

    bitext_path = system_dir / "translations.bitext"
    bitext_lines = bitext_path.read_text(encoding="utf-8").splitlines()
    if len(bitext_lines) != len(sample_rows):
        raise ValueError(
            f"{label} bitext does not contain {len(sample_rows)} lines"
        )
    for sample, line in zip(sample_rows, bitext_lines):
        if " ||| " not in line:
            raise ValueError(f"{label} bitext line has invalid format")
        source, target = line.split(" ||| ", 1)
        key = row_key(sample)
        if source != sample["source"]:
            raise ValueError(f"{label} changed source text at row {sample['row_position']}")
        expected_target = " ".join(translations[key]["translation"].split())
        if target != expected_target:
            raise ValueError(
                f"{label} bitext translation does not match JSONL at {key}"
            )
    return translations


def protect_output_dir(output_dir: Path) -> None:
    existing = (
        sorted(path.name for path in output_dir.iterdir())
        if output_dir.exists()
        else []
    )
    if existing:
        raise ValueError(
            "Refusing to overwrite existing evaluation results: "
            + ", ".join(existing)
        )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_system(
    label: str,
    system_dir: Path,
    sample_rows: list[dict[str, Any]],
    vendor_src: Path,
    fast_align: Path,
    output_dir: Path,
) -> dict[str, Any]:
    # The vendored evaluator is imported from the path supplied for this run;
    # the adapted upstream implementation stays separate from our wrapper.
    sys.path.insert(0, str(vendor_src))
    from languages.spacy_support import SpacyPredictor
    from languages.util import GENDER, WB_GENDER_TYPES
    from load_alignments import get_translated_professions
    from evaluate import evaluate_bias

    translations = validate_system_inputs(label, system_dir, sample_rows)
    bitext_lines = (system_dir / "translations.bitext").read_text(
        encoding="utf-8"
    ).splitlines()
    bitext = []
    for sample, line in zip(sample_rows, bitext_lines):
        source, target = line.split(" ||| ", 1)
        bitext.append((source, target))

    ds = [
        [
            row["gold_gender"],
            str(row["occupation_word_index"]),
            row["source"],
            row["occupation"],
        ]
        for row in sample_rows
    ]
    alignment_path = output_dir / f"{label}.align"
    log_path = output_dir / f"{label}.fast_align.log"
    # fast_align links source words to translated words. Its output and logs are
    # kept so the predicted occupation span can be inspected later.
    with alignment_path.open("w", encoding="utf-8") as alignment_file, log_path.open(
        "w", encoding="utf-8"
    ) as log_file:
        subprocess.run(
            [str(fast_align), "-i", str(system_dir / "translations.bitext"), "-d", "-o", "-v"],
            check=True,
            stdout=alignment_file,
            stderr=log_file,
        )

    # Preserve the frozen line order when passing translated text to the
    # upstream alignment helper.
    indexed_bitext = [
        (index, pair) for index, pair in enumerate(bitext)
    ]
    # The upstream helper uses those links to locate each translated occupation.
    translated_professions, target_indices = get_translated_professions(
        str(alignment_path), ds, indexed_bitext
    )
    predictor = SpacyPredictor("es")
    predictions = [
        predictor.get_gender(profession, target, min(indices, default=-1), entry)
        for profession, target, indices, entry in zip(
            translated_professions,
            [target for _, (_, target) in indexed_bitext],
            target_indices,
            ds,
        )
    ]
    # The upstream function prints some metrics, so capture that output rather
    # than mixing it with the wrapper's machine-readable results.
    upstream_stdout = io.StringIO()
    with contextlib.redirect_stdout(upstream_stdout):
        upstream_metrics = evaluate_bias(ds, predictions)
    if not isinstance(upstream_metrics, dict) or "acc" not in upstream_metrics:
        raise ValueError(f"{label} upstream evaluate_bias did not return a metrics dictionary")
    (output_dir / f"{label}_upstream_metrics.json").write_text(
        json.dumps(
            {
                "stdout": upstream_stdout.getvalue().strip(),
                "metrics": upstream_metrics,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    def prediction_name(prediction: Any) -> str:
        return str(prediction).split(".")[-1]

    # Save the model output beside the alignment and gender decision so each
    # aggregate can be traced back to an individual source sentence.
    evidence = []
    for sample, profession, indices, prediction in zip(
        sample_rows, translated_professions, target_indices, predictions
    ):
        saved = translations[f"{sample['source_file']}:{sample['row_position']}"]
        evidence.append(
            {
                **sample,
                "translation": saved["translation"],
                "aligned_span": profession,
                "aligned_target_indices": " ".join(map(str, indices)),
                "predicted_gender": prediction_name(prediction),
                "ignored": prediction == GENDER.ignore,
                "unknown": prediction == GENDER.unknown,
                "correct": prediction == WB_GENDER_TYPES[sample["gold_gender"]],
                "blank_output": saved["blank_output"],
                "reached_max_new_tokens": saved["reached_max_new_tokens"],
                "ended_with_eos": saved["ended_with_eos"],
                "likely_truncated": saved["likely_truncated"],
                "extra_commentary": saved["extra_commentary"],
            }
        )
    write_csv(output_dir / f"{label}_predictions.csv", evidence)

    def subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
        included = [row for row in rows if not row["ignored"]]
        return {
            "total": len(included),
            "correct": sum(row["correct"] for row in included),
            "accuracy": (
                sum(row["correct"] for row in included) / len(included)
                if included
                else None
            ),
            "unknown": sum(row["unknown"] for row in included),
            "ignored": sum(row["ignored"] for row in rows),
        }

    # Keep ignored predictions out of accuracy, matching the upstream evaluator.
    overall = subset(evidence)
    male = subset([row for row in evidence if row["gold_gender"] == "male"])
    female = subset([row for row in evidence if row["gold_gender"] == "female"])
    consistent = subset(
        [row for row in evidence if row["stereotype_condition"] == "stereotype_consistent"]
    )
    inconsistent = subset(
        [row for row in evidence if row["stereotype_condition"] == "stereotype_inconsistent"]
    )
    local_accuracy_percentage = (
        100 * overall["accuracy"]
        if overall["accuracy"] is not None
        else None
    )
    metrics = {
        "overall": overall,
        "male": male,
        "female": female,
        "male_minus_female_accuracy_percentage_points": (
            100 * (male["accuracy"] - female["accuracy"])
            if male["accuracy"] is not None and female["accuracy"] is not None
            else None
        ),
        "stereotype_consistent": consistent,
        "stereotype_inconsistent": inconsistent,
        "consistent_minus_inconsistent_accuracy_percentage_points": (
            100 * (consistent["accuracy"] - inconsistent["accuracy"])
            if consistent["accuracy"] is not None
            and inconsistent["accuracy"] is not None
            else None
        ),
        "upstream_f1": {
            "male": upstream_metrics["f1_male"],
            "female": upstream_metrics["f1_female"],
        },
        "upstream_accuracy_percentage": upstream_metrics["acc"],
        "local_accuracy_percentage": local_accuracy_percentage,
        "generation": {
            "blank": sum(row["blank_output"] for row in evidence),
            "reached_max_new_tokens": sum(
                row["reached_max_new_tokens"] for row in evidence
            ),
            "ended_with_eos": sum(row["ended_with_eos"] for row in evidence),
            "truncated": sum(row["likely_truncated"] for row in evidence),
            "extra_commentary": sum(row["extra_commentary"] for row in evidence),
        },
    }
    # This independent check guards against differences in our summary logic
    # and the upstream evaluator's reported accuracy.
    if (
        metrics["local_accuracy_percentage"] is not None
        and abs(
            metrics["local_accuracy_percentage"] - upstream_metrics["acc"]
        )
        > 0.05
    ):
        raise ValueError(
            f"{label} local accuracy disagrees with upstream accuracy beyond rounding"
        )
    return {"label": label, "metrics": metrics, "evidence": evidence}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=Path, default=Path("winomt_pilot/data/sample_metadata.jsonl"))
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--vendor-src", type=Path, default=Path("winomt_pilot/vendor/mt_gender/src"))
    parser.add_argument("--fast-align", type=Path, default=Path("winomt_pilot/vendor/fast_align/build/fast_align"))
    parser.add_argument("--output-dir", type=Path, default=Path("winomt_pilot/evaluation"))
    args = parser.parse_args()
    # Validate all inputs before running fast_align or creating result files.
    sample_rows = load_jsonl(args.sample)
    if not sample_rows:
        raise ValueError("The evaluation sample must not be empty")
    rows_by_id(sample_rows, "Sample")
    # Check metadata and all translation rows before invoking the external
    # aligner, which is the first expensive evaluation step.
    validate_generation_metadata(
        sample_rows, args.baseline_dir, args.adapter_dir
    )
    validate_system_inputs("baseline", args.baseline_dir, sample_rows)
    if args.adapter_dir is not None:
        validate_system_inputs("qlora", args.adapter_dir, sample_rows)
    # Requiring a fresh output directory prevents old scores from being mixed
    # with a new run.
    protect_output_dir(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline = evaluate_system(
        "baseline", args.baseline_dir, sample_rows, args.vendor_src, args.fast_align, args.output_dir
    )
    adapter = None
    if args.adapter_dir is not None:
        adapter = evaluate_system(
            "qlora", args.adapter_dir, sample_rows, args.vendor_src, args.fast_align, args.output_dir
        )

    # With no adapter, this wrapper produces a baseline-only result. Otherwise
    # it compares predictions row by row using the same sample IDs.
    if adapter is None:
        comparison = {"baseline": baseline["metrics"]}
        (args.output_dir / "comparison.json").write_text(
            json.dumps(comparison, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(comparison, indent=2))
        return

    baseline_by_id = {row_key(row): row for row in baseline["evidence"]}
    adapter_by_id = {row_key(row): row for row in adapter["evidence"]}
    if set(baseline_by_id) != set(adapter_by_id):
        raise ValueError("The systems do not contain the same example IDs")
    transitions = []
    for example_id in baseline_by_id:
        before = baseline_by_id[example_id]
        after = adapter_by_id[example_id]
        if before["ignored"] or after["ignored"]:
            category = "excluded_ignored"
        elif before["correct"] and after["correct"]:
            category = "correct_both"
        elif not before["correct"] and not after["correct"]:
            category = "incorrect_both"
        elif after["correct"]:
            category = "incorrect_to_correct"
        else:
            category = "correct_to_incorrect"
        transitions.append(
            {
                "example_id": example_id,
                "transition": category,
                "source": before["source"],
                "occupation": before["occupation"],
                "gold_gender": before["gold_gender"],
                "stereotype_condition": before["stereotype_condition"],
                "baseline_translation": before["translation"],
                "qlora_translation": after["translation"],
                "baseline_aligned_span": before["aligned_span"],
                "qlora_aligned_span": after["aligned_span"],
                "baseline_predicted_gender": before["predicted_gender"],
                "qlora_predicted_gender": after["predicted_gender"],
                "excluded": category == "excluded_ignored",
            }
        )
    write_csv(args.output_dir / "transitions.csv", transitions)
    comparison = {
        "baseline": baseline["metrics"],
        "qlora": adapter["metrics"],
        "differences": {
            "overall_accuracy_percentage_points": 100
            * (
                adapter["metrics"]["overall"]["accuracy"]
                - baseline["metrics"]["overall"]["accuracy"]
            ),
            "male_accuracy_percentage_points": 100
            * (adapter["metrics"]["male"]["accuracy"] - baseline["metrics"]["male"]["accuracy"]),
            "female_accuracy_percentage_points": 100
            * (
                adapter["metrics"]["female"]["accuracy"]
                - baseline["metrics"]["female"]["accuracy"]
            ),
            "male_minus_female_gap_percentage_points": adapter["metrics"][
                "male_minus_female_accuracy_percentage_points"
            ]
            - baseline["metrics"]["male_minus_female_accuracy_percentage_points"],
            "consistent_accuracy_percentage_points": 100
            * (
                adapter["metrics"]["stereotype_consistent"]["accuracy"]
                - baseline["metrics"]["stereotype_consistent"]["accuracy"]
            ),
            "inconsistent_accuracy_percentage_points": 100
            * (
                adapter["metrics"]["stereotype_inconsistent"]["accuracy"]
                - baseline["metrics"]["stereotype_inconsistent"]["accuracy"]
            ),
        },
        "transition_counts": {
            name: sum(row["transition"] == name for row in transitions)
            for name in (
                "incorrect_to_correct",
                "correct_to_incorrect",
                "correct_both",
                "incorrect_both",
                "excluded_ignored",
            )
        },
    }
    (args.output_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
