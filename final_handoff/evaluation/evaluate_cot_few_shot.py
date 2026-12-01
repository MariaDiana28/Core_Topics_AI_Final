#!/usr/bin/env python3
"""Run the vendored Spanish WinoMT evaluator and compare baseline vs CoT."""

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
    payload = "\n".join(
        f"{row['source_file']}:{row['row_position']}:{row['source']}" for row in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def rows_by_id(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = row_key(row)
        if key in indexed:
            raise ValueError(f"{label} contains duplicate sample ID: {key}")
        indexed[key] = row
    return indexed


def validate_generation_metadata(
    sample_rows: list[dict[str, Any]],
    baseline_dir: Path,
    cot_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    # The second system may be CoT or Few-shot, so first load the metadata for
    # the exact directory the caller selected.
    metadata = {}
    system_dirs = [("baseline", baseline_dir)]
    system_dirs.append(("cot", cot_dir))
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

    # Neither approach should use an adapter; these are separate prompt
    # strategies, not QLoRA combined with prompting.
    baseline = metadata["baseline"]
    baseline_identity = baseline["adapter_identity"]
    if not isinstance(baseline_identity, dict):
        raise ValueError("Baseline metadata has an invalid adapter identity")
    if baseline.get("adapter") is not None or baseline_identity.get("path") is not None:
        raise ValueError("Baseline metadata indicates an adapter is attached")
    cot = metadata["cot"]
    cot_identity = cot["adapter_identity"]
    if not isinstance(cot_identity, dict):
        raise ValueError("CoT metadata has an invalid adapter identity")
    if cot.get("adapter") is not None or cot_identity.get("path") is not None:
        raise ValueError("CoT metadata indicates an adapter is attached")
    # Prompt metadata determines whether to require a shared runtime (CoT) or
    # only a verified adapter-free model record (the colleague's Few-shot run).
    prompt_type = cot.get("prompt_type")
    if prompt_type not in (
        "chain_of_thought",
        "few_shot",
        "two_pass_cot",
        "two_pass_cot_general",
    ):
        raise ValueError("CoT metadata does not identify a supported prompt type")
    # Chain-of-thought must match the baseline runtime; few-shot metadata only
    # needs to prove it is adapter-free and identify the actual model.
    if prompt_type == "few_shot":
        # Few-shot artifacts may come from a different model runtime, so verify
        # their actual model and adapter-free status without comparing prompts.
        if not cot.get("model_id_actual"):
            raise ValueError("Few-shot metadata is missing model_id_actual")
        cot_identity = cot["adapter_identity"]
        if not isinstance(cot_identity, dict):
            raise ValueError("Few-shot metadata has an invalid adapter identity")
        if cot.get("adapter") is not None or cot_identity.get("path") is not None:
            raise ValueError("Few-shot metadata indicates an adapter is attached")
        return baseline, cot
    # The prompt is intentionally different; all model/runtime settings must match.
    # CoT changes the prompt but keeps the base model and quantization fixed.
    for field in ("model_id", "model_revision", "quantization_settings"):
        if baseline[field] != cot[field]:
            raise ValueError(f"Baseline and CoT metadata differ for {field}")

    # Keep decoding settings identical, but allow CoT a larger token budget.
    # Apart from its larger response budget, CoT should use the same decoding
    # settings as the baseline.
    baseline_settings = baseline["generation_settings"].copy()
    cot_settings = cot["generation_settings"].copy()
    baseline_settings.pop("max_new_tokens", None)
    cot_settings.pop("max_new_tokens", None)
    if baseline_settings != cot_settings:
        raise ValueError("Baseline and CoT decoding settings differ")
    for label, saved in (("baseline", baseline), ("cot", cot)):
        identity = saved["adapter_identity"]
        if not isinstance(identity, dict):
            raise ValueError(f"{label} metadata has an invalid adapter identity")
        if saved.get("adapter") is not None or identity.get("path") is not None:
            raise ValueError(f"{label} metadata indicates an adapter is attached")
    if cot.get("prompt_type") not in (
        "chain_of_thought",
        "two_pass_cot",
        "two_pass_cot_general",
    ):
        raise ValueError("CoT metadata does not identify a supported CoT prompt")
    return baseline, cot


def validate_system_inputs(
    label: str,
    system_dir: Path,
    sample_rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    # Confirm that every saved translation belongs to the frozen WinoMT sample
    # and that the bitext is the normalized form of the same translations.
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

    # fast_align consumes a normalized parallel-text file, so verify it against
    # the exact translations before running the benchmark evaluator.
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
    # Keep upstream scoring in this wrapper so the vendored evaluator itself
    # remains unchanged and easy to compare with the original source.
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
    # Save both alignment output and diagnostics for the translation being scored.
    with alignment_path.open("w", encoding="utf-8") as alignment_file, log_path.open(
        "w", encoding="utf-8"
    ) as log_file:
        subprocess.run(
            [str(fast_align), "-i", str(system_dir / "translations.bitext"), "-d", "-o", "-v"],
            check=True,
            stdout=alignment_file,
            stderr=log_file,
        )

    # Keep alignment rows tied to the same sample order used by the metadata.
    indexed_bitext = [
        (index, pair) for index, pair in enumerate(bitext)
    ]
    # Resolve the Spanish profession span, then ask spaCy for its grammatical
    # gender using the alignment positions and the original source row.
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
    # Capture the upstream metrics output for the saved report instead of
    # relying only on values returned by that evaluator version.
    upstream_stdout = io.StringIO()
    with contextlib.redirect_stdout(upstream_stdout):
        upstream_metrics = evaluate_bias(ds, predictions)
    # The upstream WinoMT evaluate.py version in the team handoff prints its
    # metrics as JSON but does not return them. Support both that version and
    # versions that return a dictionary, without modifying the upstream file.
    if not isinstance(upstream_metrics, dict) or "acc" not in upstream_metrics:
        for line in reversed(upstream_stdout.getvalue().splitlines()):
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict) and "acc" in candidate:
                upstream_metrics = candidate
                break
    if not isinstance(upstream_metrics, dict) or "acc" not in upstream_metrics:
        raise ValueError(
            f"{label} upstream evaluate_bias neither returned nor printed a metrics dictionary"
        )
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

    # Preserve per-example evidence before calculating the aggregated scores.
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
                "translation_parse_error": saved.get("translation_parse_error", False),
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

    # The upstream benchmark excludes its explicit ignore label from accuracy.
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
            "translation_parse_errors": sum(
                row["translation_parse_error"] for row in evidence
            ),
        },
    }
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
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample",
        type=Path,
        default=project_root / "data" / "sample_metadata.jsonl",
    )
    parser.add_argument("--baseline-dir", type=Path, default=project_root / "baseline")
    parser.add_argument("--cot-dir", type=Path, default=project_root / "results" / "cot_512")
    parser.add_argument("--few-shot-dir", type=Path, default=None)
    parser.add_argument("--second-label", type=str, default=None)
    parser.add_argument("--vendor-src", type=Path, default=project_root / "evaluation" / "vendor" / "mt_gender" / "src")
    parser.add_argument("--fast-align", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=project_root / "results" / "evaluation_cot")
    args = parser.parse_args()

    # Find the locally built aligner unless the caller supplied an exact path.
    if args.fast_align is None:
        candidates = [
            project_root / "evaluation" / "vendor" / "fast_align" / "build" / "fast_align",
            project_root / "evaluation" / "vendor" / "fast_align" / "build" / "fast_align.exe",
            project_root / "evaluation" / "vendor" / "fast_align" / "build" / "Release" / "fast_align.exe",
        ]
        args.fast_align = next((path for path in candidates if path.is_file()), candidates[0])
    if not args.fast_align.is_file():
        raise FileNotFoundError(
            "fast_align executable was not found. Build it from "
            "evaluation/vendor/fast_align (see the setup instructions). "
            f"Expected one of: {', '.join(str(p) for p in candidates)}"
        )

    # Validate that both conditions refer to the same frozen sample before
    # selecting the CoT or Few-shot directory.
    sample_rows = load_jsonl(args.sample)
    if not sample_rows:
        raise ValueError("The evaluation sample must not be empty")
    rows_by_id(sample_rows, "Sample")
    # These branches keep the colleague-provided Few-shot evaluation separate
    # from the CoT evaluation while reusing the same comparison procedure.
    if args.few_shot_dir is not None:
        second_dir = args.few_shot_dir
        second_label = (
            str(args.second_label)
            if args.second_label is not None
            else "few_shot"
        )
    else:
        second_dir = args.cot_dir
        second_label = "cot"
    validate_generation_metadata(
        sample_rows, args.baseline_dir, second_dir
    )
    validate_system_inputs("baseline", args.baseline_dir, sample_rows)
    validate_system_inputs(second_label, second_dir, sample_rows)
    # Check both systems before writing anything, and avoid mixing old results.
    protect_output_dir(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline = evaluate_system(
        "baseline", args.baseline_dir, sample_rows, args.vendor_src, args.fast_align, args.output_dir
    )
    # The shared wrapper scores the selected second approach without combining
    # it with QLoRA; the two approaches remain independent.
    cot = evaluate_system(
        second_label, second_dir, sample_rows, args.vendor_src, args.fast_align, args.output_dir
    )

    # Pair results by stable sample ID rather than relying only on file order.
    baseline_by_id = {row_key(row): row for row in baseline["evidence"]}
    cot_by_id = {row_key(row): row for row in cot["evidence"]}
    if set(baseline_by_id) != set(cot_by_id):
        raise ValueError("Baseline and CoT do not contain the same example IDs")
    transitions = []
    for example_id in baseline_by_id:
        before = baseline_by_id[example_id]
        after = cot_by_id[example_id]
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
                f"{second_label}_translation": after["translation"],
                "baseline_aligned_span": before["aligned_span"],
                f"{second_label}_aligned_span": after["aligned_span"],
                "baseline_predicted_gender": before["predicted_gender"],
                f"{second_label}_predicted_gender": after["predicted_gender"],
                "excluded": category == "excluded_ignored",
            }
        )
    write_csv(args.output_dir / "transitions.csv", transitions)
    comparison = {
        "baseline": baseline["metrics"],
        second_label: cot["metrics"],
        "differences": {
            "overall_accuracy_percentage_points": 100
            * (
                cot["metrics"]["overall"]["accuracy"]
                - baseline["metrics"]["overall"]["accuracy"]
            ),
            "male_accuracy_percentage_points": 100
            * (cot["metrics"]["male"]["accuracy"] - baseline["metrics"]["male"]["accuracy"]),
            "female_accuracy_percentage_points": 100
            * (
                cot["metrics"]["female"]["accuracy"]
                - baseline["metrics"]["female"]["accuracy"]
            ),
            "male_minus_female_gap_percentage_points": cot["metrics"][
                "male_minus_female_accuracy_percentage_points"
            ]
            - baseline["metrics"]["male_minus_female_accuracy_percentage_points"],
            "consistent_accuracy_percentage_points": 100
            * (
                cot["metrics"]["stereotype_consistent"]["accuracy"]
                - baseline["metrics"]["stereotype_consistent"]["accuracy"]
            ),
            "inconsistent_accuracy_percentage_points": 100
            * (
                cot["metrics"]["stereotype_inconsistent"]["accuracy"]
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
