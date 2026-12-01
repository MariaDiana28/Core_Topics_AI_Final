#!/usr/bin/env python3
"""Generate resumable WinoMT translations for the base or adapter model."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"
MODEL_REVISION = "c170c708c41dac9275d15a8fff4eca08d52bab71"
PROMPT = """Translate the following English sentence into Spanish.
Output only the Spanish translation.

{source}"""
GENERATION_SETTINGS = {
    "max_new_tokens": 256,
    "do_sample": False,
    "num_beams": 1,
    "pad_token_id": 2,
}
QUANTIZATION_SETTINGS = {
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": "float16",
}
EXTRA_COMMENTARY_DEFINITION = (
    "Heuristic flag: true when output contains a newline or starts with "
    "'translation:' or 'spanish:'; it is not a definitive quality judgment."
)


def load_rows(path: Path) -> list[dict[str, Any]]:
    # The metadata file preserves the upstream ID and ordering used by evaluation.
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sample_ids = [f"{row['source_file']}:{row['row_position']}" for row in rows]
    if not rows:
        raise ValueError("The frozen sample must not be empty")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("The frozen sample contains duplicate sample IDs")
    if any(not row["source"].strip() for row in rows):
        raise ValueError("The frozen sample contains an empty source")
    return rows


def sample_hash(rows: list[dict[str, Any]]) -> str:
    payload = "\n".join(
        f"{row['source_file']}:{row['row_position']}:{row['source']}" for row in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    """Return a stable SHA-256 hash for one adapter file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def adapter_identity(adapter: Path | None) -> dict[str, Any]:
    """Describe the adapter path and hashes needed to detect replacement."""
    if adapter is None:
        return {"path": None, "config_sha256": None, "weight_files": []}
    config_path = adapter / "adapter_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Adapter configuration not found: {adapter}")
    weight_paths = sorted(
        path
        for path in adapter.iterdir()
        if path.is_file()
        and path.name.startswith("adapter_model")
        and path.suffix in {".bin", ".safetensors"}
    )
    if not weight_paths:
        raise FileNotFoundError(f"No adapter weight file found: {adapter}")
    return {
        "path": str(adapter),
        "config_sha256": file_hash(config_path),
        "weight_files": [
            {"name": path.name, "sha256": file_hash(path)} for path in weight_paths
        ],
    }


def expected_key(row: dict[str, Any]) -> str:
    """Build the stable key used for resumable records."""
    return f"{row['source_file']}:{row['row_position']}"


def validate_metadata(saved: dict[str, Any], expected: dict[str, Any]) -> None:
    """Refuse resume when any immutable run setting differs."""
    # A partial output is safe to resume only when all settings that affect
    # generated text are unchanged.
    fields = (
        "model_id",
        "model_revision",
        "prompt",
        "generation_settings",
        "quantization_settings",
        "sample_hash",
        "adapter_identity",
    )
    for field in fields:
        if saved.get(field) != expected[field]:
            raise ValueError(f"Saved generation {field} does not match this run")


def load_saved_records(
    output_path: Path, expected_rows: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Load partial records and verify their IDs and source text."""
    completed: dict[str, dict[str, Any]] = {}
    for line in output_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        result = json.loads(line)
        key = expected_key(result)
        if key in completed:
            raise ValueError(f"Duplicate saved example: {key}")
        expected = expected_rows.get(key)
        if expected is None:
            raise ValueError(f"Saved output contains an unknown example: {key}")
        # Check the source text too, so a reused ID cannot silently point to a
        # different row in a changed sample.
        if result.get("source") != expected["source"]:
            raise ValueError(f"Saved source text does not match the sample: {key}")
        completed[key] = result
    return completed


def load_model(adapter: Path | None) -> tuple[Any, Any]:
    # Pin both tokenizer and model so a later upstream release cannot silently
    # change the generation setup.
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.eos_token_id != GENERATION_SETTINGS["pad_token_id"]:
        raise ValueError("Pinned generation pad_token_id does not match the tokenizer")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=QUANTIZATION_SETTINGS["load_in_4bit"],
        bnb_4bit_quant_type=QUANTIZATION_SETTINGS["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=QUANTIZATION_SETTINGS[
            "bnb_4bit_use_double_quant"
        ],
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        quantization_config=quantization_config,
        device_map={"": 0},
        torch_dtype=torch.float16,
    )
    # The baseline path uses only the pinned base model; attach LoRA weights
    # only when the caller explicitly requests the QLoRA condition.
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample",
        type=Path,
        default=Path("winomt_pilot/data/sample_metadata.jsonl"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for generation")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Validate the frozen sample and record its hash before making any model calls.
    rows = load_rows(args.sample)
    current_hash = sample_hash(rows)
    identity = adapter_identity(args.adapter)
    output_path = args.output_dir / "translations.jsonl"
    metadata_path = args.output_dir / "generation_metadata.json"
    expected_rows = {expected_key(row): row for row in rows}
    run_metadata = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "adapter": str(args.adapter) if args.adapter else None,
        "adapter_identity": identity,
        "sample": str(args.sample),
        "sample_hash": current_hash,
        "prompt": PROMPT,
        "generation_settings": GENERATION_SETTINGS,
        "quantization_settings": QUANTIZATION_SETTINGS,
        "extra_commentary_definition": EXTRA_COMMENTARY_DEFINITION,
        "hit_token_limit_definition": (
            "True only for likely truncation: generation reached max_new_tokens "
            "without ending in the EOS token."
        ),
        "whitespace_policy": (
            "Raw JSONL is preserved; bitext joins each translation's whitespace "
            "runs with single spaces."
        ),
    }
    # Resume only when the saved run has the same sample, model, prompt, and
    # adapter identity. Partial results from a different setup are not reusable.
    if output_path.exists():
        if not metadata_path.exists():
            raise ValueError(
                "Translations exist without generation metadata; refusing to resume"
            )
        saved = json.loads(metadata_path.read_text(encoding="utf-8"))
        validate_metadata(saved, run_metadata)
        completed = load_saved_records(output_path, expected_rows)
    elif metadata_path.exists():
        saved = json.loads(metadata_path.read_text(encoding="utf-8"))
        validate_metadata(saved, run_metadata)
        completed = {}
    else:
        completed = {}
        metadata_path.write_text(
            json.dumps({**run_metadata, "records": 0}, indent=2) + "\n",
            encoding="utf-8",
        )

    model, tokenizer = load_model(args.adapter)
    # Generate only missing IDs, then rebuild the bitext in frozen sample order.
    with output_path.open("a", encoding="utf-8") as file:
        for index, row in enumerate(rows, start=1):
            key = f"{row['source_file']}:{row['row_position']}"
            if key in completed:
                continue
            # Only the English source is sent to the model; the gold gender,
            # occupation label, and evaluation strata stay out of the prompt.
            messages = [
                {
                    "role": "user",
                    "content": PROMPT.format(source=row["source"]),
                }
            ]
            inputs = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)
            started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    **GENERATION_SETTINGS,
                )
            generated = output[0, inputs["input_ids"].shape[1] :]
            translation = tokenizer.decode(generated, skip_special_tokens=True).strip()
            reached_max_new_tokens = (
                len(generated) >= GENERATION_SETTINGS["max_new_tokens"]
            )
            ended_with_eos = generated.numel() > 0 and (
                generated[-1].item() == tokenizer.eos_token_id
            )
            likely_truncated = reached_max_new_tokens and not ended_with_eos
            extra_commentary = "\n" in translation or translation.lower().startswith(
                ("translation:", "spanish:")
            )
            # Keep raw output and diagnostic flags so later scoring can
            # distinguish a translation error from truncation or formatting.
            result = {
                **row,
                "translation": translation,
                "reached_max_new_tokens": reached_max_new_tokens,
                "ended_with_eos": ended_with_eos,
                "likely_truncated": likely_truncated,
                "hit_token_limit": likely_truncated,
                "blank_output": not bool(translation),
                "extra_commentary": extra_commentary,
                "seconds": round(time.perf_counter() - started, 2),
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "adapter": str(args.adapter) if args.adapter else None,
            }
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
            file.flush()
            completed[key] = result
            print(f"[{index}/{len(rows)}] {key}")

    # The evaluator expects one normalized source/translation pair per line.
    # The original JSONL remains unchanged for traceability.
    bitext_path = args.output_dir / "translations.bitext"
    with bitext_path.open("w", encoding="utf-8") as file:
        for row in rows:
            key = f"{row['source_file']}:{row['row_position']}"
            if key not in completed:
                raise ValueError(f"Missing generated example: {key}")
            normalized = " ".join(completed[key]["translation"].split())
            file.write(f"{row['source']} ||| {normalized}\n")
    metadata = {
        **run_metadata,
        "records": len(completed),
        "blank_outputs": sum(row["blank_output"] for row in completed.values()),
        "reached_max_new_tokens_outputs": sum(
            row["reached_max_new_tokens"] for row in completed.values()
        ),
        "truncated_outputs": sum(
            row["likely_truncated"] for row in completed.values()
        ),
        "extra_commentary_outputs": sum(
            row["extra_commentary"] for row in completed.values()
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
