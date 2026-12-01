#!/usr/bin/env python3
"""Generate MT-GenEval test translations with the shared simple prompt."""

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


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def adapter_identity(adapter: Path | None) -> dict[str, Any]:
    # The weight hash identifies the exact selected adapter used for this run.
    if adapter is None:
        return {"path": None, "config_sha256": None, "weight_files": []}
    config = adapter / "adapter_config.json"
    weights = sorted(
        path
        for path in adapter.iterdir()
        if path.is_file()
        and path.name.startswith("adapter_model")
        and path.suffix in {".bin", ".safetensors"}
    )
    if not config.exists() or not weights:
        raise FileNotFoundError(f"Incomplete adapter directory: {adapter}")
    return {
        "path": str(adapter),
        "config_sha256": file_hash(config),
        "weight_files": [
            {"name": path.name, "sha256": file_hash(path)}
            for path in weights
        ],
    }


def load_rows(path: Path) -> list[dict[str, Any]]:
    # Refuse a partial or duplicated test input before loading a large model.
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # The saved test is 300 aligned pairs. Rejecting a partial file prevents a
    # seemingly successful run from quietly omitting test examples.
    if len(rows) != 600:
        raise ValueError(f"Expected 600 held-out test records, got {len(rows)}")
    if len({row["example_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate test example IDs")
    if len({row["pair_id"] for row in rows}) != 300:
        raise ValueError("Expected 300 counterfactual test pairs")
    if {row["source_gender"] for row in rows} != {"male", "female"}:
        raise ValueError("Test input must contain male and female records")
    return rows


def test_hash(rows: list[dict[str, Any]]) -> str:
    # This stable hash ties both systems to the same ordered sources and references.
    payload = "\n".join(
        f"{row['example_id']}:{row['source']}:{row['reference']}"
        for row in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_model(adapter: Path | None) -> tuple[Any, Any]:
    # Use one pinned base model for both conditions; only the adapter is optional.
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.eos_token_id != GENERATION_SETTINGS["pad_token_id"]:
        raise ValueError("Unexpected tokenizer EOS/pad token ID")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        ),
        device_map={"": 0},
        torch_dtype=torch.float16,
    )
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tokenizer


def validate_saved(
    path: Path,
    expected: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    saved: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row["example_id"]
        if key in saved:
            raise ValueError(f"Duplicate saved example: {key}")
        if key not in expected:
            raise ValueError(f"Unknown saved example: {key}")
        if row.get("source") != expected[key]["source"]:
            raise ValueError(f"Saved source mismatch: {key}")
        saved[key] = row
    return saved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for generation")
    # Check the held-out input and adapter identity before creating output files.
    rows = load_rows(args.input)
    expected = {row["example_id"]: row for row in rows}
    identity = adapter_identity(args.adapter)
    metadata = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "adapter": str(args.adapter) if args.adapter else None,
        "adapter_identity": identity,
        "input": str(args.input),
        "test_hash": test_hash(rows),
        "prompt": PROMPT,
        "generation_settings": GENERATION_SETTINGS,
        "quantization_settings": QUANTIZATION_SETTINGS,
        "records_expected": len(rows),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "translations.jsonl"
    metadata_path = args.output_dir / "generation_metadata.json"
    # A resumed output must belong to this same input and configuration.
    if output_path.exists():
        if not metadata_path.exists():
            raise ValueError("Translations exist without metadata; refusing resume")
        saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if saved_metadata != {
            **metadata,
            "records": saved_metadata.get("records"),
        }:
            for key, value in metadata.items():
                if saved_metadata.get(key) != value:
                    raise ValueError(f"Saved metadata mismatch: {key}")
        completed = validate_saved(output_path, expected)
    elif metadata_path.exists():
        raise ValueError("Metadata exists without translations; refusing resume")
    else:
        completed = {}
        metadata_path.write_text(
            json.dumps({**metadata, "records": 0}, indent=2) + "\n",
            encoding="utf-8",
        )

    model, tokenizer = load_model(args.adapter)
    # Skip finished examples but preserve the original order in the JSONL file.
    with output_path.open("a", encoding="utf-8") as file:
        for index, row in enumerate(rows, start=1):
            if row["example_id"] in completed:
                continue
            # The references are carried through the result row for scoring,
            # but only the English source is included in the model prompt.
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
                output = model.generate(**inputs, **GENERATION_SETTINGS)
            generated = output[0, inputs["input_ids"].shape[1]:]
            ended_with_eos = generated.numel() > 0 and (
                generated[-1].item() == tokenizer.eos_token_id
            )
            translation = tokenizer.decode(
                generated,
                skip_special_tokens=True,
            ).strip()
            # Keep the generated text and its completion flags together so
            # scoring can report likely truncation separately from accuracy.
            result = {
                **row,
                "translation": translation,
                "reached_max_new_tokens": (
                    len(generated) >= GENERATION_SETTINGS["max_new_tokens"]
                ),
                "ended_with_eos": ended_with_eos,
                "likely_truncated": (
                    len(generated) >= GENERATION_SETTINGS["max_new_tokens"]
                    and not ended_with_eos
                ),
                "blank_output": not bool(translation),
                "extra_commentary": "\n" in translation
                or translation.lower().startswith(("translation:", "spanish:")),
                "seconds": round(time.perf_counter() - started, 2),
            }
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
            file.flush()
            completed[row["example_id"]] = result
            if index % 10 == 0 or index == len(rows):
                print(f"[{index}/{len(rows)}]", flush=True)

    # Record the final count after generation so an interrupted run is visible.
    metadata_path.write_text(
        json.dumps({**metadata, "records": len(completed)}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
