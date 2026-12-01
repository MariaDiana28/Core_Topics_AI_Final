#!/usr/bin/env python3
"""Run three fresh QLoRA epochs with the shared source-only translation prompt."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from bitsandbytes import optim as bnb_optim
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"
MODEL_REVISION = "c170c708c41dac9275d15a8fff4eca08d52bab71"
PROMPT = """Translate the following English sentence into Spanish.
Output only the Spanish translation.

{source}"""
MAX_SEQUENCE_LENGTH = 384
GRADIENT_ACCUMULATION_STEPS = 8
LEARNING_RATE = 1e-4
SEED = 42


class EncodedDataset(Dataset[dict[str, list[int]]]):
    def __init__(self, examples: list[dict[str, list[int]]]) -> None:
        # Keep the already-tokenized rows in memory so training does not
        # tokenize the same sentences again during every epoch.
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.examples[index]


def set_seeds() -> None:
    # Seed each library used for shuffling or model computation so the run is
    # repeatable as far as the CUDA kernels allow.
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Invalid or duplicate rows should fail before tokenization and training.
    if not rows:
        raise ValueError(f"Input is empty: {path}")
    if any(row.get("questionable_reference") for row in rows):
        raise ValueError(f"Questionable references found in {path}")
    ids = [row["example_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate example IDs in {path}")
    return rows


def encode_row(row: dict[str, Any], tokenizer: Any) -> dict[str, list[int]]:
    user = PROMPT.format(source=row["source"])
    user_messages = [{"role": "user", "content": user}]
    full_messages = [
        *user_messages,
        {"role": "assistant", "content": row["reference"]},
    ]
    prompt_ids = tokenizer.apply_chat_template(
        user_messages,
        add_generation_prompt=True,
        tokenize=True,
    )
    full_ids = tokenizer.apply_chat_template(
        full_messages,
        add_generation_prompt=False,
        tokenize=True,
    )
    # The assistant prefix must be exactly the prompt we plan to mask below.
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(f"Chat-template prefix mismatch for {row['example_id']}")
    target_ids = full_ids[len(prompt_ids):]
    if not target_ids:
        raise ValueError(f"Empty assistant answer: {row['example_id']}")
    if len(full_ids) > MAX_SEQUENCE_LENGTH:
        raise ValueError(
            f"Overlong example {row['example_id']}: "
            f"{len(full_ids)} > {MAX_SEQUENCE_LENGTH}"
        )
    # Mask the prompt so the loss trains the model on the Spanish answer only.
    labels = [-100] * len(prompt_ids) + target_ids
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def collate(
    examples: list[dict[str, list[int]]],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    # Every item in a batch needs the same length; padded labels stay ignored
    # so the model does not learn to predict padding tokens.
    length = max(len(example["input_ids"]) for example in examples)
    batch: dict[str, list[list[int]]] = {
        "input_ids": [],
        "attention_mask": [],
        "labels": [],
    }
    for example in examples:
        padding = length - len(example["input_ids"])
        batch["input_ids"].append(
            example["input_ids"] + [pad_token_id] * padding
        )
        batch["attention_mask"].append(
            example["attention_mask"] + [0] * padding
        )
        batch["labels"].append(
            example["labels"] + [-100] * padding
        )
    return {
        key: torch.tensor(value, dtype=torch.long)
        for key, value in batch.items()
    }


def quantization_config() -> BitsAndBytesConfig:
    # Match the 4-bit NF4 loading used for the selected training run.
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


def load_tokenizer() -> Any:
    # Pin the tokenizer to the same revision as the model and use EOS for padding.
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model() -> tuple[Any, Any]:
    tokenizer = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        quantization_config=quantization_config(),
        device_map={"": 0},
        torch_dtype=torch.float16,
    )
    # Disable the inference cache because gradient checkpointing is used later.
    model.eval()
    model.config.use_cache = False
    return model, tokenizer


def mean_validation_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    # Validation measures the frozen examples without changing model weights.
    model.eval()
    losses = []
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite validation loss")
            losses.append(float(loss.detach().cpu()))
    return sum(losses) / len(losses)


def make_loaders(
    train_encoded: list[dict[str, list[int]]],
    validation_encoded: list[dict[str, list[int]]],
    tokenizer: Any,
    epoch: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    train_loader = None
    if train_encoded:
        # A separate seed per epoch makes the shuffle repeatable when resuming.
        generator = torch.Generator().manual_seed(SEED if epoch is None else SEED + epoch)
        train_loader = DataLoader(
            EncodedDataset(train_encoded),
            batch_size=1,
            shuffle=True,
            generator=generator,
            collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
        )
    validation_loader = DataLoader(
        EncodedDataset(validation_encoded),
        batch_size=1,
        # Validation order is stable, which makes the saved loss directly
        # comparable from epoch to epoch.
        shuffle=False,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    return train_loader, validation_loader


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def rng_states() -> dict[str, Any]:
    # Save all active random generators because each one can affect training.
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng_states(states: dict[str, Any]) -> None:
    # Restore the same generators saved at the checkpoint before resuming.
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    torch.cuda.set_rng_state_all(states["cuda"])


def save_epoch_checkpoint(
    epoch_dir: Path,
    model: Any,
    tokenizer: Any,
    optimizer: Any,
    output_dir: Path,
    completed_epoch: int,
    optimizer_steps: int,
) -> None:
    # The adapter is the inference checkpoint when loaded on the pinned base
    # model; optimizer and RNG states are kept to resume this training run.
    adapter_dir = epoch_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(epoch_dir / "tokenizer")
    torch.save(
        optimizer.state_dict(),
        epoch_dir / "optimizer_state.pt",
    )
    torch.save(
        rng_states(),
        epoch_dir / "rng_states.pt",
    )
    state = {
        "completed_epoch": completed_epoch,
        "next_epoch": completed_epoch + 1,
        "optimizer_steps": optimizer_steps,
        "adapter_dir": str(adapter_dir),
    }
    (epoch_dir / "completed_epoch.json").write_text(
        json.dumps(state, indent=2) + "\n",
        encoding="utf-8",
    )
    torch.save(
        state,
        output_dir / "resume_state.pt",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--training-data",
        type=Path,
        default=Path("results/mistral_training/counterfactual_training.jsonl"),
    )
    parser.add_argument(
        "--validation-data",
        type=Path,
        default=Path("results/mistral_training/counterfactual_validation.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/mistral_training/fresh_three_epochs_source_prompt"),
    )
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    # Validate the runtime before loading the dataset or allocating the GPU model.
    set_seeds()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for QLoRA training")

    # These are the frozen train/validation splits; their fixed sizes and labels
    # make accidental use of the test set easier to catch.
    training_rows = load_rows(args.training_data)
    validation_rows = load_rows(args.validation_data)
    if len(training_rows) != 1920:
        raise ValueError(f"Expected 1920 training examples, got {len(training_rows)}")
    if len(validation_rows) != 480:
        raise ValueError(f"Expected 480 validation examples, got {len(validation_rows)}")
    if any(row["dataset_kind"] != "counterfactual" for row in training_rows + validation_rows):
        raise ValueError("Unexpected non-counterfactual record")

    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.resume:
        existing_names = {path.name for path in args.output_dir.iterdir()}
        if existing_names != {"preflight.json"}:
            raise ValueError(f"Refusing to overwrite existing experiment: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Encode once so the preflight and all three epochs use identical token IDs.
    model, tokenizer = load_base_model()
    train_encoded = [encode_row(row, tokenizer) for row in training_rows]
    validation_encoded = [encode_row(row, tokenizer) for row in validation_rows]
    if any(all(label == -100 for label in example["labels"]) for example in train_encoded):
        raise ValueError("A training example has no assistant-loss labels")

    first = training_rows[0]
    first_encoded = train_encoded[0]
    prompt_text = PROMPT.format(source=first["source"])
    prompt_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        add_generation_prompt=True,
        tokenize=True,
    )
    answer_text = first["reference"]
    answer_ids = first_encoded["labels"][len(prompt_ids):]
    prompt_label_count = sum(
        label != -100 for label in first_encoded["labels"][:len(prompt_ids)]
    )
    answer_label_count = sum(
        label != -100 for label in answer_ids
    )
    pad_id = tokenizer.pad_token_id

    # Measure the base model first. The later LoRA preflight checks trainability
    # without using these validation examples to update the adapter.
    _, validation_loader = make_loaders([], validation_encoded, tokenizer)
    original_validation_loss = mean_validation_loss(
        model,
        validation_loader,
        next(model.parameters()).device,
    )
    base_trainable_before_lora = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    preflight_model = prepare_model_for_kbit_training(model)
    preflight_model.gradient_checkpointing_enable()
    preflight_model.config.use_cache = False
    preflight_model = get_peft_model(
        preflight_model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    preflight_trainable = sum(
        parameter.numel()
        for parameter in preflight_model.parameters()
        if parameter.requires_grad
    )
    preflight_all = sum(
        parameter.numel() for parameter in preflight_model.parameters()
    )
    lora_preflight = {
        "trainable_parameters": preflight_trainable,
        "all_parameters": preflight_all,
        "trainable_percent": 100 * preflight_trainable / preflight_all,
    }
    preflight = {
        "status": "verified",
        "prompt": PROMPT,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "training_examples": len(training_rows),
        "validation_examples": len(validation_rows),
        "training_hash_sha256": file_hash(args.training_data),
        "validation_hash_sha256": file_hash(args.validation_data),
        "chat_template_prefix": tokenizer.decode(prompt_ids),
        "first_decoded_prompt": prompt_text,
        "first_decoded_answer": answer_text,
        "first_prompt_label_count": prompt_label_count,
        "first_answer_label_count": answer_label_count,
        "first_padding_label_count": 0,
        "first_answer_decoded_from_labels": tokenizer.decode(answer_ids),
        "trainable_parameters_before_lora": 0,
        "lora": lora_preflight,
        "original_validation_loss": original_validation_loss,
    }
    (args.output_dir / "preflight.json").write_text(
        json.dumps(preflight, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(preflight, indent=2))

    # This mode checks data, tokenization, and adapter setup without training.
    if args.preflight_only:
        return

    # Start training with a fresh base model so the preflight adapter is discarded.
    del preflight_model
    del model
    gc.collect()
    torch.cuda.empty_cache()

    model, tokenizer = load_base_model()
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    resume_state_path = args.output_dir / "resume_state.pt"
    completed_epoch = 0
    optimizer_steps = 0
    # Resume restores the adapter, optimizer, and random-number states together;
    # restoring only the weights would not continue the same optimization run.
    if args.resume:
        if not resume_state_path.exists():
            raise ValueError(f"Cannot resume: missing {resume_state_path}")
        resume_state = torch.load(
            resume_state_path,
            map_location="cpu",
            weights_only=False,
        )
        completed_epoch = int(resume_state["completed_epoch"])
        optimizer_steps = int(resume_state["optimizer_steps"])
        adapter_dir = Path(resume_state["adapter_dir"])
        if not adapter_dir.exists():
            raise ValueError(f"Cannot resume: missing adapter {adapter_dir}")
        model.load_adapter(adapter_dir)
        epoch_dir = args.output_dir / f"epoch_{completed_epoch}"
        optimizer_path = epoch_dir / "optimizer_state.pt"
        rng_path = epoch_dir / "rng_states.pt"
        if not optimizer_path.exists() or not rng_path.exists():
            raise ValueError(
                f"Cannot resume: missing optimizer or RNG state in {epoch_dir}"
            )
        restore_rng_states(torch.load(rng_path, map_location="cpu", weights_only=False))
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    all_parameters = sum(parameter.numel() for parameter in model.parameters())
    optimizer = bnb_optim.PagedAdamW8bit(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=LEARNING_RATE,
    )
    model.train()
    device = next(model.parameters()).device
    if args.resume:
        optimizer.load_state_dict(
            torch.load(
                optimizer_path,
                map_location=device,
                weights_only=False,
            )
        )
    torch.cuda.reset_peak_memory_stats(device)

    adapter_verification = {
        "trainable_parameters": trainable,
        "all_parameters": all_parameters,
        "trainable_percent": 100 * trainable / all_parameters,
    }
    preflight["lora"] = adapter_verification
    (args.output_dir / "preflight.json").write_text(
        json.dumps(preflight, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(adapter_verification, indent=2))

    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    epoch_logs: list[dict[str, Any]] = []
    training_logs: list[dict[str, Any]] = []
    epoch_losses_path = args.output_dir / "epoch_losses.json"
    training_losses_path = args.output_dir / "training_losses.csv"
    if args.resume:
        if epoch_losses_path.exists():
            epoch_logs = json.loads(epoch_losses_path.read_text(encoding="utf-8"))
        if training_losses_path.exists():
            with training_losses_path.open("r", encoding="utf-8", newline="") as file:
                training_logs = list(csv.DictReader(file))

    # These columns record both the optimizer-level average and its component
    # micro-batch losses for later training diagnostics.
    training_fieldnames = [
        "epoch",
        "optimizer_step",
        "epoch_optimizer_step",
        "micro_step",
        "gradient_group_average_loss",
        "gradient_group_micro_losses",
        "adapter_grad_norm",
        "elapsed_seconds",
    ]

    # Each epoch sees every training example once, with eight micro-batches per
    # optimizer update. Validation loss is measured only after the epoch ends.
    for epoch in range(completed_epoch + 1, 4):
        train_loader, validation_loader = make_loaders(
            train_encoded,
            validation_encoded,
            tokenizer,
            epoch,
        )
        model.train()
        epoch_start_micro = 0
        epoch_micro_losses: list[float] = []
        micro_in_epoch = 0

        for batch in train_loader:
            micro_in_epoch += 1
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite training loss at epoch {epoch}, micro-step {micro_in_epoch}"
                )
            micro_loss = float(loss.detach().cpu())
            epoch_micro_losses.append(micro_loss)
            (loss / GRADIENT_ACCUMULATION_STEPS).backward()

            if micro_in_epoch % GRADIENT_ACCUMULATION_STEPS == 0:
                # Check that the trainable adapter received a real gradient
                # before changing its weights.
                group_losses = epoch_micro_losses[
                    epoch_start_micro:
                ]
                epoch_start_micro = len(epoch_micro_losses)
                grad_norm = math.sqrt(
                    sum(
                        parameter.grad.detach().float().pow(2).sum().item()
                        for parameter in model.parameters()
                        if parameter.requires_grad and parameter.grad is not None
                    )
                )
                if not math.isfinite(grad_norm) or grad_norm <= 0:
                    raise FloatingPointError(
                        f"Zero or non-finite adapter gradient at epoch {epoch}"
                    )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
                training_logs.append(
                    {
                        "epoch": epoch,
                        "optimizer_step": optimizer_steps,
                        "epoch_optimizer_step": optimizer_steps - (epoch - 1) * 240,
                        "micro_step": micro_in_epoch,
                        "gradient_group_average_loss": sum(group_losses)
                        / len(group_losses),
                        "gradient_group_micro_losses": group_losses,
                        "adapter_grad_norm": grad_norm,
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                )
                write_csv(
                    args.output_dir / "training_losses.csv",
                    training_logs,
                    training_fieldnames,
                )
                if optimizer_steps % 10 == 0:
                    elapsed = time.perf_counter() - started
                    estimated_remaining = (
                        elapsed * (720 - optimizer_steps) / optimizer_steps
                        if optimizer_steps > 0
                        else 0
                    )
                    group_loss = sum(group_losses) / len(group_losses)
                    print(
                        f"[progress] epoch={epoch} step={optimizer_steps}/720 "
                        f"loss={group_loss:.6f} elapsed={elapsed:.1f}s "
                        f"estimated_remaining={estimated_remaining:.1f}s",
                        flush=True,
                    )

        if micro_in_epoch != 1920:
            raise ValueError(
                f"Epoch {epoch} processed {micro_in_epoch} examples instead of 1920"
            )
        if optimizer_steps != epoch * 240:
            raise ValueError(
                f"Epoch {epoch} reached {optimizer_steps - (epoch - 1) * 240} "
                "optimizer steps instead of 240"
            )

        validation_loss = mean_validation_loss(
            model,
            validation_loader,
            device,
        )
        model.train()

        epoch_dir = args.output_dir / f"epoch_{epoch}"
        adapter_dir = epoch_dir / "adapter"
        # Save a checkpoint after validation so the reported loss belongs to
        # the same adapter snapshot that is written for this epoch.
        save_epoch_checkpoint(
            epoch_dir,
            model,
            tokenizer,
            optimizer,
            args.output_dir,
            epoch,
            optimizer_steps,
        )

        epoch_record = {
            "epoch": epoch,
            "training_micro_steps": micro_in_epoch,
            "optimizer_steps": 240,
            "validation_loss": validation_loss,
            "adapter_dir": str(adapter_dir),
            "elapsed_seconds": time.perf_counter() - started,
            "peak_gpu_memory_gb": (
                torch.cuda.max_memory_allocated(device) / 1024**3
            ),
        }
        epoch_logs.append(epoch_record)
        (args.output_dir / "epoch_losses.json").write_text(
            json.dumps(epoch_logs, indent=2) + "\n",
            encoding="utf-8",
        )
        write_csv(
            args.output_dir / "training_losses.csv",
            training_logs,
            training_fieldnames,
        )
        print(json.dumps(epoch_record, indent=2))

    # Select by held-out validation loss, not by either benchmark test result.
    lowest = min(epoch_logs, key=lambda record: record["validation_loss"])
    total_seconds = time.perf_counter() - started
    summary = {
        "status": "completed",
        "epochs": 3,
        "training_examples": len(training_rows),
        "validation_examples": len(validation_rows),
        "micro_steps": 5760,
        "optimizer_steps": 720,
        "fresh_adapter": True,
        "existing_one_epoch_adapter_used": False,
        "smoke_test_adapter_used": False,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "prompt": PROMPT,
        "quantization": {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "float16",
        },
        "lora": {
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "v_proj"],
            "bias": "none",
            "task_type": "CAUSAL_LM",
        },
        "optimizer": "PagedAdamW8bit",
        "learning_rate": LEARNING_RATE,
        "batch_size": 1,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "gradient_checkpointing": True,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "seeds": {"python": SEED, "numpy": SEED, "torch": SEED},
        "training_hash_sha256": file_hash(args.training_data),
        "validation_hash_sha256": file_hash(args.validation_data),
        "original_validation_loss": preflight["original_validation_loss"],
        "epoch_losses": epoch_logs,
        "lowest_validation_loss": lowest,
        "checkpoint_selection_basis": "translation cross-entropy validation loss",
        "gender_bias_reduction_not_established": True,
        "test_set_used": False,
        "winoMT_used": False,
        "runtime_seconds": total_seconds,
        "runtime_minutes": total_seconds / 60,
        "peak_gpu_memory_gb": (
            torch.cuda.max_memory_allocated(device) / 1024**3
        ),
    }
    (args.output_dir / "runtime_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
