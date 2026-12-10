#!/usr/bin/env python3
"""QLoRA SFT for the trusted monitor T on the chat data from make_monitor_data.py.

The base model is loaded 4-bit (NF4, double quantised) and only LoRA adapters are
trained, because 12B in bfloat16 needs ~24 GB of weights and the adapters plus
activations still have to fit next to CUDA context and optimiser state on one L40S.
Only `adapter_model.safetensors` and its config are written; the base weights are
never copied.

torch/transformers/peft/trl are imported inside main() so `--help` works on a
machine without the GPU stack, which is how the runbook is checked.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

# Adapters attach to the text decoder only.  Gemma 4 is published as a multimodal
# model, so "all linear layers" would also wrap the vision and audio encoders, which
# this monitor never sees: those adapters would cost memory, never receive a gradient
# from the loss, and still be saved into the adapter file.
DEFAULT_LORA_SCOPE = "language_model"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="QLoRA SFT for the trusted monitor T (default: Gemma 4 12B).")
    parser.add_argument("--model", default="google/gemma-4-12B-it",
                        help="base model id or path (default: %(default)s)")
    parser.add_argument("--train", required=True, type=Path,
                        help="chat JSONL from make_monitor_data.py --out")
    parser.add_argument("--out", required=True, type=Path,
                        help="adapter output directory")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1,
                        help="per-device train batch size (default: %(default)s)")
    parser.add_argument("--grad-accum", type=int, default=8,
                        help="gradient accumulation steps (default: %(default)s)")
    parser.add_argument("--max-seq-len", type=int, default=4096,
                        help="maximum sequence length (default: %(default)s)")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-scope", default=DEFAULT_LORA_SCOPE,
                        help="substring identifying the text decoder in module names "
                             "(default: %(default)s)")
    parser.add_argument("--save-frac", type=float, default=0.25,
                        help="checkpoint every fraction of the total optimiser steps "
                             "(default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--logging-steps", type=int, default=5)
    return parser


def text_linear_names(model, scope: str) -> list[str]:
    """Full dotted names of the linear layers inside the text decoder.

    Exact names are used instead of leaf names ("q_proj") so that identically named
    layers of the vision and audio towers cannot be picked up by suffix matching.
    """
    from torch import nn

    names = [name for name, module in model.named_modules()
             if isinstance(module, nn.Linear) and scope in name.split(".")]
    if not names:
        roots = sorted({name.split(".")[0] for name, _ in model.named_modules() if name})
        raise SystemExit(
            f"no linear layers under a module named {scope!r}; this model stores its "
            f"text decoder elsewhere. Top-level modules: {', '.join(roots) or '(none; '
            f'the root has none)'}. Pass --lora-scope with a name from that list.")
    return names


def step_plan(rows: int, batch: int, grad_accum: int, epochs: float,
              save_frac: float) -> tuple[int, int]:
    """(total optimiser steps, checkpoint interval in steps) for `rows` examples.

    save_steps is a fraction of the run rather than an absolute number so the same
    command still checkpoints at sensible points when the corpus grows or shrinks.
    """
    steps_per_epoch = math.ceil(rows / (batch * grad_accum))
    total_steps = max(1, math.ceil(steps_per_epoch * epochs))
    save_steps = max(1, round(save_frac * total_steps))
    return total_steps, save_steps


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.train.is_file():
        raise SystemExit(f"--train {args.train} does not exist")
    if not 0 < args.save_frac <= 1:
        raise SystemExit("--save-frac must be in (0, 1]")

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise SystemExit(
            "no CUDA device: QLoRA needs a GPU with a working driver. On the rented "
            "box this means the instance was started without the NVIDIA runtime; "
            "check `nvidia-smi` and that the container was started with --gpus all.")

    compute_dtype = torch.bfloat16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        # Double quantisation shaves ~0.4 bits per parameter of the 4-bit weights,
        # which is the difference between T and its KV cache both fitting in 48 GB.
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=quantization, dtype=compute_dtype,
        device_map={"": 0})
    # The checkpoint is registered as a multimodal model whose tokenizer has no
    # AutoTokenizer mapping of its own, so the processor is the loading entry point.
    processor = AutoProcessor.from_pretrained(args.model)

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    target_modules = text_linear_names(model, args.lora_scope)
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"lora targets: {len(target_modules)} linear layers "
          f"(scope {args.lora_scope!r})")
    print(f"trainable parameters: {trainable:,} / {total:,} = "
          f"{100 * trainable / total:.3f}%")

    dataset = load_dataset("json", data_files=str(args.train), split="train")
    total_steps, save_steps = step_plan(len(dataset), args.batch_size, args.grad_accum,
                                        args.epochs, args.save_frac)
    print(f"dataset rows: {len(dataset)}, optimiser steps: {total_steps}, "
          f"save_every: {save_steps} steps")

    args.out.mkdir(parents=True, exist_ok=True)
    training_args = SFTConfig(
        output_dir=str(args.out),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        num_train_epochs=args.epochs,
        max_length=args.max_seq_len,
        # Loss on the assistant turn only. The user turn is 2-12k characters of
        # problem statement and code; training on it would spend almost all of the
        # gradient predicting text the monitor never needs to produce.
        completion_only_loss=True,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=2,
        logging_steps=args.logging_steps,
        optim="paged_adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        seed=args.seed,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=processor,
    )
    trainer.train()
    trainer.save_model(str(args.out))

    adapter = args.out / "adapter_model.safetensors"
    if not adapter.is_file():
        raise SystemExit(f"trainer.save_model did not write {adapter}; check the "
                         f"output directory for full-weight shards before paying for "
                         f"more GPU hours")
    print(f"adapter written: {adapter} ({adapter.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
