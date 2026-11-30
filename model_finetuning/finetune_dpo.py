"""Preference tuning with DPO (Direct Preference Optimization).

DPO aligns a model to prefer ``chosen`` over ``rejected`` responses. It assumes a model
that is already reasonable at the task (run SFT/LoRA first). Like ``finetune_lora.py``,
heavy dependencies are lazy so ``--check`` and ``--dry-run`` work without them.

Examples
--------
    python model_finetuning/finetune_dpo.py --check
    python model_finetuning/finetune_dpo.py --dry-run

Requires (for real training): torch, transformers, trl, peft, datasets.
Preference tuning is heavier than SFT; prefer a rented GPU for real runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from ft_common import (
    ARTIFACTS_DIR,
    DATA_DIR,
    REPORTS_DIR,
    configure_logging,
    ensure_dir,
    load_settings,
    missing_modules,
    module_available,
    read_jsonl,
    utc_now_iso,
    write_json,
)

REQUIRED = ["torch", "transformers", "trl", "peft", "datasets"]


def _check_deps() -> int:
    for name in REQUIRED:
        print(f"{name:<14}{'ok' if module_available(name) else 'MISSING'}")
    missing = missing_modules(REQUIRED)
    if missing:
        print(f"\nInstall with: pip install {' '.join(missing)}")
        return 2
    print("\nAll DPO dependencies available.")
    return 0


def _load_pairs(data_path: str) -> List[Dict[str, str]]:
    pairs: List[Dict[str, str]] = []
    for record in read_jsonl(data_path):
        prompt = str(record.get("prompt", "")).strip()
        chosen = str(record.get("chosen", "")).strip()
        rejected = str(record.get("rejected", "")).strip()
        if prompt and chosen and rejected:
            pairs.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return pairs


def _plan(args: argparse.Namespace, pairs: List[Dict[str, str]]) -> int:
    plan = {
        "created_at": utc_now_iso(),
        "mode": "dry-run",
        "data": args.data,
        "n_pairs": len(pairs),
        "config": {
            "base_model": args.base_model,
            "beta": args.beta,
            "lr": args.lr,
            "epochs": args.epochs,
            "lora_rank": args.rank,
        },
        "note": "DPO needs a reference model; VRAM roughly 2x SFT for the same model.",
    }
    ensure_dir(REPORTS_DIR)
    write_json(REPORTS_DIR / "dpo_plan.json", plan)
    print(json.dumps(plan, indent=2))
    print(f"\ndry-run OK; plan written to {REPORTS_DIR / 'dpo_plan.json'}")
    return 0


def _train(args: argparse.Namespace, pairs: List[Dict[str, str]]) -> int:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOTrainer

    try:
        from trl import DPOConfig

        def make_args(**kwargs):
            return DPOConfig(**kwargs)

    except ImportError:  # older trl
        from transformers import TrainingArguments

        def make_args(**kwargs):
            return TrainingArguments(**kwargs)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, trust_remote_code=True, torch_dtype=torch.float16
    )
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, trust_remote_code=True, torch_dtype=torch.float16
    )

    dataset = Dataset.from_list(pairs)
    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    training_args = make_args(
        output_dir=args.output_dir,
        beta=args.beta,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        logging_steps=1,
        save_strategy="epoch",
        report_to=[],
    )

    common = dict(
        model=model,
        ref_model=ref_model,
        args=training_args,
        train_dataset=dataset,
        peft_config=lora,
    )
    try:
        trainer = DPOTrainer(**common, processing_class=tokenizer)
    except TypeError:  # older signature
        trainer = DPOTrainer(**common, tokenizer=tokenizer)

    train_result = trainer.train()
    ensure_dir(args.output_dir)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    report = {
        "created_at": utc_now_iso(),
        "mode": "train",
        "base_model": args.base_model,
        "adapter_dir": args.output_dir,
        "n_pairs": len(pairs),
        "beta": args.beta,
        "train_loss": round(float(train_result.training_loss), 4),
        "config": {"lr": args.lr, "epochs": args.epochs, "rank": args.rank},
    }
    ensure_dir(REPORTS_DIR)
    write_json(REPORTS_DIR / "dpo_train.json", report)
    print(f"model saved to {args.output_dir}")
    print(f"report: {REPORTS_DIR / 'dpo_train.json'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="DPO preference tuning.")
    parser.add_argument("--data", default=str(DATA_DIR / "preference_pairs.jsonl"))
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output-dir", default=str(ARTIFACTS_DIR / "dpo-adapter"))
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    configure_logging(args.log_level or load_settings().log_level)

    if args.check:
        return _check_deps()

    pairs = _load_pairs(args.data)
    if not pairs:
        raise SystemExit(f"No valid preference pairs in {args.data}")

    if args.dry_run:
        return _plan(args, pairs)

    missing = missing_modules(REQUIRED)
    if missing:
        print(f"Missing dependencies: {', '.join(missing)}. Run --check for details.")
        return 2
    return _train(args, pairs)


if __name__ == "__main__":
    raise SystemExit(main())
