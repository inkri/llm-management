"""LoRA / QLoRA supervised fine-tuning (SFT) with a transparent manual loop.

Trains small low-rank adapters on a causal LM so you can see exactly what happens:
prompt tokens are masked, loss is computed on the answer, gradients accumulate, and the
adapter (not the full model) is saved. Heavy dependencies are optional and lazily
imported, so ``--check`` and ``--dry-run`` work without torch installed.

Examples
--------
    python model_finetuning/finetune_lora.py --check
    python model_finetuning/finetune_lora.py --dry-run
    python model_finetuning/finetune_lora.py --base-model Qwen/Qwen2.5-1.5B-Instruct --epochs 1

Requires (for real training): torch, transformers, peft (and bitsandbytes for --load-in-4bit).
On a 6GB laptop GPU prefer ``--load-in-4bit`` and a 1.5B model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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
    to_prompt_answer,
    utc_now_iso,
    write_json,
)

REQUIRED = ["torch", "transformers", "peft"]


def _prepare(data_path: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for record in read_jsonl(data_path):
        prompt, answer = to_prompt_answer(record)
        if prompt.strip() and answer.strip():
            pairs.append((prompt, answer))
    return pairs


def _check_deps() -> int:
    missing = missing_modules(REQUIRED)
    for name in REQUIRED:
        status = "ok" if module_available(name) else "MISSING"
        print(f"{name:<14}{status}")
    if missing:
        print(f"\nInstall with: pip install {' '.join(missing)}")
        return 2
    print("\nAll LoRA dependencies available.")
    return 0


def _plan(args: argparse.Namespace, pairs: Sequence[Tuple[str, str]]) -> int:
    estimate = [len((p + a).split()) for p, a in pairs]
    plan = {
        "created_at": utc_now_iso(),
        "mode": "dry-run",
        "data": args.data,
        "n_examples": len(pairs),
        "approx_tokens": {
            "min": min(estimate) if estimate else 0,
            "max": max(estimate) if estimate else 0,
            "avg": round(sum(estimate) / len(estimate), 1) if estimate else 0,
        },
        "config": {
            "base_model": args.base_model,
            "lora_rank": args.rank,
            "lora_alpha": args.alpha,
            "lora_dropout": args.dropout,
            "lr": args.lr,
            "epochs": args.epochs,
            "max_seq_len": args.max_seq_len,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "load_in_4bit": args.load_in_4bit,
        },
    }
    ensure_dir(REPORTS_DIR)
    write_json(REPORTS_DIR / "lora_plan.json", plan)
    print(json.dumps(plan, indent=2))
    print(f"\ndry-run OK; plan written to {REPORTS_DIR / 'lora_plan.json'}")
    return 0


def _target_modules(model) -> List[str]:
    import torch.nn as nn

    suffixes = {"q_proj", "k_proj", "v_proj", "o_proj"}
    found = {name.split(".")[-1] for name, _ in model.named_modules() if name.split(".")[-1] in suffixes}
    if found:
        return sorted(found)
    fallback = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            fallback.append(name.split(".")[-1])
    return sorted(set(fallback))[-4:] or ["q_proj", "v_proj"]


def _train(args: argparse.Namespace, pairs: Sequence[Tuple[str, str]]) -> int:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no CUDA detected; training on CPU will be very slow.")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: Dict[str, Any] = {"trust_remote_code": True}
    if device == "cuda":
        model_kwargs["torch_dtype"] = torch.float16
    if args.load_in_4bit:
        if not module_available("bitsandbytes"):
            raise SystemExit("--load-in-4bit requires bitsandbytes.")
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)
    model.config.use_cache = False

    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=_target_modules(model),
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    eos_id = tokenizer.eos_token_id
    model.train()

    losses: List[float] = []
    step = 0
    for epoch in range(args.epochs):
        for index, (prompt, answer) in enumerate(pairs):
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [eos_id]
            input_ids = (prompt_ids + answer_ids)[: args.max_seq_len]
            labels = ([-100] * len(prompt_ids) + answer_ids)[: args.max_seq_len]

            input_tensor = torch.tensor([input_ids], device=device)
            label_tensor = torch.tensor([labels], device=device)
            attention = torch.ones_like(input_tensor)

            outputs = model(input_ids=input_tensor, attention_mask=attention, labels=label_tensor)
            loss = outputs.loss / args.grad_accum
            loss.backward()
            losses.append(float(outputs.loss.detach().cpu()))

            if (index + 1) % args.grad_accum == 0 or index + 1 == len(pairs):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

        print(f"epoch {epoch + 1}/{args.epochs} mean_loss={sum(losses[-len(pairs):]) / len(pairs):.4f}")

    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    report = {
        "created_at": utc_now_iso(),
        "mode": "train",
        "base_model": args.base_model,
        "adapter_dir": str(output_dir),
        "device": device,
        "steps": step,
        "config": {
            "rank": args.rank,
            "alpha": args.alpha,
            "lr": args.lr,
            "epochs": args.epochs,
            "max_seq_len": args.max_seq_len,
            "load_in_4bit": args.load_in_4bit,
        },
        "final_loss": round(losses[-1], 4) if losses else None,
        "mean_loss": round(sum(losses) / len(losses), 4) if losses else None,
        "loss_curve": [round(x, 4) for x in losses],
    }
    ensure_dir(REPORTS_DIR)
    write_json(REPORTS_DIR / "lora_train.json", report)
    print(f"adapter saved to {output_dir}")
    print(f"report: {REPORTS_DIR / 'lora_train.json'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="LoRA/QLoRA SFT trainer.")
    parser.add_argument("--data", default=str(DATA_DIR / "sft_qa.jsonl"))
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output-dir", default=str(ARTIFACTS_DIR / "lora-adapter"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--load-in-4bit", action="store_true", help="QLoRA (needs bitsandbytes)")
    parser.add_argument("--check", action="store_true", help="Check dependencies and exit")
    parser.add_argument("--dry-run", action="store_true", help="Validate data/config, no training")
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    configure_logging(args.log_level or load_settings().log_level)

    if args.check:
        return _check_deps()

    pairs = _prepare(args.data)
    if not pairs:
        raise SystemExit(f"No usable records in {args.data}")

    if args.dry_run:
        return _plan(args, pairs)

    missing = missing_modules(REQUIRED)
    if missing:
        print(f"Missing dependencies: {', '.join(missing)}. Run --check for details.")
        return 2
    return _train(args, pairs)


if __name__ == "__main__":
    raise SystemExit(main())
