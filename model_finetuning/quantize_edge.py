"""Plan and verify an edge quantization/deployment pipeline.

Quantizing is the cheapest way to fit a model on edge hardware. This tool does not run a
long build: it writes a ready-to-use ``Modelfile`` and the exact llama.cpp/Ollama commands,
checks which tooling is installed, and (optionally) verifies the resulting tag exists so
you can immediately run a before/after quality check.

Examples
--------
    python model_finetuning/quantize_edge.py --check
    python model_finetuning/quantize_edge.py --quant Q4_K_M --gguf artifacts/model-f16.gguf
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from ft_common import (
    ARTIFACTS_DIR,
    REPORTS_DIR,
    build_session,
    configure_logging,
    ensure_dir,
    load_settings,
    utc_now_iso,
    write_json,
)


def _default_tag(base: str) -> str:
    stem = base.replace(":", "-").replace("/", "-")
    return f"{stem}-edge"


def main() -> int:
    parser = argparse.ArgumentParser(description="Edge quantization planner and verifier.")
    parser.add_argument("--base-model", default=None, help="Source Ollama tag (defaults to LLM_MODEL)")
    parser.add_argument("--quantized-model", default=None, help="Target tag for the quantized model")
    parser.add_argument("--quant", default="Q4_K_M", choices=["Q8_0", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"])
    parser.add_argument("--gguf", default=None, help="Path to a GGUF file (f16) for llama.cpp quantize")
    parser.add_argument("--output-dir", default=str(ARTIFACTS_DIR / "edge"))
    parser.add_argument("--check", action="store_true", help="Report installed tooling and exit")
    parser.add_argument("--verify", action="store_true", help="Check whether the target tag exists in Ollama")
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(args.log_level or settings.log_level)

    base_model = args.base_model or settings.model
    target = args.quantized_model or _default_tag(base_model)
    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)

    ollama = shutil.which("ollama")
    llama_quantize = shutil.which("llama-quantize") or shutil.which("llama-quantize.exe")
    tools = {"ollama": ollama, "llama-quantize": llama_quantize}

    if args.check:
        for name, path in tools.items():
            print(f"{name:<16}{path or 'NOT FOUND'}")
        return 0 if ollama else 2

    modelfile = out_dir / "Modelfile"
    source = f"./{args.gguf}" if args.gguf else base_model
    modelfile.write_text(
        "\n".join(
            [
                f"FROM {source}",
                "PARAMETER num_ctx 4096",
                "PARAMETER temperature 0.2",
                "PARAMETER top_p 0.9",
                "",
            ]
        ),
        encoding="utf-8",
    )

    gguf_out = str(Path(args.gguf).with_name(f"{Path(args.gguf).stem}-{args.quant}.gguf")) if args.gguf else "<model-f16.gguf>"
    commands: Dict[str, str] = {
        "quantize_gguf": f"llama-quantize {args.gguf or '<model-f16.gguf>'} {gguf_out} {args.quant}",
        "create_ollama": f"ollama create {target} -f {modelfile}",
        "evaluate": (
            f"python model_finetuning/evaluate_finetune.py "
            f"--base-model {base_model} --tuned-model {target}"
        ),
    }

    report: Dict[str, Any] = {
        "created_at": utc_now_iso(),
        "base_model": base_model,
        "target_tag": target,
        "quant": args.quant,
        "gguf_source": args.gguf,
        "modelfile": str(modelfile),
        "tools": {name: path or "missing" for name, path in tools.items()},
        "commands": commands,
        "note": (
            "llama.cpp is only needed to quantize a GGUF. To derive a tag from an existing "
            "Ollama model, skip quantize_gguf and adjust FROM in the Modelfile."
        ),
    }

    if args.verify:
        try:
            session = build_session()
            response = session.get(f"{settings.ollama_url}/api/tags", timeout=10)
            response.raise_for_status()
            names = [m.get("name", "") for m in response.json().get("models", [])]
            report["verify"] = {"available_models": names, "target_present": target in names}
        except Exception as error:  # noqa: BLE001 - verification is optional
            report["verify"] = {"error": str(error)}

    ensure_dir(REPORTS_DIR)
    write_json(REPORTS_DIR / "edge_quant_plan.json", report)

    print(f"target tag : {target}")
    print(f"quant      : {args.quant}")
    print(f"modelfile  : {modelfile}")
    for name, command in commands.items():
        print(f"{name:<15}: {command}")
    if "verify" in report:
        print(f"verify     : {report['verify']}")
    print(f"plan       : {REPORTS_DIR / 'edge_quant_plan.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
