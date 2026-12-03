#!/usr/bin/env python3
"""Single entrypoint: one image, several modes.

Baseline eval and post-train eval run the *same* code with only MODEL_PATH
differing, which is the whole guarantee that the before/after delta is not an
artefact of two differently written harnesses.

  MODE=baseline|finetuned|sft|compare|build-dataset|probe
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

ROOT = Path("/workspace/src")
sys.path.insert(0, str(ROOT))

MODES = {
    "baseline": ("eval/evaluate.py", {"LABEL": "baseline",
                                      "OUT_DIR": "/output/baseline",
                                      "MODEL_PATH": "/data/Qwen2.5-7B-Instruct"}),
    "finetuned": ("eval/evaluate.py", {"LABEL": "finetuned",
                                       "OUT_DIR": "/output/finetuned",
                                       "MODEL_PATH": "/data/sft_lora/merged_model"}),
    "sft": ("finetune/train_sft.py", {}),
    "compare": ("eval/compare.py", {}),
    "build-dataset": ("finetune/build_sft_dataset.py", {}),
}


def probe() -> int:
    """Import exactly what the pipeline imports, inside the real image.

    `import lm_eval` succeeding while `from lm_eval.models.vllm_causallms import
    VLLM` raises is the gap this closes; a CPU pod runs it before any GPU
    node is scaled out. The class name is `VLLM`, not `VLLMModel` -- a probe
    that asserts the wrong name fails against a perfectly good image.
    """
    import importlib

    checks = [
        ("torch", None), ("transformers", "AutoTokenizer"),
        ("datasets", "load_dataset"), ("peft", "LoraConfig"),
        ("accelerate", None),
        ("trl", "SFTTrainer"), ("trl", "SFTConfig"),
        ("trl", "GRPOConfig"), ("trl", "GRPOTrainer"),
        ("lm_eval", None),
        ("lm_eval.models.vllm_causallms", "VLLM"),
        ("lm_eval.models.huggingface", "HFLM"),
    ]
    failures = []
    for mod, attr in checks:
        try:
            m = importlib.import_module(mod)
            if attr:
                getattr(m, attr)
            print(f"OK   {mod}{'.' + attr if attr else ''}", flush=True)
        except Exception as exc:                       # noqa: BLE001
            failures.append(f"{mod}{'.' + attr if attr else ''}: {type(exc).__name__}: {exc}")
            print(f"FAIL {mod}{'.' + attr if attr else ''}: {type(exc).__name__}: {exc}",
                  flush=True)
    try:
        import torch
        print(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()} "
              f"cuda={torch.version.cuda}", flush=True)
        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability(0)
            print(f"gpu={torch.cuda.get_device_name(0)} sm{cap[0]}{cap[1]} "
                  f"bf16={torch.cuda.is_bf16_supported()}", flush=True)
    except Exception as exc:                           # noqa: BLE001
        failures.append(f"torch probe: {exc}")
    print("PROBE_RESULT:" + ("FAIL" if failures else "PASS"), flush=True)
    for f in failures:
        print("  - " + f, flush=True)
    return 1 if failures else 0


def main() -> int:
    mode = os.environ.get("MODE", "").strip()
    if mode == "probe":
        return probe()
    if mode not in MODES:
        print(f"MODE must be one of {sorted(MODES) + ['probe']}, got {mode!r}", file=sys.stderr)
        return 2
    script, defaults = MODES[mode]
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
    os.environ["MODE"] = mode
    print(f"=== MODE={mode} script={script} ===", flush=True)
    print("env: " + ", ".join(f"{k}={os.environ[k]}" for k in
                              sorted(os.environ) if k.startswith(("LABEL", "OUT", "MODEL_PATH",
                                                                  "RUN_NAME", "MAX_STEPS", "EPOCHS",
                                                                  "LR", "LIMIT"))),
          flush=True)
    sys.argv = [script]
    runpy.run_path(str(ROOT / script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())