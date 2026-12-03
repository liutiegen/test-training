#!/usr/bin/env python3
"""LoRA reinforcement learning (GRPO) of Qwen2.5-7B-Instruct on GSM8K.

Companion to train_sft.py: same base model, same LoRA shape, a verifiable
reward instead of a teacher-forced loss. Two reward functions are summed:

  * format reward  — the completion ends with a `#### <number>` marker;
  * accuracy reward — that number equals the dataset's final answer.

GSM8K is the canonical RLVR task: the answer is checkable, so no reward model
is needed. Training state is written on every exit path, exactly as in SFT.

Note on hardware: GRPO keeps a reference policy and samples 8 completions per
prompt, so it needs materially more VRAM than SFT. On a single 24 GB A10 the
config here is deliberately small (num_generations=4, 256-token completions,
r=8) and uses vLLM-in-TRL when available; if the card cannot hold it, the
trainer raises OOM and the run is reported rather than silently degraded.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import MODEL_PREFIX  # noqa: E402
from common.io_utils import fail, log, stage_model, write_json  # noqa: E402

NUM_RE = re.compile(r"####\s*([-+]?[\d,]*\.?\d+)")
DEFAULT_LOCAL_MODEL = f"/tmp/model/{MODEL_PREFIX}"


def extract_number(text: str) -> str | None:
    matches = NUM_RE.findall(text)
    if not matches:
        return None
    return matches[-1].replace(",", "")


def reward_format(completions, **kwargs) -> list[float]:
    """1.0 when the completion terminates with a parsable #### answer."""
    rewards = []
    for completion in completions:
        text = completion if isinstance(completion, str) else \
            completion[-1]["content"] if isinstance(completion, list) else str(completion)
        rewards.append(1.0 if extract_number(text) is not None else 0.0)
    return rewards


def reward_accuracy(completions, **kwargs) -> list[float]:
    """1.0 when the parsed answer equals the reference answer."""
    answers = kwargs.get("final_answer") or []
    rewards = []
    for completion, gold in zip(completions, answers):
        text = completion if isinstance(completion, str) else \
            completion[-1]["content"] if isinstance(completion, list) else str(completion)
        got = extract_number(text)
        rewards.append(1.0 if got is not None and gold is not None and got == str(gold) else 0.0)
    return rewards


def build_prompt_dataset(parquet: str):
    """GSM8K question + reference answer as a `prompt` column for GRPO."""
    from datasets import load_dataset

    ds = load_dataset("parquet", data_files=parquet, split="train")
    ds = ds.select_columns(["question", "final_answer"])
    ds = ds.map(lambda r: {"prompt": [
        {"role": "system",
         "content": "You are a helpful assistant. Solve the math problem step by step, "
                    "then give the final numeric answer after ####."},
        {"role": "user", "content": r["question"]},
    ]})
    return ds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("MODEL_PATH", f"/data/{MODEL_PREFIX}"))
    ap.add_argument("--dataset-dir", default=os.environ.get("DATASET_DIR", "/data/gsm8k_sft"))
    ap.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", "/output/grpo_lora"))
    ap.add_argument("--run-name", default=os.environ.get("RUN_NAME", "grpo_lora"))
    ap.add_argument("--max-steps", type=int, default=int(os.environ.get("MAX_STEPS", "100")))
    ap.add_argument("--num-generations", type=int, default=int(os.environ.get("NUM_GENERATIONS", "4")))
    ap.add_argument("--max-completion-length", type=int,
                    default=int(os.environ.get("MAX_COMPLETION_LENGTH", "256")))
    ap.add_argument("--use-vllm", default=os.environ.get("USE_VLLM", "false")).lower() == "true"
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"
    started = time.time()
    write_json(status_path, {"run_name": args.run_name, "kind": "grpo_lora",
                             "status": "running",
                             "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    try:
        import torch
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import GRPOConfig, GRPOTrainer

        model_path = stage_model(args.model_path) if str(args.model_path).startswith("/data") \
            else args.model_path
        tok = AutoTokenizer.from_pretrained(model_path)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"

        train_ds = build_prompt_dataset(str(Path(args.dataset_dir) / "train.parquet"))
        log(f"grpo rows: {len(train_ds)}")

        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa",
        )
        peft_cfg = LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none", task_type="CAUSAL_LM",
        )
        cfg = GRPOConfig(
            output_dir="/tmp/grpo_out",
            run_name=args.run_name,
            learning_rate=1e-5,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            num_generations=args.num_generations,
            max_completion_length=args.max_completion_length,
            max_steps=args.max_steps,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            gradient_checkpointing=True,
            use_vllm=args.use_vllm,
            vllm_gpu_memory_utilization=0.3 if args.use_vllm else 0.0,
            temperature=1.0,
            seed=42,
        )
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=[reward_format, reward_accuracy],
            args=cfg,
            train_dataset=train_ds,
            processing_class=tok,
            peft_config=peft_cfg,
        )
        trainer.train()
        adapter_dir = Path("/tmp/grpo_out/adapter")
        trainer.model.save_pretrained(str(adapter_dir))
        from common.io_utils import stage_output_for_upload

        stage_output_for_upload(str(adapter_dir), str(out_dir / "adapter"))
        write_json(status_path, {
            "run_name": args.run_name, "kind": "grpo_lora", "status": "ok",
            "train_metrics": trainer.state.log_history[-1] if trainer.state.log_history else {},
            "elapsed_sec": round(time.time() - started, 1),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        log("GRPO complete")
        return 0
    except BaseException as exc:                        # noqa: BLE001
        fail(str(status_path), args.run_name, exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())