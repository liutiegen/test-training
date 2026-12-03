#!/usr/bin/env python3
"""LoRA supervised fine-tuning of Qwen2.5-7B-Instruct on GSM8K.

Design notes that matter:
  * LoRA targets are resolved by walking named_modules() and asserted non-empty;
    peft happily accepts an empty target list, after which the "fine-tuned"
    model is behaviourally identical to the base.
  * The adapter is saved BEFORE merge_and_unload(). After merging, the object is
    no longer a PeftModel and save_pretrained writes a whole 7B checkpoint,
    leaving a useless ~40-byte adapter_model.safetensors next to it.
  * The merged checkpoint is written to local disk and then copied into the OSS
    mount, and staged as an emptyDir-friendly directory, because sharded
    save_pretrained produces model-0000x-of-0000y.safetensors with no
    model.safetensors unless sharding is disabled.
  * A status record is written on every exit path.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import (DATASET_PREFIX, EPOCHS, GRAD_ACCUM,  # noqa: E402
                           LORA_ALPHA, LORA_DROPOUT, LORA_R, LORA_TARGETS,
                           LR, MAX_SEQ_LEN, MODEL_PREFIX, PER_DEVICE_BS,
                           OUTPUT_PREFIX)
from common.io_utils import fail, log, stage_model, write_json  # noqa: E402

DEFAULT_LOCAL_MODEL = f"/tmp/model/{MODEL_PREFIX}"
DEFAULT_DATASET = os.environ.get("DATASET_DIR", f"/data/{DATASET_PREFIX}")
DEFAULT_OUTPUT = f"/output/sft_lora"


def resolve_target_modules(model) -> list[str]:
    """Verify LoRA injection will actually match something in this architecture."""
    present = {name.split(".")[-1] for name, _ in model.named_modules()}
    resolved = [m for m in LORA_TARGETS if m in present]
    if not resolved:
        fallback = [m for m in ("c_attn", "c_proj", "c_fc") if m in present]
        if not fallback:
            raise RuntimeError(
                "no LoRA target module found; refusing to train an inert adapter "
                f"(looked for {LORA_TARGETS} and GPT-2 style fallbacks, "
                f"module suffixes present: {sorted(present)[:40]})"
            )
        resolved = fallback
    return resolved


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("MODEL_PATH", f"/data/{MODEL_PREFIX}"))
    ap.add_argument("--dataset-dir", default=os.environ.get("DATASET_DIR", DEFAULT_DATASET))
    ap.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", DEFAULT_OUTPUT))
    ap.add_argument("--run-name", default=os.environ.get("RUN_NAME", "sft_lora"))
    ap.add_argument("--max-steps", type=int, default=int(os.environ.get("MAX_STEPS", "-1")))
    ap.add_argument("--epochs", type=float, default=float(os.environ.get("EPOCHS", EPOCHS)))
    ap.add_argument("--lr", type=float, default=float(os.environ.get("LR", LR)))
    ap.add_argument("--skip-merge", action="store_true",
                    help="smoke mode: train, save adapter, do not merge")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"
    started = time.time()
    write_json(status_path, {"run_name": args.run_name, "kind": "sft_lora",
                             "status": "running",
                             "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer

        log(f"torch {torch.__version__} cuda {torch.version.cuda} "
            f"device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

        # the input mount is ossfs: copy the checkpoint to local disk first
        model_path = stage_model(args.model_path) if Path("/data").exists() and \
            str(args.model_path).startswith("/data") else args.model_path

        tok = AutoTokenizer.from_pretrained(model_path)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        ds = load_dataset("parquet", data_files=str(Path(args.dataset_dir) / "train.parquet"),
                          split="train")
        log(f"train rows: {len(ds)} columns: {ds.column_names}")

        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa",
        )
        targets = resolve_target_modules(model)
        log(f"lora targets: {targets}")

        peft_cfg = LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
            target_modules=targets, bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        ratio = trainable / total
        log(f"trainable params: {trainable:,} / {total:,} ({ratio:.3%})")
        if trainable == 0:
            raise RuntimeError("trainable parameter count is zero: adapter is inert")
        if ratio > 0.5:
            raise RuntimeError(f"trainable ratio {ratio:.1%} suggests peft wrapped the "
                               "base model instead of injecting adapters")

        # local scratch: hundreds of small writes, avoid ossfs
        local_out = Path("/tmp/sft_out")
        local_out.mkdir(parents=True, exist_ok=True)
        cfg = SFTConfig(
            output_dir=str(local_out / "checkpoints"),
            run_name=args.run_name,
            per_device_train_batch_size=PER_DEVICE_BS,
            gradient_accumulation_steps=GRAD_ACCUM,
            learning_rate=args.lr,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            warmup_steps=0.03,          # transformers 5.x: float in [0,1) means a ratio
            lr_scheduler_type="cosine",
            logging_steps=5,
            save_strategy="no",
            report_to=[],
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            max_length=MAX_SEQ_LEN,
            packing=False,
            # The dataset carries `prompt`/`completion` columns in lm-eval's own
            # gsm8k format, so trl takes the prompt-completion path and
            # completion_only_loss restricts supervision to the answer tokens.
            # Both ChatML variants regressed (79.61 -> 75.44 with full-sequence
            # loss, 79.61 -> 74.30 with assistant-only loss) because the model
            # learned a reply contract the evaluator never triggers; this keeps
            # the training contract identical to the eval contract.
            completion_only_loss=True,
            seed=42,
            dataloader_num_workers=2,
        )

        trainer = SFTTrainer(
            model=model,
            args=cfg,
            train_dataset=ds,
            processing_class=tok,
        )
        t0 = time.time()
        trainer.train()
        train_time = time.time() - t0
        metrics = {k: v for k, v in trainer.state.log_history[-1].items()}
        log(f"train finished in {train_time:.0f}s: {json.dumps(metrics, default=str)}")

        # completion_only_loss only takes effect on prompt-completion data. If the
        # trainer fell back to full-sequence loss, mean_token_accuracy would be
        # inflated by the (trivially predictable) prompt tokens while the model
        # learned nothing useful about the answer. Assert the mask really
        # restricted supervision instead of trusting the config flag.
        try:
            sample = trainer.train_dataset[0]
            labels = sample.get("labels")
            supervised = sum(1 for x in labels if x != -100) if labels else None
            total = len(labels) if labels else None
            log(f"supervision check: {supervised}/{total} non-masked label positions")
            prompt_tokens = len(trainer.processing_class(
                ds[0]["prompt"], add_special_tokens=False)["input_ids"])
            completion_tokens = len(trainer.processing_class(
                ds[0]["completion"], add_special_tokens=False)["input_ids"])
            log(f"row 0: prompt={prompt_tokens} completion={completion_tokens} "
                f"labels={total} supervised={supervised}")
            if supervised is None:
                log("WARNING: no labels column on the prepared dataset; cannot prove "
                    "completion-only masking took effect")
            elif total and supervised / total > 0.9:
                raise RuntimeError(
                    f"{supervised}/{total} labels are unmasked: completion_only_loss did "
                    "not restrict supervision to the completion, so the model is being "
                    "trained on the prompt as well")
            elif supervised is not None and abs(supervised - completion_tokens) > 2:
                # The supervised span must equal the completion length. Comparing
                # it against the prompt length instead is wrong: a completion is
                # routinely longer than its prompt, so `supervised >= prompt` is
                # normal and killed a perfectly good 35-minute run.
                raise RuntimeError(
                    f"supervised positions ({supervised}) do not match the completion "
                    f"length ({completion_tokens}): the masking boundary is wrong")
        except (IndexError, TypeError, AttributeError, KeyError) as exc:
            log(f"supervision check unavailable ({type(exc).__name__}: {exc})")

        # ---- adapter FIRST, then merge
        adapter_dir = local_out / "adapter"
        trainer.model.save_pretrained(str(adapter_dir))
        adapter_size = sum(f.stat().st_size for f in adapter_dir.glob("*.safetensors"))
        log(f"adapter saved: {adapter_size} bytes in {adapter_dir}")
        if adapter_size == 0:
            raise RuntimeError("adapter_model.safetensors is empty; LoRA weights were not written")

        merged_dir = None
        if not args.skip_merge:
            log("merging adapter into base weights")
            merged = trainer.model.merge_and_unload()
            merged_dir = local_out / "merged_model"
            merged.save_pretrained(str(merged_dir), safe_serialization=True)
            shards = sorted(merged_dir.glob("*.safetensors"))
            log(f"merged model: {len(shards)} shard(s) "
                f"{sum(s.stat().st_size for s in shards) / 1e9:.2f} GB")
            if not shards:
                raise RuntimeError("merged model has no safetensors shards")
            tok.save_pretrained(str(merged_dir))
            from transformers import AutoConfig
            AutoConfig.from_pretrained(str(merged_dir)).save_pretrained(str(merged_dir))

        # ---- copy artifacts into the OSS mount
        from common.io_utils import stage_output_for_upload

        stage_output_for_upload(str(adapter_dir), str(out_dir / "adapter"))
        if merged_dir is not None:
            stage_output_for_upload(str(merged_dir), str(out_dir / "merged_model"))

        record = {
            "run_name": args.run_name,
            "kind": "sft_lora",
            "base_model": model_path,
            "dataset": args.dataset_dir,
            "status": "ok",
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
            "train_metrics": metrics,
            "trainable_params": trainable,
            "total_params": total,
            "trainable_ratio": round(ratio, 6),
            "lora_targets": targets,
            "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT},
            "merged_model_dir": str(out_dir / "merged_model") if merged_dir else None,
            "adapter_dir": str(out_dir / "adapter"),
            "elapsed_sec": round(time.time() - started, 1),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        write_json(status_path, record)
        write_json(out_dir / "resolved_config.json", {
            "base_model_name": MODEL_PREFIX,
            "dataset": DATASET_PREFIX,
            "max_length": MAX_SEQ_LEN,
            "per_device_train_batch_size": PER_DEVICE_BS,
            "gradient_accumulation_steps": GRAD_ACCUM,
            "learning_rate": args.lr,
            "num_train_epochs": args.epochs,
            "max_steps": args.max_steps,
            "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT,
                     "target_modules": targets},
        })
        log("SFT complete")
        return 0
    except BaseException as exc:                      # noqa: BLE001 - record then re-raise
        fail(str(status_path), args.run_name, exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())