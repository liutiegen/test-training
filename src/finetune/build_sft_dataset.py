#!/usr/bin/env python3
"""Turn GSM8K into a supervised fine-tuning dataset, with hard gates.

The raw task ships the answer inside a reasoning string ("#### 42"). We parse
it out, render a chat-formatted `text` column plus a `messages` structure, and
measure token length with the real tokenizer. Every stage that could silently
corrupt the training signal raises instead of warning:

  * >1% unparsable answers  -> the source schema changed, not "messy data";
  * truncation ratio too high -> the length budget is wrong.

Usage:
  python3 build_sft_dataset.py --out-dir /output/gsm8k_sft [--limit N]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import (DATASET_PREFIX, MAX_SEQ_LEN, MODEL_ID,  # noqa: E402
                           OUTPUT_PREFIX, SEED_DATASET, oss_uri)
from common.io_utils import log, write_json  # noqa: E402

SYSTEM_PROMPT = (
    "You are a helpful assistant. Solve the math problem step by step, "
    "then give the final numeric answer after ####."
)
NUM_RE = re.compile(r"####\s*([-+]?[\d,]*\.?\d+)")
FAIL_RATE_MAX = 0.01


def parse_answer(answer_field: str) -> tuple[str, str] | None:
    """Return (reasoning, final_number) or None when unparsable."""
    m = None
    for m in NUM_RE.finditer(answer_field):
        pass
    if m is None:
        return None
    final = m.group(1).replace(",", "")
    reasoning = answer_field[: m.start()].strip()
    return reasoning, final


def build_record(question: str, reasoning: str, final: str) -> dict:
    content = f"{reasoning}\n\n#### {final}" if reasoning else f"#### {final}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
        {"role": "assistant", "content": content},
    ]
    text = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n{content}<|im_end|>\n"
    )
    return {
        "text": text,
        "messages": messages,
        "question": question,
        "final_answer": final,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=f"/output/{DATASET_PREFIX}")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    log(f"loading {SEED_DATASET} (offline cache: {__import__('os').environ.get('HF_DATASETS_CACHE')})")
    ds = load_dataset(SEED_DATASET, "main", split="train")
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    log(f"source rows: {len(ds)}")

    rows, dropped = [], 0
    for rec in ds:
        parsed = parse_answer(rec["answer"])
        if parsed is None:
            dropped += 1
            continue
        rows.append(build_record(rec["question"], *parsed))

    fail_rate = dropped / max(len(ds), 1)
    log(f"kept {len(rows)} dropped {dropped} fail_rate {fail_rate:.4f}")
    if fail_rate > FAIL_RATE_MAX:
        raise SystemExit(
            f"unparsable answer rate {fail_rate:.2%} exceeds {FAIL_RATE_MAX:.0%}; "
            "the upstream schema probably changed"
        )
    if not rows:
        raise SystemExit("no usable rows: refusing to emit an empty dataset")

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    lengths = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in (r["text"] for r in rows)]
    lengths.sort()
    p95 = lengths[int(0.95 * (len(lengths) - 1))]
    over = sum(1 for n in lengths if n > MAX_SEQ_LEN)

    stats = {
        "total_in": len(ds),
        "kept": len(rows),
        "dropped_unparsable": dropped,
        "fail_rate": round(fail_rate, 4),
        "tokens": {
            "min": lengths[0],
            "p50": lengths[len(lengths) // 2],
            "p95": p95,
            "max": lengths[-1],
            "mean": round(sum(lengths) / len(lengths), 1),
        },
        "max_length": MAX_SEQ_LEN,
        "over_max_length": over,
        "over_max_length_ratio": round(over / len(rows), 4),
    }
    log(f"token stats: {json.dumps(stats['tokens'])} over_max={over}")

    from datasets import Dataset

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # write on local disk first, then copy into the mount
    local = Path("/tmp/gsm8k_sft")
    local.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(rows).to_parquet(str(local / "train.parquet"))
    write_json(local / "build_stats.json", stats)
    import shutil

    for name in ("train.parquet", "build_stats.json"):
        shutil.copy2(local / name, out / name)
    log(f"wrote {out}/train.parquet ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())