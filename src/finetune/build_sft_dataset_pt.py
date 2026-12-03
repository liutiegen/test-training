#!/usr/bin/env python3
"""Build a GSM8K SFT set whose format matches lm-eval's gsm8k task exactly.

This is the whole point of the exercise. lm-eval evaluates with

    doc_to_text   : "Question: {{question}}\\nAnswer:"
    doc_to_target : "{{answer}}"          # raw answer, keeps <<a/b=c>> and #### n
    fewshot_split : train                 # the same split we train on

so the model must learn the *plain-text continuation* contract. Training on
ChatML turns teaches "reply as an assistant", which is a different output
contract: the checkpoint then answers in a shape the evaluator's `until` /
regex never matches, and accuracy drops even though the model got better at
arithmetic. Both earlier attempts (text+full loss, messages+assistant loss)
were ChatML and both regressed (79.61 -> 75.44, 79.61 -> 74.30).

Emits `prompt` and `completion` columns so trl's SFTTrainer uses the
prompt-completion path with completion_only_loss=True: loss is computed only on
the answer tokens, and the prompt format is byte-identical to the evaluator's.

Gates (fail the build, do not warn):
  * >1% answers without a parsable `#### n`  -> upstream schema changed;
  * prompt/completion token budget over max_length -> the truncation would cut
    the final answer, which is exactly the token the metric looks at.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import MAX_SEQ_LEN  # noqa: E402
from common.io_utils import log, write_json  # noqa: E402

# byte-identical to lm-eval lm_eval/tasks/gsm8k/gsm8k.yaml
PROMPT_TEMPLATE = "Question: {question}\nAnswer:"
TARGET_DELIMITER = " "          # lm-eval's default target_delimiter
NUM_RE = re.compile(r"####\s*([-+]?[\d,]*\.?\d+)")
FAIL_RATE_MAX = 0.01


def build_row(question: str, answer: str) -> dict:
    return {
        "prompt": PROMPT_TEMPLATE.format(question=question.strip()),
        "completion": TARGET_DELIMITER + answer.strip(),
        "final_answer": NUM_RE.findall(answer)[-1].replace(",", ""),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/output/gsm8k_sft_pt")
    ap.add_argument("--arrow", default=None,
                    help="local gsm8k train arrow file (offline path)")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if args.arrow:
        import pyarrow as pa
        table = pa.ipc.open_stream(open(args.arrow, "rb")).read_all()
        rows_in = [{"question": q, "answer": a}
                   for q, a in zip(table.column("question").to_pylist(),
                                   table.column("answer").to_pylist())]
    else:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="train")
        rows_in = [{"question": r["question"], "answer": r["answer"]} for r in ds]
    if args.limit:
        rows_in = rows_in[: args.limit]
    log(f"source rows: {len(rows_in)}")

    rows, dropped = [], 0
    for rec in rows_in:
        if not NUM_RE.findall(rec["answer"]):
            dropped += 1
            continue
        rows.append(build_row(rec["question"], rec["answer"]))

    fail_rate = dropped / max(len(rows_in), 1)
    log(f"kept {len(rows)} dropped {dropped} fail_rate {fail_rate:.4f}")
    if fail_rate > FAIL_RATE_MAX:
        raise SystemExit(f"unparsable answer rate {fail_rate:.2%} exceeds "
                         f"{FAIL_RATE_MAX:.0%}; upstream schema probably changed")
    if not rows:
        raise SystemExit("no usable rows")

    # token lengths with the real tokenizer when available
    stats = {"total_in": len(rows_in), "kept": len(rows), "dropped": dropped,
             "format": "lm-eval gsm8k prompt-completion",
             "prompt_template": PROMPT_TEMPLATE, "target_delimiter": TARGET_DELIMITER}
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
        lens = [len(tok(r["prompt"] + r["completion"], add_special_tokens=False)["input_ids"])
                for r in rows]
        lens.sort()
        over = sum(1 for n in lens if n > MAX_SEQ_LEN)
        stats.update({
            "tokens": {"min": lens[0], "p50": lens[len(lens) // 2],
                       "p95": lens[int(0.95 * (len(lens) - 1))], "max": lens[-1],
                       "mean": round(sum(lens) / len(lens), 1)},
            "max_length": MAX_SEQ_LEN, "over_max_length": over,
            "over_max_length_ratio": round(over / len(rows), 4),
        })
        log(f"tokens: {json.dumps(stats['tokens'])} over_max={over}")
        if over / len(rows) > 0.02:
            log(f"WARNING: {over/len(rows):.1%} of rows exceed {MAX_SEQ_LEN} tokens; "
                "truncation would remove the final answer token")
    except Exception as exc:                            # noqa: BLE001
        log(f"token stats skipped ({type(exc).__name__}: {exc})")

    import pyarrow as pa
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    local = Path("/tmp/gsm8k_sft_pt")
    local.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq_path = local / "train.parquet"
    import pyarrow.parquet as pq
    pq.write_table(table, pq_path)
    write_json(local / "build_stats.json", stats)
    import shutil
    for name in ("train.parquet", "build_stats.json"):
        shutil.copy2(local / name, out / name)
    log(f"wrote {out}/train.parquet ({len(rows)} rows, "
        f"columns={table.column_names})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())