#!/usr/bin/env python3
"""Drive baseline -> SFT -> post-train eval -> compare inside one Pod.

Why one Pod instead of three Jobs: each Job needs its own GPU node to schedule,
and a GPU instance bills whether or not a Pod is on it. Running the three phases
sequentially in one container means exactly one GPU node exists for exactly the
duration of the sequence, and a failure mid-way stops the rest immediately
instead of leaving a queued Job behind.

Sequence is sequential on purpose: the post-train eval needs the merged
checkpoint that SFT produces, and re-running a full baseline because SFT died
is pure waste.

Exit codes: 0 all phases ok, 10 baseline failed, 11 sft failed,
12 post-train eval failed, 13 compare failed.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.config import EVAL_TASK  # noqa: E402
from common.io_utils import log, write_json  # noqa: E402

SRC = Path("/workspace/src")
STATE = Path("/output/pipeline_state.json")
PHASES = [
    ("baseline", 10, ["/workspace/src/eval/evaluate.py"], {
        "LABEL": "baseline", "OUT_DIR": "/output/baseline",
        "MODEL_PATH": "/data/Qwen2.5-7B-Instruct",
    }),
    ("sft", 11, ["/workspace/src/finetune/train_sft.py"], {
        "RUN_NAME": "sft_lora", "OUTPUT_DIR": "/output/sft_lora",
        "MODEL_PATH": "/data/Qwen2.5-7B-Instruct",
        # prompt/completion columns in lm-eval's own gsm8k format, so the
        # training contract matches the evaluation contract byte for byte
        "DATASET_DIR": "/data/gsm8k_sft_pt",
    }),
    ("finetuned", 12, ["/workspace/src/eval/evaluate.py"], {
        "LABEL": "finetuned", "OUT_DIR": "/output/finetuned",
        # The merged checkpoint lives under /output (that is where SFT wrote it),
        # not under /data. Pointing at /data/sft_lora/merged_model raises
        # FileNotFoundError 3.6s into the phase -- after the ~35 min of training
        # that produced the model. Both /data and /output are ossfs mounts, so
        # the staging copy still applies.
        "MODEL_PATH": "/output/sft_lora/merged_model",
    }),
    ("compare", 13, ["/workspace/src/eval/compare.py"], {}),
]


def record(phase: str, status: str, **extra) -> None:
    state = {}
    if STATE.exists():
        try:
            state = json.loads(STATE.read_text())
        except json.JSONDecodeError:
            state = {}
    state.setdefault("phases", {})[phase] = {
        "status": status,
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **extra,
    }
    write_json(STATE, state)


def main() -> int:
    only = os.environ.get("PHASES", "").strip()
    wanted = {p.strip() for p in only.split(",") if p.strip()} or None
    started = time.time()
    record("pipeline", "running", started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                          time.gmtime()))
    for name, code, argv, env_extra in PHASES:
        if wanted and name not in wanted:
            log(f"skip {name} (PHASES={only})")
            continue
        log(f"===== phase {name}: {' '.join(argv)} =====")
        log("env: " + json.dumps(env_extra))
        t0 = time.time()
        env = {**os.environ, **env_extra}
        proc = subprocess.run([sys.executable, *argv], env=env, cwd="/workspace")
        elapsed = round(time.time() - t0, 1)
        if proc.returncode != 0:
            record(name, "failed", rc=proc.returncode, elapsed_sec=elapsed)
            record("pipeline", "failed", failed_phase=name, rc=proc.returncode,
                   elapsed_sec=round(time.time() - started, 1))
            log(f"phase {name} FAILED rc={proc.returncode} after {elapsed}s; stopping")
            return code
        record(name, "ok", elapsed_sec=elapsed)
        log(f"phase {name} ok in {elapsed}s")

    record("pipeline", "ok", elapsed_sec=round(time.time() - started, 1))
    log(f"all phases complete in {round(time.time() - started, 1)}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())