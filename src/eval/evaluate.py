#!/usr/bin/env python3
"""Evaluate any causal-LM checkpoint on GSM8K through one code path.

Baseline and post-fine-tune runs differ only in MODEL_PATH; every eval
parameter is written into the result record so the comparator can refuse
mismatched calibres instead of computing a meaningless delta.

Backend selection: vLLM first (continuous batching amortises decode steps
across the batch, ~18x faster than plain HF generation on a single GPU), with
an automatic fall back to the HF backend if vLLM cannot start.

Usage:
  MODEL_PATH=/data/Qwen2.5-7B-Instruct LABEL=baseline \
    python3 evaluate.py --out-dir /output/baseline
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import (EVAL_FEWSHOT, EVAL_LIMIT,  # noqa: E402
                           EVAL_METRIC, EVAL_TASK, MODEL_PREFIX)
from common.io_utils import fail, log, stage_model, write_json  # noqa: E402


def run_lm_eval(backend: str, model_path: str, out_dir: Path, limit,
                fewshot: int, extra_env: dict) -> tuple[int, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if backend == "vllm":
        model_args = (f"pretrained={model_path},dtype=auto,"
                      f"gpu_memory_utilization=0.85,max_model_len=4096,"
                      f"tensor_parallel_size=1,enforce_eager=False")
    else:
        model_args = (f"pretrained={model_path},dtype=auto,"
                      f"device=cuda:0,parallelize=False")
    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", backend,
        "--model_args", model_args,
        "--tasks", EVAL_TASK,
        "--num_fewshot", str(fewshot),
        "--batch_size", "auto",
        "--output_path", str(out_dir),
        "--seed", "1234",
    ]
    if limit:
        cmd += ["--limit", str(limit)]

    env = {**os.environ, **extra_env}
    log(f"[{backend}] lm_eval: {' '.join(cmd[2:])}")
    with open(out_dir / "lm_eval.stdout.log", "w") as fo, \
            open(out_dir / "lm_eval.stderr.log", "w") as fe:
        proc = subprocess.run(cmd, stdout=fo, stderr=fe, env=env, cwd="/workspace")
    return proc.returncode, {}


def find_result_file(out_dir: Path) -> Path | None:
    cands = sorted(out_dir.rglob("results_*.json"))
    return cands[-1] if cands else None


def extract_metrics(result_json: Path) -> dict:
    data = json.loads(result_json.read_text())
    tasks = {}
    for task_name, payload in (data.get("results") or {}).items():
        tasks[task_name] = {
            "metrics": payload,
            "num_samples": (data.get("n-samples", {}).get(task_name) or {}).get("effective"),
        }
    return {
        "tasks": tasks,
        "configs": data.get("configs") or {},
        "versions": data.get("versions") or {},
        "n_fewshot": data.get("n-shot") or {},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "/output/baseline"))
    ap.add_argument("--label", default=os.environ.get("LABEL", "baseline"))
    ap.add_argument("--backend", default=os.environ.get("BACKEND", "auto"),
                    choices=["auto", "vllm", "hf"])
    ap.add_argument("--limit", type=int, default=EVAL_LIMIT)
    ap.add_argument("--fewshot", type=int, default=EVAL_FEWSHOT)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "eval_status.json"
    started = time.time()
    model_path = os.environ.get("MODEL_PATH", f"/data/{MODEL_PREFIX}")
    status = {"label": args.label, "model_path": model_path, "backend": None,
              "status": "running", "limit": args.limit, "num_fewshot": args.fewshot,
              "tasks_requested": [EVAL_TASK],
              "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(status_path, status)

    try:
        import torch
        from transformers import AutoTokenizer
        log(f"torch {torch.__version__} cuda {torch.version.cuda} "
            f"device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device visible; refusing to run a GPU eval on CPU")

        # the read-only input mount is ossfs -> copy onto local disk
        if model_path.startswith("/data"):
            model_path = stage_model(model_path)
            status["model_path"] = model_path
            write_json(status_path, status)

        # fail loudly if the checkpoint has no weights, before a 10 minute load
        if not any(Path(model_path).glob("*.safetensors")) and \
                not any(Path(model_path).glob("*.bin")):
            raise RuntimeError(f"no weights found under {model_path}")
        AutoTokenizer.from_pretrained(model_path)      # tokenizer sanity, cheap

        backends = [args.backend] if args.backend != "auto" else ["vllm", "hf"]
        # /bench_cache is a read-only OSS mount; `datasets` writes a .lock next
        # to each arrow file and fails on a read-only filesystem. Copy it to
        # local disk once (a few MB) and point the cache at the writable copy.
        bench_src = Path("/bench_cache")
        bench_local = Path("/tmp/bench_cache")
        if bench_src.is_dir() and not bench_local.exists():
            import shutil as _sh
            t0 = time.time()
            _sh.copytree(bench_src, bench_local)
            log(f"copied bench cache {bench_src} -> {bench_local} in {time.time()-t0:.0f}s")
        elif bench_src.is_dir() and bench_local.exists():
            log(f"bench cache already staged at {bench_local}")

        env = {
            "HF_HOME": "/tmp/hf",
            "HF_DATASETS_CACHE": str(bench_local if bench_src.is_dir() else bench_src),
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "PYTHONUNBUFFERED": "1",
        }
        rc, _ = 1, None
        chosen = None
        for backend in backends:
            target = out_dir / backend
            rc, _ = run_lm_eval(backend, model_path, target, args.limit, args.fewshot, env)
            if rc == 0 and find_result_file(target):
                chosen = backend
                break
            log(f"[{backend}] lm_eval exited rc={rc}; "
                f"{'no result file' if rc == 0 else 'trying next backend'}")

        if chosen is None:
            raise RuntimeError(f"all eval backends failed (last rc={rc}); see lm_eval.stderr.log")

        result_json = find_result_file(out_dir / chosen)
        if result_json is None:
            raise RuntimeError(f"lm_eval reported success but wrote no results_*.json in "
                               f"{out_dir / chosen}")
        parsed = extract_metrics(result_json)
        primary = {}
        for task_name, payload in parsed["tasks"].items():
            for key, value in payload["metrics"].items():
                if isinstance(value, (int, float)):
                    primary[f"{task_name}:{key}"] = value

        record = {
            "label": args.label,
            "model_path": model_path,
            "backend": chosen,
            "elapsed_sec": round(time.time() - started, 1),
            "raw_result_file": str(result_json),
            "tasks": parsed["tasks"],
            "tasks_requested": [EVAL_TASK],
            "num_fewshot": {EVAL_TASK: args.fewshot},
            "limit": args.limit,
            "dtype": "auto",
            "primary": primary,
            "status": "ok",
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        write_json(out_dir / "eval_metrics.json", record)
        status.update({"status": "ok", "backend": chosen,
                       "primary": primary,
                       "finished_at": record["finished_at"]})
        write_json(status_path, status)
        log(f"eval done in {record['elapsed_sec']}s: "
            f"{EVAL_TASK} {primary.get(f'{EVAL_TASK}:{EVAL_METRIC}')}")
        return 0
    except BaseException as exc:                       # noqa: BLE001
        fail(str(status_path), args.label, exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())