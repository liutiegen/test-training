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
        # pass device only ONCE. The harness injects `device` from its global
        # --device default into create_from_arg_obj, so also putting it in
        # --model_args yields
        #   HFLM() got multiple values for keyword argument 'device'
        # which fails in ~10s and looks like an OOM if you only read the phase.
        model_args = f"pretrained={model_path},dtype=auto,batch_size=auto"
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
    ap.add_argument("--limit", type=int,
                    default=int(os.environ["LIMIT"]) if os.environ.get("LIMIT") else EVAL_LIMIT)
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

        # The read-only input mount is ossfs -> copy onto local disk. Any ossfs
        # path needs staging, not just /data: the merged checkpoint lands under
        # /output, and mmapping 15 GB straight off ossfs is far slower.
        if model_path.startswith(("/data", "/output")):
            model_path = stage_model(model_path)
            status["model_path"] = model_path
            write_json(status_path, status)

        # fail loudly if the checkpoint has no weights, before a 10 minute load
        if not any(Path(model_path).glob("*.safetensors")) and \
                not any(Path(model_path).glob("*.bin")):
            raise RuntimeError(f"no weights found under {model_path}")
        AutoTokenizer.from_pretrained(model_path)      # tokenizer sanity, cheap

        backends = [args.backend] if args.backend != "auto" else ["vllm", "hf"]
        # Dataset cache: the offline HF cache layout is version-specific and the
        # one staged in OSS was written by an older `datasets`, so `datasets`
        # could not recognise it and fell back to a Hub lookup ->
        # "Couldn't reach 'openai/gsm8k' on the Hub (OfflineModeIsEnabled)".
        # The node can reach hf-mirror.com (200) but not huggingface.co, so the
        # reliable path is: allow downloads, point HF_ENDPOINT at the mirror,
        # and let `datasets` populate the cache itself. HF_HOME/datasets is the
        # location it actually inspects; HF_DATASETS_CACHE alone is not enough.
        hf_home = Path("/tmp/hf")
        (hf_home / "datasets").mkdir(parents=True, exist_ok=True)
        bench_src = Path("/bench_cache")
        if bench_src.is_dir() and any(bench_src.iterdir()):
            # seed the cache so the mirror is only consulted on a miss
            import shutil as _sh
            t0 = time.time()
            _sh.copytree(bench_src, hf_home / "datasets", dirs_exist_ok=True)
            log(f"seeded dataset cache from /bench_cache in {time.time()-t0:.0f}s")

        env = {
            "HF_HOME": str(hf_home),
            "HF_DATASETS_CACHE": str(hf_home / "datasets"),
            "HF_ENDPOINT": os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "HF_HUB_OFFLINE": "0",
            "HF_DATASETS_OFFLINE": "0",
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