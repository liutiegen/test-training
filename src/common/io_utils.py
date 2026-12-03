#!/usr/bin/env python3
"""Small helpers shared by the train / eval entrypoints."""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def write_json(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(p)          # atomic: readers never see a half-written record


def read_json(path: str | Path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text())


def stage_model(src: str, dst_root: str = "/tmp/model") -> str:
    """Copy a model directory from the (slow) OSS mount onto local disk.

    transformers mmaps the safetensors and stats auxiliary files constantly;
    over ossfs each stat is a network round trip. Copying once is minutes
    faster, and the "already staged?" test accepts any *.safetensors so a
    sharded checkpoint is not re-copied on every run.
    """
    src_p = Path(src)
    dst = Path(dst_root) / src_p.name
    if dst.exists() and any(dst.glob("*.safetensors")):
        log(f"model already staged at {dst}")
        return str(dst)
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for item in src_p.iterdir():
        target = dst / item.name
        if item.is_dir():
            if item.name in (".cache",):
                continue
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    log(f"staged model {src} -> {dst} in {time.time() - t0:.0f}s")
    return str(dst)


def stage_output_for_upload(tmp_dir: str, out_dir: str) -> None:
    """Move a locally-written artifact tree into the OSS mount.

    Writing a 15 GB checkpoint straight into ossfs does many small renames;
    writing to local disk then copying sequentially is markedly faster.
    """
    src = Path(tmp_dir)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    log(f"uploaded {src} -> {dst} in {time.time() - t0:.0f}s")


def fail(status_path: str, label: str, exc: BaseException) -> None:
    """Write the status record on the failure path, then exit non-zero.

    Without this the aggregator cannot tell "failed" from "never ran".
    """
    import traceback

    write_json(status_path, {
        "label": label,
        "status": "error",
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc(),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    log(f"FAILED {label}: {exc}")
    traceback.print_exc()
    sys.exit(1)