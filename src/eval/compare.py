#!/usr/bin/env python3
"""Compare baseline vs post-fine-tune metrics, refusing incomparable inputs.

A before/after delta is meaningless if the few-shot count, sample limit, task
set or dtype changed between the two runs, so a mismatch is a hard failure, not
a warning. Significance comes from the difference of two independent
proportions using the per-metric *_stderr values lm-eval already emits; a delta
that does not clear ~2 standard errors is reported as "not significant", never
as an improvement.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import EVAL_METRIC, EVAL_TASK  # noqa: E402
from common.io_utils import log, read_json, write_json  # noqa: E402

COMPARE_KEYS = ("num_fewshot", "limit", "tasks_requested", "dtype")


def stderr_for(metrics: dict, metric_key: str) -> float | None:
    """lm-eval infixes the suffix: exact_match_stderr,strict-match.

    Iterating `k.removeprefix(metric)` never matches, and endswith("_stderr")
    yields nothing, both of which silently disable the significance test and
    leave every verdict "unknown". Normalise by removing the infix.
    """
    normalised = {k.replace("_stderr", "", 1): v for k, v in metrics.items()}
    if metric_key in normalised and isinstance(normalised[metric_key], (int, float)):
        return float(normalised[metric_key])
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="/output/baseline/eval_metrics.json")
    ap.add_argument("--finetuned", default="/output/finetuned/eval_metrics.json")
    ap.add_argument("--out", default="/output/comparison.json")
    args = ap.parse_args()

    base = read_json(args.baseline)
    ft = read_json(args.finetuned)
    if not base or not ft:
        raise SystemExit(f"missing input: baseline={bool(base)} finetuned={bool(ft)}")

    mismatches = {}
    for key in COMPARE_KEYS:
        if base.get(key) != ft.get(key):
            mismatches[key] = {"baseline": base.get(key), "finetuned": ft.get(key)}
    if mismatches:
        report = {"status": "INCOMPARABLE", "mismatches": mismatches}
        write_json(args.out, report)
        print(json.dumps(report, indent=2))
        return 3

    metric = EVAL_METRIC
    b_m = (base["tasks"].get(EVAL_TASK) or {}).get("metrics", {})
    f_m = (ft["tasks"].get(EVAL_TASK) or {}).get("metrics", {})
    if metric not in b_m or metric not in f_m:
        report = {"status": "METRIC_MISSING", "metric": metric,
                  "baseline_keys": sorted(b_m), "finetuned_keys": sorted(f_m)}
        write_json(args.out, report)
        print(json.dumps(report, indent=2))
        return 4

    before, after = float(b_m[metric]), float(f_m[metric])
    se_b = stderr_for(b_m, metric)
    se_f = stderr_for(f_m, metric)
    delta = after - before
    result = {
        "metric": metric,
        "baseline": before,
        "finetuned": after,
        "delta_pp": round(delta * 100, 3),
        "baseline_stderr": se_b,
        "finetuned_stderr": se_f,
    }
    if se_b is None or se_f is None:
        result["verdict"] = "unknown"
        result["note"] = "stderr missing; significance cannot be established"
    else:
        se = math.sqrt(se_b ** 2 + se_f ** 2)
        z = abs(delta) / se if se > 0 else float("inf")
        result.update({
            "se_diff": round(se, 6),
            "z": round(z, 3),
            "p_lt_0.05": z >= 1.96,
            "p_lt_0.01": z >= 2.576,
            "verdict": ("improved" if delta > 0 else "regressed")
            if z >= 1.96 else "not-significant",
        })

    # every filter lm-eval reports, for a complete picture
    per_filter = {}
    for key, value in b_m.items():
        if isinstance(value, (int, float)) and key in f_m:
            per_filter[key] = {"baseline": value, "finetuned": f_m[key],
                               "delta_pp": round((float(f_m[key]) - float(value)) * 100, 3)}
    result["per_filter"] = per_filter
    result["num_samples"] = {
        "baseline": (base["tasks"].get(EVAL_TASK) or {}).get("num_samples"),
        "finetuned": (ft["tasks"].get(EVAL_TASK) or {}).get("num_samples"),
    }
    result["conditions"] = {k: base.get(k) for k in COMPARE_KEYS}
    result["status"] = "OK"
    write_json(args.out, result)
    log(json.dumps({k: result[k] for k in ("metric", "baseline", "finetuned",
                                          "delta_pp", "z", "verdict")}, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())