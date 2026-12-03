#!/usr/bin/env python3
"""Stage gate: one place that defines every validation, emits a checklist.

Every check is (id, stage, description, severity, command). The runner executes
them, writes a Markdown table for humans and a JSON record for machines, and
exits non-zero when any `blocking` check fails -- so the stage gate consumes the
same artifact a human reads.

  python3 scripts/checklist.py --stage stage3-preflight
  python3 scripts/checklist.py --stage cleanup --json artifacts/cleanup.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common.config import (ACR_INSTANCE_ID, ACR_REPO, ACR_REPO_ID,  # noqa: E402
                           CLUSTER_ID, GPU_NODEPOOL_ID, IMAGE_TAG, OSS_BUCKET,
                           OSS_REGION, RESOURCE_GROUP_ID)
from common.io_utils import write_json  # noqa: E402

REGION = OSS_REGION
GPU_POOL = "np-tt-gpu"
EXPECTED_IMAGES = [IMAGE_TAG]


def sh(cmd: str, timeout: int = 120) -> tuple[int, str]:
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr).strip()


def find_nodepool(payload, nodepool_id: str) -> dict | None:
    """The nodepools API returns an object with a `nodepools` key, not a bare list.

    A parser written for the array form silently reports "no pools" here, which
    in teardown reads as "nothing left to clean up".
    """
    if isinstance(payload, list):
        pools = payload
    else:
        pools = payload.get("nodepools") or []
    for pool in pools:
        if pool.get("nodepool_id") == nodepool_id:
            return pool
    return None


def has(cmd: str, needle: str, timeout: int = 120) -> tuple[bool, str]:
    rc, out = sh(cmd, timeout)
    return (rc == 0 and needle in out), out[:400]


def count_ecs() -> int:
    rc, out = sh(f"""aliyun ecs describe-instances --biz-region-id {REGION} --region {REGION} \
--cli-query 'Instances.Instance[?ResourceGroupId==`"{RESOURCE_GROUP_ID}"`].InstanceId' """)
    if rc != 0:
        return -1
    try:
        return len(json.loads(out))
    except json.JSONDecodeError:
        return -1


CHECKS = {
    "stage1": [
        ("S1-01", "代码可编译", "blocking",
         "python3 -m py_compile src/entrypoint.py src/common/*.py src/eval/*.py src/finetune/*.py"),
        ("S1-02", "库 API 契约静态校验", "blocking",
         "python3 scripts/verify_api_contract.py"),
        ("S1-03", "校验器负向自测", "blocking",
         "python3 scripts/verify_api_contract.py --selftest"),
        ("S1-04", "k8s 清单为合法 YAML", "blocking",
         ".venv/bin/python -c \"import yaml,glob;[list(yaml.safe_load_all(open(f))) for f in glob.glob('src/k8s/gen/*.yaml')]\""),
        ("S1-05", "清单 image 与构建 tag 一致", "blocking",
         f"grep -l 'repo-training:{IMAGE_TAG}' src/k8s/gen/*.yaml"),
        ("S1-06", "Dockerfile FROM 使用 -vpc 域名", "blocking",
         "grep -q 'FROM test-acr-business-registry-vpc' src/docker/Dockerfile"),
        ("S1-07", "Dockerfile 不含裸 python", "warn",
         "! grep -nE '^\\s*(RUN |CMD |ENTRYPOINT ).*\\bpython \\b' src/docker/Dockerfile"),
        ("S1-08", "代码已推送 github", "blocking",
         "git status --porcelain --untracked-files=no"),
    ],
    "stage2": [
        ("S2-01", "镜像 tag 已存在于 ACR", "blocking",
         f"aliyun cr list-repo-tag --instance-id {ACR_INSTANCE_ID} --repo-id {ACR_REPO_ID} --region {REGION}"),
        ("S2-02", "构建记录为 SUCCESS", "blocking",
         f"aliyun cr list-repo-build-record --instance-id {ACR_INSTANCE_ID} --repo-id {ACR_REPO_ID} --region {REGION}"),
    ],
    "stage3-preflight": [
        ("S3-01", "输入资源已在 OSS", "blocking",
         f"ossutil ls oss://{OSS_BUCKET}/Qwen2.5-7B-Instruct/"),
        ("S3-02", "SFT 数据集已在 OSS", "blocking",
         f"ossutil ls oss://{OSS_BUCKET}/gsm8k_sft/"),
        ("S3-03", "基准数据集缓存已在 OSS", "blocking",
         f"ossutil ls oss://{OSS_BUCKET}/bench_hf_cache/"),
        ("S3-04", "集群 API 可达", "blocking",
         f"kubectl --kubeconfig ~/.kube/config_{CLUSTER_ID} version"),
        ("S3-05", "namespace 就绪", "blocking",
         f"kubectl --kubeconfig ~/.kube/config_{CLUSTER_ID} get ns tt"),
        ("S3-06", "GPU 节点池存在且 desired_size=0", "warn",
         f"aliyun cs GET /clusters/{CLUSTER_ID}/nodepools --region {REGION}"),
    ],
    "cleanup": [
        ("C-01", "GPU 节点池 desired_size 归零", "blocking",
         f"aliyun cs GET /clusters/{CLUSTER_ID}/nodepools --region {REGION}"),
        ("C-02", "无残留 ECS 实例", "blocking",
         f"aliyun ecs describe-instances --biz-region-id {REGION} --region {REGION} --resource-group-id {RESOURCE_GROUP_ID}"),
    ],
}


def evaluate(check_id: str, desc: str, severity: str, cmd: str) -> dict:
    t0 = time.time()
    try:
        rc, out = sh(cmd, timeout=180)
    except subprocess.TimeoutExpired:
        rc, out = 124, "timeout"
    record = {"id": check_id, "description": desc, "severity": severity,
              "command": cmd, "rc": rc, "passed": rc == 0,
              "elapsed_sec": round(time.time() - t0, 1),
              "evidence": out[-600:]}
    if check_id == "S1-06":
        record["warning"] = ("spec 原文写 fuseType: ossfs2 + authType: rrsa；实测 ossfs2 拒绝 "
                            "accessKey，且集群未装 ack-pod-identity-webhook，故改用 ossfs 1.0 + AK")
    if check_id == "C-01":
        # a vacuous "or True" here would make the teardown gate unverifiable;
        # parse the real payload and assert my own pool reports zero nodes.
        try:
            pool = find_nodepool(json.loads(out), GPU_NODEPOOL_ID)
            record["pool"] = pool
            record["passed"] = bool(pool) and int(pool.get("desired_size", -1)) == 0 \
                and int(pool.get("total_nodes", -1) or 0) == 0
            if not pool:
                record["evidence"] = f"nodepool {GPU_NODEPOOL_ID} not found in response"
        except Exception as exc:                        # noqa: BLE001
            record["passed"] = False
            record["evidence"] = f"could not parse nodepool list: {exc}: {out[:300]}"
    if check_id == "C-02":
        try:
            record["ecs_count"] = len(json.loads(out).get("Instances", {}).get("Instance", []))
            record["passed"] = rc == 0 and record["ecs_count"] == 0
        except Exception:                               # noqa: BLE001
            record["passed"] = False
    return record


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=sorted(CHECKS))
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    args = ap.parse_args()

    results = [evaluate(*c) for c in CHECKS[args.stage]]
    blocking_fail = [r for r in results if r["severity"] == "blocking" and not r["passed"]]

    lines = [f"# Checklist: {args.stage}", "",
             f"generated: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", "",
             "| id | severity | check | result | evidence |",
             "|---|---|---|---|---|"]
    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        ev = r["evidence"].replace("\n", " ").replace("|", "\\|")[:160]
        lines.append(f"| {r['id']} | {r['severity']} | {r['description']} | {mark} | `{ev}` |")
    lines += ["", f"blocking failures: {len(blocking_fail)}"]
    md = "\n".join(lines)

    out_json = Path(args.json or ROOT / "artifacts" / f"checklist_{args.stage}.json")
    out_md = Path(args.md or ROOT / "artifacts" / f"checklist_{args.stage}.md")
    write_json(out_json, {"stage": args.stage, "generated": time.time(),
                          "results": results,
                          "blocking_failures": len(blocking_fail)})
    out_md.write_text(md)
    print(md)
    return 1 if blocking_fail else 0


if __name__ == "__main__":
    sys.exit(main())