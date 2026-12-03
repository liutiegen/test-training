#!/usr/bin/env python3
"""Project-wide paths, model/dataset identities, and dependency pins.

Single source of truth for the pipeline: k8s manifests, docker builds and the
python entrypoints all read from here so image tag, OSS paths and eval settings
can never drift apart.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- project ids
PROJECT = "test-training"
RESOURCE_GROUP_ID = "rg-aek7jqa2tqukooy"      # rg-task-03

# ---------------------------------------------------------------- OSS layout
OSS_BUCKET = "bucket-training"
OSS_REGION = "cn-shanghai"
OSS_PREFIX = ""                               # bucket root is ours
# internal endpoint works from ACK in cn-shanghai; public elsewhere
OSS_ENDPOINT_INTERNAL = f"https://oss-{OSS_REGION}-internal.aliyuncs.com"
OSS_ENDPOINT_PUBLIC = f"https://oss-{OSS_REGION}.aliyuncs.com"

# inputs (uploaded by the upload job, read-only mount in training pods)
MODEL_PREFIX = "Qwen2.5-7B-Instruct"
DATASET_PREFIX = "gsm8k_sft"                  # train.parquet + build_stats.json
BENCH_CACHE_PREFIX = "bench_hf_cache"         # HF datasets cache for gsm8k test split
# outputs (read-write mount)
OUTPUT_PREFIX = "output"

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
SEED_DATASET = "openai/gsm8k"

# ---------------------------------------------------------------- evaluation
EVAL_TASK = "gsm8k"
EVAL_FEWSHOT = 5
EVAL_METRIC = "exact_match,strict-match"
EVAL_METRIC_STDERR = "exact_match_stderr,strict-match"
EVAL_LIMIT = None                             # full 1319-sample test split

# ---------------------------------------------------------------- training
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"]
MAX_SEQ_LEN = 1024
PER_DEVICE_BS = 2
GRAD_ACCUM = 8
LR = 1e-4
EPOCHS = 1.0

# ---------------------------------------------------------------- image
ACR_REGISTRY = "test-acr-business-registry.cn-shanghai.cr.aliyuncs.com"
ACR_REGISTRY_VPC = "test-acr-business-registry-vpc.cn-shanghai.cr.aliyuncs.com"
ACR_INSTANCE_ID = "cri-49hkfmbw85y3jjt4"
ACR_NAMESPACE = "test-llm-compressor"
ACR_REPO = "repo-training"
ACR_REPO_ID = "crr-p2i8jisoxufmy3qk"
IMAGE_TAG = os.environ.get("TT_IMAGE_TAG", "train-v3")

# cluster provisioned for this run (rg-task-03, cn-shanghai)
CLUSTER_ID = "ca33852a01f67487f86d63e550f1ce6be"
GPU_NODEPOOL_ID = "npae61910ae8dd44679ca366c6935e9728"
NODE_VSWITCH_ID = "vsw-uf6eyrq1mnouquvl05o2b"
POD_VSWITCH_ID = "vsw-uf6vz8eof4qic947xykh1"
VPC_ID = "vpc-uf60rmh8tz5wdtl4kwrdx"
# nodes live in the ACR-linked VPC, so the -vpc endpoint is the right one:
# 37 ms vs 1.07 s to the public host, and the public path throttles a 10 GB pull
# to tens of minutes. Keep ACR_REGISTRY for build-time references only.
IMAGE = f"{ACR_REGISTRY_VPC}/{ACR_NAMESPACE}/{ACR_REPO}:{IMAGE_TAG}"

# ---------------------------------------------------------------- k8s
K8S_NAMESPACE = "tt"
GPU_INSTANCE_TYPE = "ecs.gn7t-c16g1.4xlarge"   # 1x RTX 3090 24G (sm86), 16 vCPU, 94G RAM
# actual label read off a Ready node: gn7t reports RTX 3090, not the marketing
# name "G39"/"A10"; a stale selector leaves every Pod Pending silently.
GPU_NODE_SELECTOR = {"aliyun.accelerator/nvidia_name": "NVIDIA-GeForce-RTX-3090"}


def oss_uri(prefix: str) -> str:
    return f"oss://{OSS_BUCKET}/{prefix}".rstrip("/")


def workspace_root() -> Path:
    """Directory that holds src/ on the image and in the repo."""
    return Path(os.environ.get("TT_ROOT", "/workspace"))