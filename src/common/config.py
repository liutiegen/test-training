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
IMAGE_TAG = os.environ.get("TT_IMAGE_TAG", "train-v1")
IMAGE = f"{ACR_REGISTRY}/{ACR_NAMESPACE}/{ACR_REPO}:{IMAGE_TAG}"

# ---------------------------------------------------------------- k8s
K8S_NAMESPACE = "tt"
GPU_INSTANCE_TYPE = "ecs.gn7i-c16g1.4xlarge"   # 1x A10 24G, 16 vCPU, 60G RAM
GPU_NODE_SELECTOR = {"aliyun.accelerator/nvidia_name": "NVIDIA-A10"}


def oss_uri(prefix: str) -> str:
    return f"oss://{OSS_BUCKET}/{prefix}".rstrip("/")


def workspace_root() -> Path:
    """Directory that holds src/ on the image and in the repo."""
    return Path(os.environ.get("TT_ROOT", "/workspace"))