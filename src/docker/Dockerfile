# One image, several modes (baseline eval / SFT / post-train eval / compare).
#
# Base is a vLLM image that already carries torch 2.14 + CUDA 12.8, synced into
# this ACR instance via the artifact subscription rule. FROM must use the -vpc
# registry host: the ACR build machine sits inside the ACR VPC, and the public
# host fails there with "tls: bad certificate".
#
# Layer order is deliberate: torch-adjacent wheels first (they are the ~2 GB
# layer and change rarely), then the three HF libraries, then this repo's code
# (changes every commit).
FROM test-acr-business-registry-vpc.cn-shanghai.cr.aliyuncs.com/test-llm-compressor/test:v0.34.0

ARG PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple/
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_ENDPOINT=https://hf-mirror.com \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    TOKENIZERS_PARALLELISM=false \
    PATH=/usr/local/bin:$PATH

# The vLLM base ships `python3` only. Do not add a bare `python` shim that
# would hide the absence in later stages; assert it is what we expect instead.
RUN python3 -V && python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

# Qwen2.5 uses a fast tokenizer; vLLM images sometimes omit the pure-python
# fallbacks the trainer and lm-eval need.
RUN pip3 install --no-cache-dir -i ${PIP_INDEX} \
        "transformers==5.22.2" \
        "tokenizers" \
        "sentencepiece" \
        "protobuf" \
        "jinja2" \
        "ninja"

# trl 1.19 pins transformers>=4.56.2 and torch>=2.6 (satisfied by the base);
# lm-eval 0.4.13 needs its [hf] extra for the HFLM fallback backend.
RUN pip3 install --no-cache-dir -i ${PIP_INDEX} \
        "trl==1.19.0" \
        "peft==0.22.0" \
        "accelerate==1.16.0" \
        "datasets==5.2.0" \
        "lm-eval[hf]==0.4.13" \
        "hf_transfer" \
        "safetensors"

# versions are part of the contract; a silent minor bump changes a metric
RUN python3 - <<'PY'
import importlib.metadata as m
want = {"torch": "2.14", "transformers": "5.22", "trl": "1.19", "peft": "0.22",
        "accelerate": "1.16", "lm-eval": "0.4.13", "vllm": "0.34"}
bad = []
for pkg, prefix in want.items():
    try:
        got = m.version(pkg)
    except m.PackageNotFoundError:
        bad.append(f"{pkg}: missing")
        continue
    print(f"{pkg}=={got}")
    if not got.startswith(prefix):
        bad.append(f"{pkg}: expected {prefix}.x, got {got}")
if bad:
    raise SystemExit("dependency assertion failed: " + "; ".join(bad))
PY

# A build-time assertion that imports the deep backend classes the pipeline
# uses. `import lm_eval` succeeding while the vLLM backend class moved is the
# exact gap that otherwise surfaces after a GPU node is already billing.
RUN python3 - <<'PY'
import importlib
for mod, attr in [("trl", "SFTTrainer"), ("trl", "GRPOConfig"),
                  ("peft", "LoraConfig"), ("datasets", "load_dataset"),
                  ("lm_eval", None), ("lm_eval.models.vllm_causallms", "VLLM"),
                  ("lm_eval.models.huggingface", "HFLM")]:
    m = importlib.import_module(mod)
    if attr:
        getattr(m, attr)
    print("import ok:", mod, attr or "")
PY

COPY src/ /workspace/src/
WORKDIR /workspace

# 只读代码挂载点之外的一切都可写
RUN mkdir -p /data /output /bench_cache /tmp/hf

ENTRYPOINT ["python3", "/workspace/src/entrypoint.py"]
CMD []