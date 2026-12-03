# Checklist: stage1

generated: 2026-12-03T11:08:04Z

| id | severity | check | result | evidence |
|---|---|---|---|---|
| S1-01 | blocking | 代码可编译 | PASS | `` |
| S1-02 | blocking | 库 API 契约静态校验 | PASS | `checked /root/test_training/src/finetune/train_sft.py: 0 problem(s) checked /root/test_training/src/finetune/train_grpo.py: 0 problem(s) checked /root/test_trai` |
| S1-03 | blocking | 校验器负向自测 | PASS | `checked /root/.hermes/cache/scratch/tmpais89cvz/fixture_bad.py: 2 problem(s)   FAIL fixture_bad.py:4 SFTConfig(definitively_not_a_field=...) not a declared fiel` |
| S1-04 | blocking | k8s 清单为合法 YAML | PASS | `` |
| S1-05 | blocking | 清单 image 与构建 tag 一致 | PASS | `src/k8s/gen/tt-baseline.yaml src/k8s/gen/tt-finetuned.yaml src/k8s/gen/tt-pipeline.yaml src/k8s/gen/tt-probe.yaml src/k8s/gen/tt-sft.yaml` |
| S1-06 | blocking | Dockerfile FROM 使用 -vpc 域名 | PASS | `` |
| S1-07 | warn | Dockerfile 不含裸 python | PASS | `` |
| S1-08 | blocking | 代码已推送 github | PASS | `M scripts/gen_manifests.py  M src/common/config.py  M src/k8s/gen/tt-baseline.yaml  M src/k8s/gen/tt-finetuned.yaml  M src/k8s/gen/tt-pipeline.yaml  M src/k8s/g` |

blocking failures: 0