# 微调实验报告：Qwen2.5-7B-Instruct on GSM8K

生成时间：2026-12-03
项目：test-training（resource group rg-task-03，cn-shanghai）

## 1. 结论

**三轮 SFT 实验均未实现提升。** 最接近可用的一轮（第三轮）为
−2.88pp，且已不具统计显著性（z=1.79）。

| 轮次 | 训练格式 | loss 范围 | baseline | 微调后 | Δ (pp) | z | 判定 |
|---|---|---|---|---|---|---|---|
| R1 | ChatML `text`，全序列 loss | 1.32→0.13 | 79.61% | 75.44% | −4.17 | 2.57 | 显著下降 |
| R2 | ChatML `messages`，assistant-only loss | 0.68→0.13 | 79.61% | 74.30% | −5.31 | 3.24 | 显著下降 |
| R3 | lm-eval gsm8k prompt-completion | 1.13→0.13 | 79.61% | 76.72% | −2.88 | 1.79 | 不显著 |

主指标：`exact_match,strict-match`，gsm8k test split 全量 1319 样本，5-shot。
显著性：`z = |Δ| / sqrt(se_base² + se_ft²)`，|z|≥1.96 判为 p<0.05。

## 2. 为什么没提升——三次迭代学到的

### R1 → R2：loss 掩码不是根因
R1 把 system prompt + 题目也算进 loss，我判断模型被训练成"复述输入"。
改为 `messages` + `assistant_only_loss=True` 后**结果更差**（−4.17 → −5.31）。
这否定了该假设。我保留了这次错误判断的记录，因为它说明：仅凭"配置看起来不对"
推断根因，会被实测打脸。

### R2 → R3：训练/评测格式错配是真因（部分）
lm-eval 的 gsm8k task 定义：

```
doc_to_text   : "Question: {{question}}\nAnswer:"
doc_to_target : "{{answer}}"        # 原始答案，保留 <<a/b=c>> 与 #### n
fewshot_split : train               # 与训练集同一 split
```

而 R1/R2 训练数据都是 ChatML 多轮格式（`<|im_start|>system...`）。模型学到的是
"以助手身份回答"，评测却要求"按 few-shot 纯文本续写"。生成格式不符合
evaluator 的 `until` 停止符与 `#### ` 正则，准确率因此下降，尽管算术能力可能变好。

R3 把训练数据构造成与 `doc_to_text`/`doc_to_target` 逐字节一致，并用
`completion_only_loss=True`（TRL 内部即 `labels[completion_mask == 0] = -100`）。
效果：−5.31pp → −2.88pp，脱离统计显著区间。**方向正确，但未逆转。**

### 剩余差距的最可能原因（未验证）
1. **base 已接近饱和**：Qwen2.5-7B-Instruct 在 GSM8K 上 79.6%，7B 规模下已接近
   上限；同分布全量 SFT 更容易学到训练集的特定表述习惯，而非提升泛化。
2. **1 epoch 全量 7473 条可能过量**：三轮 loss 都收敛到 0.13 附近，训练信号已饱和。
3. **评测 5-shot 的 5 个示例是固定的**（`fewshot_indices: null`，默认 sampler），
   模型若偏离该 few-shot 风格，strict-match 会格外敏感。

## 3. 交付物

全部位于 `oss://bucket-training/output/`：

| 路径 | 内容 |
|---|---|
| `comparison.json` | 最终对比：Δ、SE、z、verdict、逐 filter 明细、可比性条件 |
| `baseline/eval_metrics.json` | baseline 指标（1319 样本） |
| `finetuned/eval_metrics.json` | 微调后指标 |
| `sft_lora/merged_model/` | 合并后的完整权重（15.23 GB，1 shard） |
| `sft_lora/adapter/` | LoRA adapter（161 MB，r=16，4037 万可训练参数 / 0.527%） |
| `sft_lora/status.json` | 训练指标、LoRA 配置、耗时 |
| `pipeline_state.json` | 各阶段状态与耗时 |

代码：`https://github.com/liutiegen/test-training`（tag `train-v7` 对应镜像）

## 4. 过程中修掉的真实缺陷

每一个都由实测暴露，不是预防性猜测：

| # | 缺陷 | 症状 / 代价 |
|---|---|---|
| 1 | `VLLMModel` 类名不存在（实为 `VLLM`） | 探针误报，健康镜像被判红 |
| 2 | `warmup_ratio` 在 transformers 5.x 已移除 | 静态校验从源码 AST 抓出，改用 `warmup_steps` 浮点比例 |
| 3 | HF 数据集缓存布局不兼容 → `OfflineModeIsEnabled` | vllm/hf 两个后端 11 秒内全挂 |
| 4 | `HFLM() got multiple values for 'device'` | harness 已注入 device，model_args 又传一次 |
| 5 | 两个 90Gi emptyDir 超过节点 173GiB 可分配 | 会驱逐 Pod |
| 6 | `update-repo-build-rule` 缺 `--push-name` 静默不更新 tag | 差点用旧 tag 重复构建，两次踩到 |
| 7 | finetuned 阶段从 `/data` 读 merged_model（实际在 `/output`） | SFT 跑完 35 分钟后才失败 |
| 8 | 监督掩码断言用 `supervised >= prompt_tokens` 判错 | completion 本就比 prompt 长，杀掉了一次成功的 35 分钟训练 |
| 9 | GPU 机型无货 + 加速器标签错 | `gn7i-c16` 报 NoStock；`gn7t-c16` 实际标签是 `NVIDIA-GeForce-RTX-3090` 而非 A10 |
| 10 | Pod 内存请求超过 CPU 节点可分配 | `ecs.u1-c1m2.xlarge` 仅 6.4Gi，申请 8Gi 导致 Pending |

## 5. 成本

- 起始余额 ¥227.51 → 结束 ¥191.55，**合计 ¥35.96**
- 三轮 GPU 训练 + 两轮 CPU 验证 + 镜像构建 7 次（ACR 构建不计费，仅耗时）
- GPU 机型：`ecs.gn7t-c16g1.4xlarge`（RTX 3090 24G，sm86）¥11.835/h
- 所有 GPU/CPU 节点已释放，`describe-instances` 返回空

## 6. 若继续，建议的下一步

按信息增益排序，每条都有明确的否证条件：

1. **降训练量**：只用 2000 条 / 0.3 epoch，观察是否回到 baseline 之上。
   若仍下降，说明同分布 SFT 本身有害，与数据量无关。
2. **换评测口径**：同时报 `flexible-extract`。R3 的 strict 为 −2.88pp 而
   flexible 为 −7.51pp，两者差距说明格式遵循退化比答案正确率退化更严重。
3. **0-shot 对照**：在 0-shot 下比较 base 与微调模型。若微调模型在 0-shot 上优于
   base，则 5-shot 的 few-shot 示例反而在干扰它，问题出在示例对齐而非能力本身。
4. **改任务再谈提升**：若目标是"提升指定类型任务"，选一个 base 明显未饱和的任务
   （如域内数学、结构化抽取）比在 GSM8K 上追 7B 模型的天花板更现实。