# DySCO 论文对照代码精读（新手友好版）

> 分支：`doris/annotated-dysco-guide`
> 目标：把论文里的每一步（Aggregation / Selection / Rescaling）精确对应到代码位置，并解释“为什么这样写”。

---

## 0. 先看哪里（阅读顺序）

1. `dysco_inference_example_annotated.py`（一眼看懂怎么跑）
2. `dysco/custom_mixin.py` 里的 `_rescale_sample`（算法主循环）
3. `dysco/custom_modeling_qwen3.py`（真正把干预加到 attention logits 的地方）
4. `dysco_cfgs/qwen3_8b.yaml`（超参数落地）

---

## 1. 论文 Algorithm 1 对照代码

### Step A: Aggregation（聚合检索头）
- 代码入口：`dysco/custom_mixin.py::_rescale_sample`
- 核心行：
  - speculative pass 拿注意力：`outputs = model_forward(... output_attentions=True, skip_update_past_key_value=True, layer_early_stopping=max_selected_layer)`
  - 聚合 selected heads：`cur_token_importance = _aggregate_head_attention(attention_peak, selected_heads)`

### Step B: Selection（选重要 token）
- 核心函数：`_select_important_tokens(...)`
- 支持 3 种选择：
  - `top_k`
  - `top_percentile`（top-p / nucleus）
  - `hybrid`

### Step C: Rescaling（干预 attention logits）
- 构造干预向量：`_build_intervention_vector(...)`
- 应用干预：`model_forward(... attention_logits_intervention_vector=...)`
- 真正落点（Qwen3实现）：`dysco/custom_modeling_qwen3.py` 中
  - `attn_weights = attn_weights + attention_logits_intervention_vector`

---

## 2. 关键超参数（论文符号 -> 代码参数）

- 论文 `β`（放大强度） -> 代码 `strength`
- 论文 `γ`（历史平滑） -> 代码 `decay_factor`
- 论文 `top-p` -> 代码 `top_p`
- 论文 `H*`（retrieval heads） -> 代码 `selected_heads`

配置样例在：`dysco_cfgs/qwen3_8b.yaml`

---

## 3. 为什么需要 speculative pass？

因为 DySCO 每步要“先看 attention，再生成 token”。

如果直接在一次 pass 里做，会遇到两个问题：
1. 还没拿到 relevance，就没法构造 intervention vector；
2. 如果 speculative pass 更新了 KV cache，真实生成时 cache 会错位。

所以代码做法是：
- speculative pass：`skip_update_past_key_value=True`
- 然后回滚/不污染 cache
- real pass：带 intervention vector 真正生成

---

## 4. 新手最容易混淆的 5 个点

1. **DySCO 不训练模型参数**：只改 decoding 过程。
2. **干预的是 logits，不是 hidden states**。
3. **selected_heads 不是自动在线发现**，通常来自预先配置。
4. **dynamic_rescale=True** 表示每一步都重新选 token；False 则更静态。
5. **template token 默认不放大**（通过模板 mask 避免把 system/user 标记当证据）。

---

## 5. 最小复现实验建议（你汇报可讲）

- 数据：`path_walking_16k`
- 模型：`Qwen3-8B`
- 对比：Vanilla vs DySCO
- 指标：Accuracy
- 关注：
  - `strength` 从 1.5/2.0/2.5 扫描
  - `top_k` 与 `top_p` 的变化
  - 是否出现“过度放大错误 token”

---

## 6. 你讲组会时可以用的一句话

> DySCO 本质是一个“解码期注意力控制器”：每步用 retrieval heads 估计相关 token，再把这些 token 的 attention logits 做选择性放大，以小额推理开销换取长上下文推理准确率提升。
