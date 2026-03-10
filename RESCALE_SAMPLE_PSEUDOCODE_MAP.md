# `_rescale_sample` 逐行伪代码 ↔ 代码对照（Doris版）

> 文件：`dysco/custom_mixin.py`
> 函数：`_rescale_sample(...)`
> 目的：帮助你把论文 Algorithm 1 精确映射到真实实现。

---

## 0) 函数输入是什么？

- `input_ids`：当前输入 token 序列
- `rescale_config`：DySCO 的超参数（selected_heads/top_k/top_p/strength/decay_factor...）
- `generation_config`：HF 生成配置（max_new_tokens、采样策略等）

---

## 1) 初始化阶段

### 伪代码
```text
read parameters from rescale_config
build template mask (optional)
split input into: prefix + look_back_inputs (teacher forcing warmup)
init cache, counters, logging, past_token_importance
```

### 对应代码（要点）
- 读取配置：`752-761`
- 模板 mask：`763-767`
- 切分输入：`768-775`
- 初始化：`778-809`

### 新手理解
这里先把“真正要做 DySCO 干预的起点”准备好。前面一小段 token 先用 teacher forcing 回放，避免过早干预模板或格式 token。

---

## 2) 主循环骨架

### 伪代码
```text
while sequence not finished:
    prepare_inputs_for_generation()
    if prefill:
        run model once without logits
    elif in context warmup:
        run model with attentions
        aggregate retrieval-head attention
        update past_token_importance with decay
    else:
        do DySCO dynamic rescaling (core)
    update model_kwargs/cache
    sample or teacher-force next token
    append token to input_ids
```

### 对应代码（要点）
- while 主循环：`810`
- prefill：`814-817`
- warmup：`819-837`
- core DySCO：`839-883`
- 采样/拼接：`900+` 到循环末尾

---

## 3) DySCO核心：Aggregation

### 伪代码
```text
speculative pass:
  run forward with output_attentions=True
  do NOT update kv-cache
  optionally early-stop layers up to max selected head layer
importance_t = average attention over selected retrieval heads
importance_t = decay(importance_t, past_importance)
```

### 对应代码（要点）
- speculative pass：`841-849`
- 聚合 selected heads：`850-852`
- 时间平滑：`858`
- 核心函数：`_aggregate_head_attention`（`201-206`）
- 核心函数：`_apply_importance_decay`（`194-198`）

### 新手理解
这个 pass 只做“观察”，不做“真正生成”。
你可以把它当成：先看一眼注意力地图，再决定下一步怎么调注意力。

---

## 4) DySCO核心：Selection

### 伪代码
```text
selected_mask = select_important_tokens(
    importance=past_token_importance,
    method=top_k / top_p / hybrid
)
```

### 对应代码（要点）
- 调用：`861`
- 函数：`_select_important_tokens`（`156-191`）

### 新手理解
- `top_k`：固定选 K 个 token
- `top_p`：按累计概率选“重要质量”
- `hybrid`：先 top-p，再用 top-k 防止选太多

---

## 5) DySCO核心：Rescaling

### 伪代码
```text
intervention_vector = build_intervention_vector(selected_mask, strength)
real pass:
    run forward with attention_logits_intervention_vector
    get logits for next token
```

### 对应代码（要点）
- 构造向量：`862`（dynamic）/`873`（static）
- real pass：`877-882`
- 函数：`_build_intervention_vector`（`123-153`）

### 新手理解（最关键）
`_build_intervention_vector` 会给选中 token 的 attention logit 加上 `log(strength)`。
例如 strength=2，相当于 softmax 后这些 token 相对权重大约 ×2。

---

## 6) 真正注入 attention 的底层位置（跨文件）

在 `custom_modeling_qwen3.py`：
```python
attn_weights = attn_weights + attention_logits_intervention_vector
```

这就是论文“intervene on attention logits”的代码实体。

---

## 7) 为什么要 skip_update_past_key_value？

### 伪代码
```text
if speculative pass updated cache:
    rollback last kv entry
```

### 对应代码
- 触发条件：speculative pass 使用 `skip_update_past_key_value=True`
- 回滚逻辑在 `custom_modeling_qwen3.py`（删掉最后一个 key/value）

### 新手理解
如果不回滚，探测 pass 会污染真实生成的缓存，后续 token 会“走错历史”。

---

## 8) 一个微型例子（帮助直觉）

假设当前上下文有 1000 个 token，DySCO 在某一步：
- 通过 retrieval heads 判断：token #123, #450, #900 最相关
- 选择策略 top_k=3，得到 selected_mask
- strength=2.5 -> 这3个 token 的 logit 加 `log(2.5)`
- real pass 生成下一个 token 时，模型更倾向看这3个位置

如果下一步上下文状态变化，DySCO 会重新选 token（dynamic_rescale=True）。

---

## 9) 你组会可直接说的“函数级总结”

> `_rescale_sample` 的本质是“每个解码步两次前向”：
> 第一次前向只为估计相关性（speculative）；
> 第二次前向带 attention-logit 干预做真实生成（real pass）。
> 这样实现了论文里的动态 token 级注意力重标定。

---

## 10) 建议你下一步怎么读

1. 打开 `custom_mixin.py`，只盯 `839-883`（核心）
2. 再看 `custom_modeling_qwen3.py` 的注入与cache回滚
3. 最后回到论文 Algorithm 1，对照每个变量

读完这三步，你就能把“论文概念”讲成“代码机制”。
