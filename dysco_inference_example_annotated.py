"""
Doris 专用：DySCO 最小可运行示例（逐行注释版）
--------------------------------------------------
这个文件是对 `dysco_inference_example.py` 的“新手解释版本”。
你可以把它当作论文 Algorithm 1 的可执行脚本：

- 先准备输入
- 再构造 RescaleConfig（= 论文里的 DySCO 超参数）
- 最后调用 model.rescale_generate()

重点：
DySCO 不训练，不改模型权重；只在解码时动态干预 attention logits。
"""

import json
import yaml
import torch
from transformers import AutoTokenizer

# 这里导入的是“改过 forward 的 Qwen3 模型类”
# 它支持 attention_logits_intervention_vector 等新参数
from dysco.custom_modeling_qwen3 import RescaleQwen3ForCausalLM

# 这里的 RescaleConfig 对应论文方法中的关键超参数
from dysco.custom_mixin import RescaleConfig


# ===== 1) 路径配置 =====
MODEL_PATH = "models/Qwen3-8B"
DYSCO_CFG_PATH = "dysco_cfgs/qwen3_8b.yaml"


# ===== 2) 加载一条测试数据 =====
# 这个数据集是 path walking（路径推理），用于测试长上下文检索+推理能力
DATA_DIR = "data_eval/longproc/path_walking"
with open(f"{DATA_DIR}/path_walking_16k.json") as f:
    raw = json.load(f)[187]  # 选一条样例

with open(f"{DATA_DIR}/prompts.yaml") as f:
    user_prompt_template = yaml.safe_load(f)["USER_PROMPT"]

# 把上下文图结构 + 起点终点，拼进 prompt
prompt = user_prompt_template.format(
    city_context=raw["context_nl"],
    src_city=raw["question_repr"][0],
    dst_city=raw["question_repr"][1],
)


# ===== 3) 加载 tokenizer 和模型 =====
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = RescaleQwen3ForCausalLM.from_pretrained(
    MODEL_PATH,
    attn_implementation="flash_attention_2",  # 默认用 FA2 提升速度
    device_map="auto",
    torch_dtype=torch.bfloat16,
)


# ===== 4) 读取 DySCO 配置（论文超参数落地） =====
with open(DYSCO_CFG_PATH) as f:
    cfg = yaml.safe_load(f)

# selected_heads 通常是字符串形式，如 "[(21,31),(21,18),...]"
selected_heads = cfg["selected_heads"]
if isinstance(selected_heads, str):
    selected_heads = eval(selected_heads)

# intervention_warmup='auto'：自动推断“生成提示模板”的 token 长度
# 为什么要这个？
# 因为前几步常是模板/角色标记，不希望立即做干预。
intervention_warmup = cfg.get("intervention_warmup", "auto")
if intervention_warmup == "auto":
    dummy = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Hi"}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    dummy_no_gen = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Hi"}],
        tokenize=True,
        add_generation_prompt=False,
        return_tensors="pt",
        enable_thinking=False,
    )
    intervention_warmup = dummy.shape[1] - dummy_no_gen.shape[1]

# 模板 token（如 <|im_start|>system）默认不参与放大，避免“误增强格式 token”
template_sequences = cfg.get("template_sequences", [])
template_sequences = [torch.LongTensor(seq) for seq in template_sequences]

# 构造 DySCO 参数对象：
# - top_k/top_p：选多少 token
# - strength：放大强度（论文 β）
# - decay_factor：历史平滑（论文中的时序动量思想）
rescale_config = RescaleConfig(
    selected_heads=selected_heads,
    top_k=1024,       # 这里演示 top-k；你也可改成 top_p
    top_p=None,
    strength=2.5,
    decay_factor=cfg["decay_factor"],
    context_warmup_steps=cfg.get("context_warmup_steps", 8),
    intervention_warmup_steps=intervention_warmup,
    dynamic_rescale=cfg.get("dynamic_rescale", True),
    template_sequences=template_sequences,
)


# ===== 5) tokenize 输入 =====
messages = [{"role": "user", "content": prompt}]
input_ids = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
    enable_thinking=False,
).to(model.device)

input_len = input_ids.shape[1]
print(f"Input length: {input_len} tokens")


# ===== 6) 运行 DySCO 解码 =====
# 重点：rescale_generate() 是这个仓库新增的生成入口。
# 它会在每一步：
#   Aggregation -> Selection -> Rescaling -> next token
# 并返回 generation_logging（便于观察选择了多少 token 等统计）
generated_ids, generation_logging = model.rescale_generate(
    input_ids,
    rescale_config=rescale_config,
    max_new_tokens=128,
    temperature=0.0,
    do_sample=False,
    pad_token_id=tokenizer.pad_token_id,
)


# ===== 7) 解码并打印输出 =====
output = tokenizer.decode(generated_ids[0][input_len:], skip_special_tokens=True)

print(f"\nSource: {raw['question_repr'][0]}")
print(f"Destination: {raw['question_repr'][1]}")
print(f"\n--- Model output ---\n{output}")
print(f"\n--- DySCO logging ---\n{generation_logging}")

# 你可以重点观察 generation_logging 里：
# - avg_num_token：平均每步选了多少 token 做放大
# - avg_nucleus_mass：top-p 情况下覆盖了多少注意力质量
# 这些指标可以帮助你解释“DySCO在每步到底干了什么”。
