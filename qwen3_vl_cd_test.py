import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0' #指定运行测试的显卡

from swift.llm import (
    PtEngine, RequestConfig, safe_snapshot_download,
    get_model_tokenizer, get_template, InferRequest
)
from swift.tuners import Swift

# ==========================
# 模型及LoRA权重路径
# ==========================
base_model = 'Qwen/Qwen3-VL-8B-Instruct'        # 基础模型
lora_checkpoint = '/workspace/output/cd_v3/v0-20260105-081124/checkpoint-5000' #微调之后的检查点路径

# ==========================
# 双时相影像路径
# ==========================
t1_image = '/datasets/SECOND_finetune/change/06708_region33_N.v.g.surface_to_unknown_t1.png'
t2_image = '/datasets/SECOND_finetune/change/06708_region33_N.v.g.surface_to_unknown_t2.png'

# ==========================
# 加载模型和Tokenizer
# ==========================
model, tokenizer = get_model_tokenizer(base_model)
# 加载LoRA权重
model = Swift.from_pretrained(model, lora_checkpoint)

# 获取模板
template_type = model.model_meta.template
system_prompt = "You are a professional assistant for remote sensing change detection."
template = get_template(template_type, tokenizer, default_system=system_prompt)
                                                 
# 构建PtEngine
engine = PtEngine.from_model_template(model, template, max_batch_size=2)

# ==========================
# 推理参数
# ==========================
request_cfg = RequestConfig(max_tokens=512, temperature=0.0)

# ==========================
# 构建推理请求
# ==========================
user_prompt = "<image1><image2>请分析两张影像是否发生土地利用变化，并给出判断结果、变化类型及理由。"


infer_request = InferRequest(
    messages=[{'role': 'user', 'content': user_prompt}],
    images=[t1_image, t2_image]  # 双时相影像
)

resp_list = engine.infer([infer_request], request_cfg)

# 输出结果
response = resp_list[0].choices[0].message.content
print("\n=== 推理结果 ===")
print(response)
