from unsloth import FastLanguageModel
import torch

# 1. 加载基座模型 + LoRA
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="../models/Qwen3-0.6B",      # 基座模型
    adapter_name="models/sft/qwen3_0.6b_coldstart_reasoning",  # LoRA 路径
    max_seq_length=4096,
    load_in_4bit=False,  # 合并时必须用全精度
    dtype=torch.bfloat16,
)

# 2. 保存为完整模型（合并后的）
model.save_pretrained_merged(
    "models/sft/qwen3-0.6b-sft-merged",  # 输出路径
    tokenizer,
    save_method="merged_16bit",  # 16bit 精度保存
    # save_method="merged_4bit_forced",  # 或者 4bit
)

print("合并完成！")