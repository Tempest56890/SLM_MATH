# ============================================
# 数学解答分步 Unsloth LoRA 微调脚本
# 任务: 将解答拆分为独立且完整的步骤
# ============================================

from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
import json
import os

# ============================================
# 1. 模型加载配置
# ============================================

max_seq_length = 8192  # 支持 RoPE 缩放，可自动扩展

# 加载 Qwen3-0.6B 模型和分词器
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="../models/Qwen3-0.6B",
    max_seq_length=max_seq_length,
    load_in_4bit=False,      # 不使用 4-bit 量化（如需节省显存可设为 True）
    load_in_8bit=False,      # 不使用 8-bit 量化
    full_finetuning=False,   # 使用 LoRA 微调
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
)

# ============================================
# 2. LoRA 配置
# ============================================

model = FastLanguageModel.get_peft_model(
    model,
    r=16,                    # LoRA 秩，建议 8-128
    target_modules=[         # 目标模块（Qwen 架构）
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=32,           # LoRA 缩放系数，通常为 2*r
    lora_dropout=0.0,        # Dropout（0 适合小数据集）
    bias="none",             # 偏置训练模式
    use_gradient_checkpointing="unsloth",  # 梯度检查点节省显存
    random_state=3407,
    use_rslora=False,        # 是否使用 Rank-Stabilized LoRA
    loftq_config=None,       # LoftQ 初始化配置
)

# ============================================
# 3. 数据预处理函数
# ============================================

SYSTEM_PROMPT = """将解答拆分为数个独立且完整的步骤，不需要管解答正确与否，也不允许篡改解答的内容。请**仅**返回这些步骤的 JSON 数组，示例['步骤1文本', '步骤2文本', ...]，此外不要返回任何其他内容："""

def format_math_dataset(examples):
    """
    将数据集格式化为对话格式
    输入: question + solution
    输出: segments (JSON 数组格式的步骤列表)
    """
    texts = []
    for i in range(len(examples["question"])):
        question = examples["question"][i]
        solution = examples["solution"][i]
        segments = examples["segments"][i]  # 已经是列表格式
        
        # 构建用户输入
        user_content = f"题目：{question}\n解答：{solution}"
        
        # 构建助手输出（必须是有效的 JSON 数组字符串）
        # 确保 segments 是列表，并转换为 JSON 字符串
        if isinstance(segments, list):
            assistant_content = json.dumps(segments, ensure_ascii=False)
        else:
            assistant_content = segments
        
        # 使用 Qwen3 的 ChatML 格式
        # Qwen3 使用 <|im_start|> 和 <|im_end|> 标记
        text = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_content}<|im_end|>"
        )
        texts.append(text)
    
    return {"text": texts}

def load_and_process_dataset(file_path):
    """
    加载 JSONL 文件并处理格式
    """
    # 加载数据集
    dataset = load_dataset("json", data_files=file_path, split="train")
    
    # 格式化数据集
    dataset = dataset.map(
        format_math_dataset,
        batched=True,
        remove_columns=dataset.column_names,  # 移除原始列，只保留 text
    )
    
    return dataset

# ============================================
# 4. 训练配置
# ============================================

training_args = TrainingArguments(
    # 输出目录
    output_dir="./math_step_splitter_model",
    
    # 训练轮数
    num_train_epochs=3,
    
    # 批次大小配置
    per_device_train_batch_size=1,      # 单设备批次大小
    gradient_accumulation_steps=4,       # 梯度累积步数（有效批次 = 2*4 = 8）
    
    # 学习率配置
    learning_rate=2e-4,                  # LoRA 通常使用较大学习率
    warmup_ratio=0.1,                    # 预热比例
    lr_scheduler_type="cosine",          # 学习率调度器
    
    # 日志和保存配置
    logging_steps=10,
    save_strategy="epoch",               # 每个 epoch 保存
    save_total_limit=3,                  # 最多保留 2 个检查点
    
    # 优化配置
    optim="adamw_8bit",                  # 8-bit AdamW 优化器节省显存
    weight_decay=0.01,
    max_grad_norm=0.3,
    
    # 混合精度训练
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    
    # 其他配置
    seed=3407,
    report_to="none",                    # 不使用 wandb/tensorboard，可改为 "wandb"
    remove_unused_columns=False,
)

# ============================================
# 5. 数据整理器（用于监督微调）
# ============================================

from trl import SFTTrainer, SFTConfig

sft_config = SFTConfig(completion_only_loss=True)



# ============================================
# 6. 主训练流程
# ============================================

def main():
    # 数据集路径（请修改为你的实际路径）
    # dataset_path = "prepared_data/A_seg_pos.jsonl"  # <-- 修改这里
    dataset_path = "../temp_data/seg.jsonl"
    
    print("正在加载和处理数据集...")
    dataset = load_and_process_dataset(dataset_path)
    
    print(f"数据集大小: {len(dataset)}")
    print("示例数据:")
    print(dataset[0]["text"][:500] + "...")
    
    # 初始化 Trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        
        args=training_args,
        packing=False,                   # 不进行序列打包（适合这种结构化任务）
        sft_config=sft_config,
    )
    
    # 开始训练
    print("开始训练...")
    trainer.train()
    
    # 保存最终模型
    print("保存模型...")
    # model.save_pretrained("./math_step_splitter_final")
    # tokenizer.save_pretrained("./math_step_splitter_final")
    model.save_pretrained("./math_step_splitter_temp")
    tokenizer.save_pretrained("./math_step_splitter_temp")
    
    # 保存为 GGUF 格式（可选，用于 llama.cpp/ollama 部署）
    # model.save_pretrained_gguf(
    #     "./math_step_splitter_gguf",
    #     quantization_method="q4_k_m",  # 或 "q8_0", "f16"
    # )
    
    print("训练完成！")

# ============================================
# 7. 推理测试函数（训练后使用）
# ============================================

def inference_test(model, tokenizer, question, solution):
    """
    测试模型推理
    """
    FastLanguageModel.for_inference(model)  # 启用推理优化
    
    user_content = f"题目：{question}\n解答：{solution}"
    
    prompt = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    
    inputs = tokenizer(
        [prompt],
        return_tensors="pt",
        padding=True,
    ).to("cuda")
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=8192,
        temperature=0.1,        # 低温度，更确定性输出
        do_sample=True,
        top_p=0.95,
        eos_token_id=tokenizer.encode("<|im_end|>")[0],
    )
    
    response = tokenizer.batch_decode(outputs, skip_special_tokens=False)[0]
    
    # 提取 assistant 部分
    try:
        assistant_start = response.find("<|im_start|>assistant\n") + len("<|im_start|>assistant\n")
        assistant_end = response.find("<|im_end|>", assistant_start)
        result = response[assistant_start:assistant_end].strip()
        
        # 尝试解析 JSON
        steps = json.loads(result)
        return steps
    except Exception as e:
        print(f"解析错误: {e}")
        return result

# ============================================
# 8. 运行
# ============================================

if __name__ == "__main__":
    main()
    
    # 训练完成后可取消注释进行测试
    # test_question = "设函数 $f: \\mathbf{R} \\rightarrow \\mathbf{R}$，定义 $f(x) = x^2$。求该函数的定义域和值域，并判断值域中的元素 $y$ 的原像是否唯一。"
    # test_solution = "函数 $f(x) = x^2$ 是一个实值函数，其自变量 $x$ 可取所有实数..."
    # result = inference_test(model, tokenizer, test_question, test_solution)
    # print(result)