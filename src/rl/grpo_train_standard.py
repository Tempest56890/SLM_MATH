# src/rl/grpo_train_standard.py
import os
import sys
import json
import argparse
from typing import List

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import GRPOConfig, GRPOTrainer

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from configs.reward_config import RewardConfig
from src.reward.reward_pipeline import RewardPipeline

PIPELINE = None


def get_text_from_completion_obj(completion_obj):
    if isinstance(completion_obj, str):
        return completion_obj
    if isinstance(completion_obj, list):
        if len(completion_obj) == 0:
            return ""
        if isinstance(completion_obj[0], dict):
            return completion_obj[0].get("content", "")
        return str(completion_obj[0])
    if isinstance(completion_obj, dict):
        return completion_obj.get("content", "")
    return str(completion_obj)


def build_reward_func():
    def reward_func(prompts, completions, ground_truth, has_ground_truth, question=None, answer_type=None, **kwargs):
        rewards = []
        for i, comp in enumerate(completions):
            completion_text = get_text_from_completion_obj(comp)
            q = question[i] if question is not None else prompts[i][-1]["content"]
            gt = ground_truth[i] if ground_truth is not None else None
            hgt = has_ground_truth[i] if has_ground_truth is not None else (gt is not None)

            out = PIPELINE.compute_reward(
                question=q,
                completion=completion_text,
                ground_truth=gt,
                has_ground_truth=hgt,
            )
            rewards.append(float(out["reward"]))
        return rewards
    return reward_func


def main():
    global PIPELINE

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prm-model-path", required=True)
    parser.add_argument("--prm-device", default="cuda")
    parser.add_argument("--prm-max-length", type=int, default=8192)
    parser.add_argument("--prm-pad-offset", type=int, default=0)
    parser.add_argument("--prm-batch-size", type=int, default=1)
    parser.add_argument("--prm-aggregation", default="mean", choices=["mean", "min", "last", "weighted_mean"])
    parser.add_argument("--max-seq-length", type=int, default=32768)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-prompt-length", type=int, default=1024)
    parser.add_argument("--max-completion-length", type=int, default=31740)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--beta", type=float, default=0.001)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    reward_cfg = RewardConfig(
        prm_model_path=args.prm_model_path,
        prm_device=args.prm_device,
        prm_max_length=args.prm_max_length,
        prm_pad_offset=args.prm_pad_offset,
        prm_batch_size=args.prm_batch_size,
        prm_aggregation=args.prm_aggregation,
    )
    PIPELINE = RewardPipeline(reward_cfg)

    print("[INFO] Loading RL dataset...")
    dataset = load_dataset("json", data_files=args.dataset, split="train")
    print(f"[INFO] dataset size = {len(dataset)}")

    print("[INFO] Loading model with standard HuggingFace...")
    
    # 标准加载方式，不使用 Unsloth
    quantization_config = None
    if args.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
        quantization_config=quantization_config,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    
    # 设置 padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id

    # 应用 LoRA
    print("[INFO] Applying LoRA...")
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    reward_func = build_reward_func()

    # 根据 TRL 最新版 API 调整参数
    training_args = GRPOConfig(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_generations=args.num_generations,
        generation_batch_size=args.num_generations,  # 关键修复
        max_completion_length=args.max_completion_length,
        max_steps=args.max_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=50,
        beta=args.beta,
        optim="adamw_torch",
        warmup_steps=max(1, int(args.max_steps * 0.1)),  # 替换 warmup_ratio
        lr_scheduler_type="cosine",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
        loss_type="grpo",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_func],
        args=training_args,
        train_dataset=dataset,
    )

    print("[INFO] Start GRPO training...")
    trainer.train()

    print("[INFO] Saving model...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("[INFO] Done.")


if __name__ == "__main__":
    main()