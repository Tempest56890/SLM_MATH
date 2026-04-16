# src/eval/eval_math_unsloth.py
import os
import sys
import json
import re
import math
import argparse
from typing import List, Dict, Any, Optional

import torch
from tqdm import tqdm

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

# 使用Unsloth替代标准Transformers
from unsloth import FastLanguageModel
from unsloth import is_bfloat16_supported


# =========================
# 与训练保持一致的 system prompt
# =========================
SYSTEM_PROMPT = """Your role as a mathematical assistant involves thoroughly exploring questions through a systematic long thinking process before providing the final precise and accurate solutions. 
This requires engaging in a comprehensive cycle of analysis, summarization, exploration, reassessment, reflection, backtracing, and iteration to develop a well-considered thinking process. 

Please structure your response into two main sections: Thought and Solution. 

In the Thought section, each step should include detailed considerations such as analyzing questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps.

In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. 
The solution should remain a logical, accurate, concise expression style and detail necessary steps needed to reach the conclusion.

Requirements:
1. In the Thought section, detail your reasoning process using the specified format: <think> {thought with steps separated by two newline characters} </think>. (That is, put your internal reasoning inside <think> and </think> tag)
2. The Solution section should be after the Thought section. (That is, being after </think>)
3. Use two newline characters to separate major reasoning steps in the Solution section.
4. After the Solution section, put the final answer within \\boxed{} inside <SOLUTION> and </SOLUTION>.

Now, try to solve user's question through the above guidelines.
"""


# =========================
# 数据读写
# =========================
def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def dump_jsonl(data: List[Dict[str, Any]], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        for x in data:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


# =========================
# 答案提取（与训练时完全一致的逻辑）
# =========================
def extract_between_tags(text: str, start_tag: str, end_tag: str) -> Optional[str]:
    if text is None:
        return None
    pattern = re.escape(start_tag) + r"(.*?)" + re.escape(end_tag)
    m = re.search(pattern, text, flags=re.DOTALL)
    if not m:
        return None
    ans = m.group(1).strip()
    return ans if ans else None


def extract_last_boxed(text: str) -> Optional[str]:
    if text is None:
        return None

    matches = []
    key = r"\boxed{"
    start = 0
    while True:
        idx = text.find(key, start)
        if idx == -1:
            break
        i = idx + len(key)
        depth = 1
        content_start = i
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            content = text[content_start:i - 1].strip()
            if content:
                matches.append(content)
            start = i
        else:
            break

    if not matches:
        return None
    return matches[-1].strip()


def extract_hash_answer(text: str) -> Optional[str]:
    if text is None:
        return None
    matches = re.findall(r"####\s*(.+)", text)
    if not matches:
        return None
    ans = matches[-1].strip()
    return ans if ans else None


def extract_answer(text: str) -> Dict[str, Optional[str]]:
    for mode in ["solution_tag", "boxed", "hash"]:
        if mode == "solution_tag":
            ans = extract_between_tags(text, "<SOLUTION>", "</SOLUTION>")
        elif mode == "boxed":
            ans = extract_last_boxed(text)
        elif mode == "hash":
            ans = extract_hash_answer(text)
        else:
            ans = None

        if ans is not None and ans.strip():
            return {"answer": ans.strip(), "mode": mode}

    return {"answer": None, "mode": None}


# =========================
# 答案格式处理：确保被 \boxed{} 包裹
# =========================
def ensure_boxed_answer(text: str) -> str:
    """
    检查答案是否已经被 \\boxed{} 包裹，如果没有则添加。
    支持嵌套的大括号。
    """
    if text is None:
        return "\\boxed{}"
    
    text = text.strip()
    
    # 检查是否已经被 \boxed{...} 包裹
    # 使用正则表达式匹配最外层的 \boxed{...}
    boxed_pattern = r"^\\boxed\{"
    if re.match(boxed_pattern, text):
        # 检查是否有对应的闭合括号
        # 从 \boxed{ 后开始计算大括号深度
        prefix = r"\boxed{"
        start_idx = len(prefix)
        if start_idx < len(text):
            depth = 1
            i = start_idx
            while i < len(text) and depth > 0:
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    depth -= 1
                i += 1
            
            # 如果深度为0且已经到字符串末尾，说明已经是完整的 \boxed{...}
            if depth == 0 and i == len(text):
                return text
    
    # 如果没有被 \boxed{} 包裹，则添加
    # 注意：如果内部有未转义的 }，需要确保不会破坏结构
    # 简单处理：如果内部有未转义的 }，可能需要转义，但通常答案内容不会包含单独的 }
    return f"\\boxed{{{text}}}"


# =========================
# Math Verify 封装
# =========================
class MathVerifierWrapper:
    def __init__(self, use_math_verify: bool = True):
        self.use_math_verify = use_math_verify
        self.available = False
        self.parse = None
        self.verify = None

        if use_math_verify:
            try:
                from math_verify import parse, verify
                self.parse = parse
                self.verify = verify
                self.available = True
            except Exception:
                self.available = False

    def is_correct(self, gold: str, pred: str) -> bool:
        if gold is None or pred is None:
            return False

        gold = gold.strip()
        pred = pred.strip()

        if self.available:
            try:
                g = self.parse(gold)
                p = self.parse(pred)
                if g == [] or p == []:
                    return Gold == pred
                return bool(self.verify(g, p))
            except Exception:
                pass

        return gold == pred


# =========================
# 构造 prompt（关键：与训练时完全一致）
# =========================
def build_messages(problem: str):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": problem},
    ]


def apply_chat_template(tokenizer, messages, add_generation_prompt=True):
    """
    强制使用与训练时完全一致的手动拼接格式
    不使用 tokenizer.apply_chat_template，避免训推不一致
    """
    
    text = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        text += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    if add_generation_prompt:
        text += "<|im_start|>assistant\n"
    return text


# =========================
# 模型加载（Unsloth优化版本）
# =========================
def load_model_and_tokenizer(model_path: str, device_map: str = "auto"):
    """
    使用Unsloth的FastLanguageModel加载，支持2x加速
    兼容：
    1. LoRA adapter 目录
    2. merge 后普通 HF 模型目录
    """
    # 使用Unsloth的FastLanguageModel替代AutoModelForCausalLM
    dtype = torch.bfloat16 if is_bfloat16_supported() else torch.float16
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=32768,  # 根据你的训练配置调整
        dtype=dtype,
        load_in_4bit=False,  # 节省显存
    )
    
    # 准备推理（2x加速）
    FastLanguageModel.for_inference(model)
    
    return model, tokenizer


# =========================
# 生成（Unsloth优化）
# =========================
@torch.no_grad()
def generate_one(
    model,
    tokenizer,
    problem: str,
    max_new_tokens: int = 32768,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> str:
    messages = build_messages(problem)
    prompt_text = apply_chat_template(tokenizer, messages, add_generation_prompt=True)

    # Unsloth使用相同的generate接口
    inputs = tokenizer(prompt_text, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    do_sample = temperature > 0.0

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=top_p if do_sample else None,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return text.strip()


# =========================
# 单条评测（保持与训练一致）
# =========================
def evaluate_one(model, tokenizer, verifier, sample, max_new_tokens, temperature, top_p):
    problem = sample["problem"]
    # 对 gold answer 进行 \boxed{} 包裹处理
    raw_gold = sample["answer"]
    gold = ensure_boxed_answer(raw_gold)

    raw_output = generate_one(
        model=model,
        tokenizer=tokenizer,
        problem=problem,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )

    ext = extract_answer(raw_output)
    pred = ext["answer"]
    mode = ext["mode"]

    correct = verifier.is_correct(gold, pred)

    return {
        "problem": problem,
        "gold_answer": gold,
        "raw_gold_answer": raw_gold,  # 保留原始 gold answer 用于调试
        "raw_output": raw_output,
        "pred_answer": pred,
        "extraction_mode": mode,
        "is_correct": correct,
    }


# =========================
# 主函数
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, help="SFT后模型目录，如 models/sft/qwen3_0.6b_coldstart_reasoning")
    parser.add_argument("--input", required=True, help="评测jsonl路径，字段需含 problem / answer")
    parser.add_argument("--output", required=True, help="逐条评测结果保存路径 jsonl")
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--max-new-tokens", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--device-map", default="auto")
    args = parser.parse_args()

    print("[INFO] Loading benchmark...")
    data = load_jsonl(args.input)
    
    # 预处理：确保所有 answer 都被 \boxed{} 包裹
    for sample in data:
        if "answer" in sample:
            sample["answer"] = ensure_boxed_answer(sample["answer"])
    
    if args.max_samples > 0:
        data = data[:args.max_samples]
    print(f"[INFO] eval size = {len(data)}")

    print("[INFO] Loading model with Unsloth acceleration...")
    model, tokenizer = load_model_and_tokenizer(args.model_path, device_map=args.device_map)
    verifier = MathVerifierWrapper(use_math_verify=True)

    results = []
    correct_cnt = 0

    for sample in tqdm(data, desc="Evaluating"):
        out = evaluate_one(
            model=model,
            tokenizer=tokenizer,
            verifier=verifier,
            sample=sample,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        results.append(out)
        if out["is_correct"]:
            correct_cnt += 1

    acc = correct_cnt / len(results) if results else 0.0

    dump_jsonl(results, args.output)

    summary = {
        "model_path": args.model_path,
        "input": args.input,
        "output": args.output,
        "num_samples": len(results),
        "num_correct": correct_cnt,
        "accuracy": acc,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "acceleration": "Unsloth 2x faster inference enabled"
    }

    summary_path = args.output.replace(".jsonl", "_summary.json")
    with open(summary_path, "w", encoding="utf8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 100)
    print("[RESULT]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[INFO] detailed results saved to: {args.output}")
    print(f"[INFO] summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
'''
python src/eval/eval_math_temp.py \
    --model-path models/sft/qwen3_0.6b_coldstart_reasoning/checkpoint-459 \
    --input data/processed/eval/aime_2024.jsonl \
    --output data/processed/eval/qwen3_0.6b_coldstart_reasoning_results_aime_2024.jsonl
'''