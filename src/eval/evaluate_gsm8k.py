import re
import torch
import argparse
import jsonlines
import numpy as np
from datasets import load_dataset
from unsloth import FastLanguageModel


# ============ 配置：必须与训练时一致 ============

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


# ============ 答案提取正则 ============

# 匹配标准 GSM8K 答案格式：#### 123
ANS_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
# 匹配 \boxed{123} 格式
BOXED_RE = re.compile(r"\\boxed\{(\-?[0-9\.\,]+)\}")
# 匹配 <SOLUTION> 标签内的内容
SOLUTION_RE = re.compile(r"<SOLUTION>(.*?)</SOLUTION>", re.DOTALL)


INVALID_ANS = "[invalid]"


# ============ 核心函数 ============

def build_prompt(question: str) -> str:
    """构建与训练时一致的输入 prompt（只到 assistant 开始）"""
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def extract_answer_from_completion(completion: str):
    """
    从模型生成的完整文本中提取最终答案。
    按优先级尝试多种格式：
    1. <SOLUTION>\\boxed{answer}</SOLUTION>
    2. \\boxed{answer}
    3. 最后一个数字
    """
    # 尝试从 <SOLUTION> 标签提取
    solution_match = SOLUTION_RE.search(completion)
    if solution_match:
        solution_content = solution_match.group(1)
        # 尝试提取 \boxed{}
        boxed_match = BOXED_RE.search(solution_content)
        if boxed_match:
            return eval(boxed_match.group(1).replace(",", ""))
        # 否则提取最后一个数字
        numbers = re.findall(r"\-?[0-9\.\,]+", solution_content)
        if numbers:
            return eval(numbers[-1].replace(",", ""))
    
    # 尝试直接匹配 \boxed{}
    boxed_match = BOXED_RE.search(completion)
    if boxed_match:
        return eval(boxed_match.group(1).replace(",", ""))
    
    # 回退：提取整个文本的最后一个数字
    try:
        numbers = re.findall(r"\-?[0-9\.\,]+", completion)
        if numbers:
            return eval(numbers[-1].replace(",", ""))
    except:
        pass
    
    return INVALID_ANS


def extract_ground_truth(answer_text: str):
    """从 GSM8K 标准答案中提取数字"""
    match = ANS_RE.search(answer_text)
    if match:
        match_str = match.group(1).strip().replace(",", "")
        return eval(match_str)
    return INVALID_ANS


def is_correct(completion: str, answer_text: str) -> bool:
    """判断模型答案是否正确"""
    pred = extract_answer_from_completion(completion)
    gold = extract_ground_truth(answer_text)
    
    if gold == INVALID_ANS:
        print(f"[WARNING] No ground truth found in: {answer_text[:100]}")
        return False
    
    # 允许浮点数精度误差，或者整数相等
    if isinstance(pred, (int, float)) and isinstance(gold, (int, float)):
        return abs(float(pred) - float(gold)) < 1e-6
    
    return pred == gold


def generate_sample(model, tokenizer, question: str, max_new_tokens: int = 32768):
    """生成回答"""
    prompt = build_prompt(question)
    
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,           # 贪婪解码，保证可复现
            temperature=None,
            top_p=None,
            eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
            pad_token_id=tokenizer.pad_token_id,
        )
    
    # 解码生成的部分
    input_length = inputs.input_ids.shape[1]
    generated_tokens = outputs[0][input_length:]
    completion = tokenizer.decode(generated_tokens, skip_special_tokens=False)
    
    # 清理：如果生成在 <|im_end|> 之前结束，去掉它
    completion = completion.split("<|im_end|>")[0]
    
    return completion


# ============ 主程序 ============

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test SFT model on GSM8K")
    parser.add_argument("--model-path", required=True, help="训练好的 LoRA 模型路径")
    parser.add_argument("--base-model", default="../../../models/Qwen3-0.6B", 
                       help="原始基座模型路径")
    parser.add_argument("--max-seq-length", type=int, default=32768)
    parser.add_argument("--max-new-tokens", type=int, default=32768)
    parser.add_argument("--output-file", default="sft_gsm8k_results.jsonl")
    parser.add_argument("--num-samples", type=int, default=None, help="测试样本数，默认全部")
    args = parser.parse_args()

    # 加载 GSM8K 测试集
    print("[INFO] Loading GSM8K dataset...")
    dataset = load_dataset("gsm8k", "main")
    test = dataset["test"]
    if args.num_samples:
        test = test.select(range(min(args.num_samples, len(test))))

    print(f"[INFO] Loading model from {args.model_path}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        adapter_name=args.model_path,
        max_seq_length=args.max_seq_length,
        load_in_4bit=False,
        dtype=torch.bfloat16,
    )
    FastLanguageModel.for_inference(model)
    
    # 确保有 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[INFO] Evaluating on {len(test)} examples...")
    
    f_output = jsonlines.Writer(open(args.output_file, "w", encoding="utf-8"))
    acc_res = []
    samples_for_inspection = []

    for i, doc in enumerate(test):
        question = doc["question"]
        answer_text = doc["answer"]
        
        # 生成
        completion = generate_sample(
            model, tokenizer, question, 
            max_new_tokens=args.max_new_tokens
        )
        
        # 评估
        acc = is_correct(completion, answer_text)
        acc_res.append(acc)
        
        # 记录结果
        result = {
            "question": question,
            "ground_truth_answer": answer_text,
            "model_completion": completion,
            "extracted_pred": extract_answer_from_completion(completion),
            "extracted_gold": extract_ground_truth(answer_text),
            "correct": acc,
        }
        f_output.write(result)
        
        # 保存前 5 个样本用于检查
        if i < 5:
            samples_for_inspection.append(result)
        
        if (i + 1) % 100 == 0:
            print(f"  Progress: {i+1}/{len(test)}, Acc: {np.mean(acc_res):.4f}")

    f_output.close()
    
    # 打印详细结果供检查
    print("\n" + "="*60)
    print("前 5 个样本详情：")
    for idx, sample in enumerate(samples_for_inspection):
        print(f"\n--- Sample {idx+1} ---")
        print(f"Question: {sample['question'][:100]}...")
        print(f"Ground Truth: {sample['extracted_gold']}")
        print(f"Prediction: {sample['extracted_pred']}")
        print(f"Correct: {sample['correct']}")
        print(f"Completion preview: {sample['model_completion'][:300]}...")
    
    print(f"\n{'='*60}")
    print(f"[INFO] Final Accuracy: {np.mean(acc_res):.4f}")
    print(f"[INFO] Results saved to {args.output_file}")
'''
python src/eval/evaluate_gsm8k.py --model-path models/sft/qwen3_0.6b_coldstart_reasoning/ --base-model ../models/Qwen3-0.6B/ --output-file src/eval/sft_gsm8k_results.jsonl
'''