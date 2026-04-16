# src/sft/inference.py

import os
import sys
import argparse
import torch
import json
import re
from transformers import TextStreamer

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from unsloth import FastLanguageModel

# 使用与你训练时相同的 SYSTEM_PROMPT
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


def build_prompt(question: str) -> str:
    """构建与训练时格式一致的prompt"""
    text = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    return text


def extract_answer(text: str) -> dict:
    """从模型输出中提取thought、solution和final answer"""
    result = {
        "full_response": text,
        "thought": "",
        "solution": "",
        "final_answer": ""
    }
    
    # 提取thought
    thought_match = re.search(r'<thought>(.*?)</thought>', text, re.DOTALL)
    if thought_match:
        result["thought"] = thought_match.group(1).strip()
    
    # 提取solution（thought之后到<SOLUTION>之前的部分）
    solution_match = re.search(r'</thought>\s*(.*?)(?:<SOLUTION>|$)', text, re.DOTALL)
    if solution_match:
        result["solution"] = solution_match.group(1).strip()
    
    # 提取final answer
    final_match = re.search(r'<SOLUTION>\s*\\boxed{(.*?)}?\s*</SOLUTION>', text, re.DOTALL)
    if final_match:
        result["final_answer"] = final_match.group(1).strip()
    
    return result


def load_model(model_path: str, max_seq_length: int = 32768, load_in_4bit: bool = True):
    """加载训练好的LoRA模型"""
    print(f"[INFO] Loading model from {model_path}...")
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    
    # 启用Unsloth快速推理（2倍加速）
    FastLanguageModel.for_inference(model)
    print("[INFO] Model loaded. Fast inference enabled.")
    
    return model, tokenizer


def generate(
    model, 
    tokenizer, 
    question: str, 
    max_new_tokens: int = 32768,
    temperature: float = 0.7,
    top_p: float = 0.9,
    do_sample: bool = True,
    stream: bool = False
) -> str:
    """生成回答"""
    
    prompt = build_prompt(question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    generation_kwargs = {
        "input_ids": inputs.input_ids,
        "max_new_tokens": max_new_tokens,
        "use_cache": True,
        "temperature": temperature,
        "top_p": top_p,
        "do_sample": do_sample,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }
    
    if stream:
        print("[ASSISTANT] ", end="", flush=True)
        text_streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        generation_kwargs["streamer"] = text_streamer
    
    with torch.inference_mode():
        outputs = model.generate(**generation_kwargs)
    
    # 解码生成的部分（去掉输入prompt）
    generated_tokens = outputs[0][inputs.input_ids.shape[1]:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=False)
    
    return response


def interactive_mode(model, tokenizer, args):
    """交互式测试模式"""
    print("\n" + "="*50)
    print("Interactive Mode - Enter math questions (type 'quit' to exit)")
    print("="*50 + "\n")
    
    while True:
        question = input("[USER] ").strip()
        if question.lower() in ['quit', 'exit', 'q']:
            break
        if not question:
            continue
        
        print("\n" + "-"*50)
        
        response = generate(
            model, tokenizer, question,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            stream=args.stream
        )
        
        if not args.stream:
            print("[ASSISTANT]", response)
        
        # 提取结构化信息
        parsed = extract_answer(response)
        print("\n" + "-"*50)
        print("[PARSED RESULT]")
        print(f"Thought: {parsed['thought'][:200]}..." if len(parsed['thought']) > 200 else f"Thought: {parsed['thought']}")
        print(f"Final Answer: {parsed['final_answer']}")
        print("="*50 + "\n")


def batch_mode(model, tokenizer, input_file: str, output_file: str, args):
    """批量测试模式"""
    print(f"[INFO] Batch processing {input_file}...")
    
    # 加载测试数据
    with open(input_file, 'r', encoding='utf8') as f:
        if input_file.endswith('.jsonl'):
            questions = [json.loads(line) for line in f if line.strip()]
        else:
            questions = json.load(f)
    
    # 如果questions是字典列表，尝试提取question字段
    if questions and isinstance(questions[0], dict):
        questions = [q.get("question", q.get("problem", str(q))) for q in questions]
    
    results = []
    
    for i, question in enumerate(questions):
        print(f"\n[PROBLEM {i+1}/{len(questions)}]")
        print(f"Question: {question[:100]}...")
        
        response = generate(
            model, tokenizer, question,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            stream=False
        )
        
        parsed = extract_answer(response)
        
        result = {
            "index": i,
            "question": question,
            "response": response,
            "thought": parsed["thought"],
            "solution": parsed["solution"],
            "final_answer": parsed["final_answer"]
        }
        results.append(result)
        
        print(f"Final Answer: {parsed['final_answer'][:100]}...")
    
    # 保存结果
    with open(output_file, 'w', encoding='utf8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n[INFO] Results saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Test SFT trained model")
    
    # 模型参数
    parser.add_argument("--model-path", required=True, help="Path to trained LoRA model")
    parser.add_argument("--max-seq-length", type=int, default=32768)
    parser.add_argument("--load-in-4bit", action="store_true", default=False)
    
    # 生成参数
    parser.add_argument("--max-new-tokens", type=int, default=31740)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--stream", action="store_true", help="Stream output token by token")
    
    # 运行模式
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    parser.add_argument("--input", help="Input file for batch mode (json/jsonl)")
    parser.add_argument("--output", default="outputs/inference_results.json", help="Output file for batch mode")
    
    args = parser.parse_args()
    
    # 加载模型
    model, tokenizer = load_model(
        args.model_path, 
        args.max_seq_length, 
        args.load_in_4bit
    )
    
    # 选择模式
    if args.interactive:
        interactive_mode(model, tokenizer, args)
    elif args.input:
        batch_mode(model, tokenizer, args.input, args.output, args)
    else:
        # 默认交互模式
        interactive_mode(model, tokenizer, args)


if __name__ == "__main__":
    main()
'''
python src/sft/temporary_test.py --model-path models/sft/qwen3_0.6b_coldstart_reasoning -i
'''