# ============================================
# 数学解答分步模型评估脚本
# 功能: 评估模型分割准确率
# ============================================

from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
import json
import os
from tqdm import tqdm
import re
from difflib import SequenceMatcher

# ============================================
# 1. 配置参数（请根据你的实际情况修改）
# ============================================

# 模型路径（你的 checkpoint 路径）
MODEL_PATH = "./math_step_splitter_temp"  # 或你保存的其他路径

# 测试数据路径
TEST_DATA_PATH = "prepared_data/test_A_seg_pos.jsonl"  # 修改为你的 test.jsonl 路径

# 输出结果路径
OUTPUT_PATH = "./evaluation_results.json"

# 推理参数
MAX_SEQ_LENGTH = 8192
BATCH_SIZE = 1  # 根据显存调整

# ============================================
# 2. 系统提示词（必须与训练时一致）
# ============================================

SYSTEM_PROMPT = """将解答拆分为数个独立且完整的步骤，不需要管解答正确与否，也不允许篡改解答的内容。请**仅**返回这些步骤的 JSON 数组，示例['步骤1文本', '步骤2文本', ...]，此外不要返回任何其他内容："""

# ============================================
# 3. 加载模型和分词器
# ============================================

def load_model(model_path):
    """加载训练好的模型"""
    print(f"正在加载模型: {model_path}")
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=False,
        load_in_8bit=False,
        full_finetuning=False,
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    
    # 启用推理优化
    FastLanguageModel.for_inference(model)
    
    return model, tokenizer

# ============================================
# 4. 推理函数
# ============================================

def generate_split(model, tokenizer, question, solution):
    """
    对单个样本进行分割推理
    
    Returns:
        list: 分割后的步骤列表，如果解析失败则返回空列表
    """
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
    
    # 生成
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_SEQ_LENGTH,
            temperature=0.1,        # 低温度，更确定性输出
            do_sample=True,
            top_p=0.95,
            eos_token_id=tokenizer.encode("<|im_end|>")[0],
            pad_token_id=tokenizer.pad_token_id,
        )
    
    # 解码
    response = tokenizer.batch_decode(outputs, skip_special_tokens=False)[0]
    
    # 提取 assistant 部分
    try:
        assistant_start = response.find("<|im_start|>assistant\n") + len("<|im_start|>assistant\n")
        assistant_end = response.find("<|im_end|>", assistant_start)
        
        if assistant_end == -1:
            assistant_end = len(response)
        
        result = response[assistant_start:assistant_end].strip()
        
        # 尝试解析 JSON
        # 清理可能的 markdown 代码块
        result = re.sub(r'^```json\s*', '', result)
        result = re.sub(r'^```\s*', '', result)
        result = re.sub(r'\s*```$', '', result)
        
        steps = json.loads(result)
        
        # 确保是列表
        if not isinstance(steps, list):
            print(f"警告: 解析结果不是列表: {type(steps)}")
            return []
        
        # 清理空字符串
        steps = [s.strip() for s in steps if s.strip()]
        
        return steps
    
    except json.JSONDecodeError as e:
        print(f"JSON 解析错误: {e}")
        print(f"原始输出: {result[:200]}...")
        return []
    except Exception as e:
        print(f"提取错误: {e}")
        return []

# ============================================
# 5. 评估指标计算
# ============================================

def normalize_text(text):
    """标准化文本用于比较（去除多余空格、换行等）"""
    # 去除 LaTeX 空格
    text = re.sub(r'\\s+', ' ', text)
    # 统一换行
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    # 去除首尾空白
    text = text.strip()
    # 压缩多个空格
    text = ' '.join(text.split())
    return text

def calculate_similarity(str1, str2):
    """计算两个字符串的相似度（0-1）"""
    return SequenceMatcher(None, normalize_text(str1), normalize_text(str2)).ratio()

def evaluate_sample(pred_steps, gold_steps):
    """
    评估单个样本的预测结果

    Returns:
        dict: 包含各项评估指标
    """
    result = {
        "num_pred": len(pred_steps),
        "num_gold": len(gold_steps),
        "exact_match": False,
        "num_match": False,
        "step_accuracy": 0.0,
        "content_similarity": 0.0,
        "details": []
    }

    # 1. 完全匹配检查（每个步骤都完全相同）
    if len(pred_steps) == len(gold_steps):
        all_match = True
        for pred, gold in zip(pred_steps, gold_steps):
            if normalize_text(pred) != normalize_text(gold):
                all_match = False
                break

        result["exact_match"] = all_match
        result["num_match"] = True
    else:
        result["num_match"] = False

    # 2. 步骤数量准确率
    result["num_match"] = (len(pred_steps) == len(gold_steps))

    # 3. 计算内容相似度（使用最优匹配）
    if len(pred_steps) > 0 and len(gold_steps) > 0:
        # 为每个预测步骤找到最匹配的真实步骤
        # 记录 (pred_idx, gold_idx) 配对
        total_sim = 0
        matched_pairs = []

        for pred_idx, pred in enumerate(pred_steps):
            best_sim = 0
            best_gold_idx = -1

            for gold_idx, gold in enumerate(gold_steps):
                # 检查 gold_idx 是否已匹配
                if gold_idx in [p[1] for p in matched_pairs]:
                    continue
                sim = calculate_similarity(pred, gold)
                if sim > best_sim:
                    best_sim = sim
                    best_gold_idx = gold_idx

            if best_gold_idx != -1:
                matched_pairs.append((pred_idx, best_gold_idx))
                total_sim += best_sim

        result["content_similarity"] = total_sim / max(len(pred_steps), len(gold_steps))

        # 4. 步骤级准确率（阈值 0.9 认为正确）
        # 使用配对来计算，避免索引越界
        correct_steps = sum(1 for pred_idx, gold_idx in matched_pairs
                          if calculate_similarity(pred_steps[pred_idx], gold_steps[gold_idx]) > 0.9)
        result["step_accuracy"] = correct_steps / len(gold_steps) if gold_steps else 0

    # 详细对比
    for i in range(max(len(pred_steps), len(gold_steps))):
        detail = {
            "pred": pred_steps[i] if i < len(pred_steps) else None,
            "gold": gold_steps[i] if i < len(gold_steps) else None,
            "match": False
        }
        if i < len(pred_steps) and i < len(gold_steps):
            detail["similarity"] = calculate_similarity(pred_steps[i], gold_steps[i])
            detail["match"] = detail["similarity"] > 0.95
        result["details"].append(detail)

    return result

# ============================================
# 6. 主评估流程
# ============================================

def main():
    # 加载模型
    model, tokenizer = load_model(MODEL_PATH)
    
    # 加载测试数据
    print(f"正在加载测试数据: {TEST_DATA_PATH}")
    with open(TEST_DATA_PATH, 'r', encoding='utf-8') as f:
        test_data = [json.loads(line) for line in f]
    
    print(f"共 {len(test_data)} 个测试样本")
    
    # 存储结果
    all_results = []
    total_metrics = {
        "exact_match": 0,
        "num_match": 0,
        "total": 0,
        "avg_content_similarity": 0.0,
        "avg_step_accuracy": 0.0
    }
    
    # 逐个评估
    for idx, sample in enumerate(tqdm(test_data, desc="评估进度")):
        sample_id = sample.get("id", str(idx))
        question = sample["question"]
        solution = sample["solution"]
        gold_segments = sample["segments"]
        
        # 推理
        pred_segments = generate_split(model, tokenizer, question, solution)
        
        # 评估
        eval_result = evaluate_sample(pred_segments, gold_segments)
        eval_result["id"] = sample_id
        eval_result["question"] = question[:100] + "..." if len(question) > 100 else question
        
        # 统计
        total_metrics["total"] += 1
        if eval_result["exact_match"]:
            total_metrics["exact_match"] += 1
        if eval_result["num_match"]:
            total_metrics["num_match"] += 1
        total_metrics["avg_content_similarity"] += eval_result["content_similarity"]
        total_metrics["avg_step_accuracy"] += eval_result["step_accuracy"]
        
        all_results.append(eval_result)
        
        # 打印部分结果
        if idx < 3:
            print(f"\n--- 样本 {sample_id} ---")
            print(f"预测步骤数: {len(pred_segments)}, 真实步骤数: {len(gold_segments)}")
            print(f"完全匹配: {eval_result['exact_match']}")
            print(f"内容相似度: {eval_result['content_similarity']:.3f}")
    
    # 计算平均指标
    total_metrics["avg_content_similarity"] /= total_metrics["total"]
    total_metrics["avg_step_accuracy"] /= total_metrics["total"]
    total_metrics["exact_match_rate"] = total_metrics["exact_match"] / total_metrics["total"]
    total_metrics["num_match_rate"] = total_metrics["num_match"] / total_metrics["total"]
    
    # 打印汇总
    print("\n" + "="*50)
    print("评估结果汇总")
    print("="*50)
    print(f"总样本数: {total_metrics['total']}")
    print(f"完全匹配率 (Exact Match): {total_metrics['exact_match_rate']:.2%} ({total_metrics['exact_match']}/{total_metrics['total']})")
    print(f"步骤数量准确率: {total_metrics['num_match_rate']:.2%} ({total_metrics['num_match']}/{total_metrics['total']})")
    print(f"平均内容相似度: {total_metrics['avg_content_similarity']:.3f}")
    print(f"平均步骤准确率: {total_metrics['avg_step_accuracy']:.2%}")
    
    # 保存详细结果
    output = {
        "summary": total_metrics,
        "results": all_results
    }
    
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    print(f"\n详细结果已保存至: {OUTPUT_PATH}")
    
    # 输出一些错误案例
    print("\n" + "="*50)
    print("错误案例分析 (前3个不完全匹配的)")
    print("="*50)
    error_count = 0
    for res in all_results:
        if not res["exact_match"] and error_count < 3:
            error_count += 1
            print(f"\n样本 ID: {res['id']}")
            print(f"预测步骤数: {res['num_pred']}, 真实步骤数: {res['num_gold']}")
            print(f"内容相似度: {res['content_similarity']:.3f}")
            # 显示第一个不匹配的细节
            for i, detail in enumerate(res["details"]):
                if not detail.get("match", False):
                    print(f"  步骤 {i+1} 不匹配:")
                    print(f"    预测: {str(detail['pred'])[:100]}..." if detail['pred'] else "    预测: None")
                    print(f"    真实: {str(detail['gold'])[:100]}..." if detail['gold'] else "    真实: None")
                    break

if __name__ == "__main__":
    main()