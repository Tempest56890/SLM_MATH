import json
import os
from datasets import load_dataset
import pandas as pd

def save_dataset_to_jsonl(dataset, output_path, max_items=None):
    """
    将数据集保存到JSONL文件，支持自动创建目录
    
    参数:
        dataset: Hugging Face Dataset对象
        output_path: 输出文件路径（支持相对路径和绝对路径）
                     例如: "folder_name/output.jsonl" 或 "../111/test/output.jsonl"
        max_items: 最多保存的记录数，None表示保存全部
    """
    # 获取目录路径
    directory = os.path.dirname(output_path)
    
    # 如果目录不为空且不存在，则创建目录
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        print(f"📁 已创建目录: {directory}")
    
    # 写入JSONL文件
    count = 0
    with open(output_path, 'w', encoding='utf-8') as f:
        for i, item in enumerate(dataset):
            if max_items is not None and i >= max_items:
                break
            json_line = json.dumps(item, ensure_ascii=False)
            f.write(json_line + '\n')
            count += 1
    
    return count, output_path

# ==================== 使用示例 ====================
# 加载数据集
# dataset = load_dataset("HuggingFaceH4/MATH-500", split="test")
# dataset = load_dataset("HuggingFaceH4/aime_2024", split="train")
# dataset = load_dataset("MathArena/aime_2025", split="train")
dataset = load_dataset("MathArena/aime_2026", split="train")
# train, test
# 示例1: 当前目录下的子目录
count, path = save_dataset_to_jsonl(dataset, "aime_2026.jsonl")

print(f"✅ 已保存 {count} 条记录到: {os.path.abspath(path)}")

# 示例2: 相对路径（上级目录）
# count, path = save_dataset_to_jsonl(dataset, "../111/test/output.jsonl")

# 示例3: 绝对路径
# count, path = save_dataset_to_jsonl(dataset, "/home/user/datasets/gsm8k_data.jsonl")

# 示例4: 只保存前100条
# count, path = save_dataset_to_jsonl(dataset, "samples/subset.jsonl", max_items=100)