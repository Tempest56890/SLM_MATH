#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
随机抽样脚本
从原始JSONL文件中随机抽取指定数量的记录
"""

import json
import random
import os
from pathlib import Path
from typing import List, Dict, Any


def load_jsonl_records(file_path: str) -> List[Dict[str, Any]]:
    """
    加载JSONL文件中的所有记录
    
    Args:
        file_path: JSONL文件路径
        
    Returns:
        记录列表
    """
    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                records.append(record)
            except json.JSONDecodeError as e:
                print(f"⚠️  警告: 第{line_num}行JSON解析失败: {e}")
                continue
    
    return records


def sample_records(records: List[Dict[str, Any]], sample_size: int, random_seed: int = None) -> List[Dict[str, Any]]:
    """
    从记录列表中随机抽取指定数量的样本
    
    Args:
        records: 原始记录列表
        sample_size: 要抽取的样本数量
        random_seed: 随机种子，用于保证可重复性
        
    Returns:
        抽样后的记录列表
    """
    if random_seed is not None:
        random.seed(random_seed)
    
    total_records = len(records)
    
    if total_records <= sample_size:
        print(f"ℹ️  记录总数({total_records})小于等于抽样数量，将返回所有记录")
        return records
    else:
        sampled_indices = random.sample(range(total_records), sample_size)
        sampled_indices.sort()  # 保持原始顺序
        
        sampled_records = [records[i] for i in sampled_indices]
        return sampled_records


def save_jsonl_records(records: List[Dict[str, Any]], output_path: str) -> None:
    """
    将记录保存为JSONL格式文件
    
    Args:
        records: 记录列表
        output_path: 输出文件路径
    """
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")


def main() -> None:
    """主函数"""
    # 支持通过环境变量修改配置
    input_file = os.environ.get("INPUT_JSONL", INPUT_FILE_PATH)
    sample_size = int(os.environ.get("SAMPLE_SIZE", SAMPLE_SIZE))
    random_seed = int(os.environ.get("RANDOM_SEED", RANDOM_SEED))
    
    # 生成文件路径
    input_path = Path(input_file)
    if not input_path.is_absolute():
        input_path = Path.cwd() / input_file
    
    output_path = input_path.parent / f"{input_path.stem}_sample.jsonl"
    
    # 检查输入文件
    if not input_path.exists():
        print(f"❌ 错误: 输入文件不存在: {input_path}")
        print("请修改脚本中的 INPUT_FILE_PATH 或设置环境变量 INPUT_JSONL")
        return
    
    print(f"🚀 开始处理文件: {input_path}")
    print(f"📊 抽样数量: {sample_size}")
    print(f"🎲 随机种子: {random_seed}")
    
    # 加载数据
    records = load_jsonl_records(str(input_path))
    print(f"✅ 成功加载 {len(records)} 条记录")
    
    # 抽样
    sampled_records = sample_records(records, sample_size, random_seed)
    print(f"✨ 成功抽取 {len(sampled_records)} 条记录")
    
    # 保存
    save_jsonl_records(sampled_records, str(output_path))
    print(f"💾 抽样数据已保存至: {output_path}")
    print("🎉 处理完成！")

# ==================== 配置区域 ====================
# 您可以在这里修改输入文件路径和抽样数量
INPUT_FILE_PATH = "sft_with_reasoning1.jsonl"          # 输入文件路径
SAMPLE_SIZE = 10                       # 抽取的记录数量
RANDOM_SEED = 42                         # 随机种子（保证可重复性）
# =================================================

if __name__ == "__main__":
    main()