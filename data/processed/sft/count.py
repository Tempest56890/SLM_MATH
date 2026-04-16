import json
import re
import sys
import argparse

# 定义正则模式
word_pattern = re.compile(r'[a-zA-Z]+')      # 匹配纯字母序列（单词）
symbol_pattern = re.compile(r'[^a-zA-Z\s]')  # 匹配非字母、非空白字符（标点+数字等）

def count_words_and_symbols(text):
    """统计单词数和标点符号数"""
    words = word_pattern.findall(text)
    symbols = symbol_pattern.findall(text)
    return len(words), len(symbols), len(words) + len(symbols)

def process_jsonl(file_path, range_min=None, range_max=None):
    max_total = 0
    max_record = None
    record_count = 0
    range_count = 0  # 新增：区间计数
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                data = json.loads(line)
                text = data.get("text", "")
                
                words, symbols, total = count_words_and_symbols(text)
                
                # 统计最大值
                if total > max_total:
                    max_total = total
                    max_record = {
                        "line": line_num,
                        "text_preview": text[:200] + "..." if len(text) > 200 else text,
                        "words": words,
                        "symbols": symbols,
                        "total": total
                    }
                
                # 新增：统计区间内的数量
                if range_min is not None and range_max is not None:
                    if range_min <= total <= range_max:
                        range_count += 1
                
                record_count += 1
                
            except json.JSONDecodeError as e:
                print(f"警告: 第 {line_num} 行 JSON 解析错误，已跳过: {e}")
                continue
    
    return max_total, max_record, record_count, range_count

if __name__ == "__main__":
    # 使用 argparse 支持命令行参数
    parser = argparse.ArgumentParser(description='统计 JSONL 文件中 text 字段的单词+标点数')
    parser.add_argument('file_path', help='JSONL 文件路径')
    parser.add_argument('--range', nargs=2, type=int, metavar=('MIN', 'MAX'),
                        help='统计特定区间 [MIN, MAX] 内的记录数量（包含边界）')
    
    args = parser.parse_args()
    
    range_min, range_max = args.range if args.range else (None, None)
    
    max_total, max_record, record_count, range_count = process_jsonl(
        args.file_path, range_min, range_max
    )
    
    print(f"处理完成！")
    print(f"总记录数: {record_count}")
    print(f"最大单词数+标点符号数: {max_total}")
    
    if range_min is not None:
        print(f"区间 [{range_min}, {range_max}] 内的记录数: {range_count}")
    
    if max_record:
        print(f"\n最大值的记录详情:")
        print(f"  行号: {max_record['line']}")
        print(f"  文本预览: {max_record['text_preview']}")
        print(f"  单词数: {max_record['words']}")
        print(f"  标点符号数: {max_record['symbols']}")
        print(f"  总计: {max_record['total']}")