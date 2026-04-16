# https://www.kimi.com/chat/19d859bb-2e92-8d37-8000-092f4f89f60e?chat_enter_method=home

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
处理JSONL文件，在answering末尾添加<SOLUTION>标记包裹的final_answer
"""

import json
import sys
import argparse


def process_jsonl(input_file, output_file):
    """
    读取输入JSONL文件，处理每一行数据，在answering末尾添加<SOLUTION>标记，
    然后写入输出文件。
    
    Args:
        input_file: 输入JSONL文件路径
        output_file: 输出JSONL文件路径
    """
    with open(input_file, 'r', encoding='utf-8') as fin, \
         open(output_file, 'w', encoding='utf-8') as fout:
        
        for line_num, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"警告：第{line_num}行JSON解析失败: {e}", file=sys.stderr)
                continue
            
            # 获取final_answer内容
            final_answer = data.get('final_answer', '')
            
            # 在answering末尾添加换行符和<SOLUTION>标记
            answering = data.get('answering', '')
            if answering:
                # 添加换行符和<SOLUTION>标记包裹的final_answer
                data['answering'] = answering + '\n<SOLUTION>' + final_answer + '</SOLUTION>'
            else:
                # 如果answering为空，直接设置
                data['answering'] = '<SOLUTION>' + final_answer + '</SOLUTION>'
            
            # 写入输出文件
            fout.write(json.dumps(data, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(
        description='在JSONL文件的answering字段末尾添加<SOLUTION>标记'
    )
    parser.add_argument('input_file', help='输入JSONL文件路径')
    parser.add_argument('output_file', help='输出JSONL文件路径')
    
    args = parser.parse_args()
    
    try:
        process_jsonl(args.input_file, args.output_file)
        print(f"处理完成，结果已保存至: {args.output_file}")
    except FileNotFoundError:
        print(f"错误：找不到输入文件 '{args.input_file}'", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"错误：{e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
'''
python add_SOLUTION.py sft.jsonl sft_2.jsonl
python add_SOLUTION.py sft_with_reasoning.jsonl sft_with_reasoning_2.jsonl
'''