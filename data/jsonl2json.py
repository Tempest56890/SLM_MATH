import os
import json
import argparse
from pathlib import Path

def jsonl_to_json(jsonl_file_path):
    """将JSONL文件内容转换为JSON格式"""
    json_data = []
    
    try:
        # 读取JSONL文件
        with open(jsonl_file_path, 'r', encoding='utf-8') as file:
            for line in file:
                line = line.strip()
                if line:  # 跳过空行
                    try:
                        json_obj = json.loads(line)
                        json_data.append(json_obj)
                    except json.JSONDecodeError as e:
                        print(f"警告: 解析JSONL行失败: {e}")
                        continue
        
        return json_data
    
    except Exception as e:
        print(f"读取文件 {jsonl_file_path} 时出错: {e}")
        return None

def convert_single_jsonl_file(file_path):
    """转换单个JSONL文件"""
    file_path = Path(file_path)
    
    if not file_path.exists():
        print(f"错误: 文件 {file_path} 不存在")
        return
    
    if not file_path.is_file():
        print(f"错误: {file_path} 不是文件")
        return
    
    if file_path.suffix.lower() != '.jsonl':
        print(f"错误: {file_path} 不是JSONL文件（需要.jsonl扩展名）")
        return
    
    print(f"正在处理单个文件: {file_path.name}")
    
    # 转换内容
    json_data = jsonl_to_json(file_path)
    
    if json_data is not None:
        # 创建输出文件路径（保持同名，只改扩展名）
        output_file = file_path.with_suffix('.json')
        
        try:
            # 写入JSON文件
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, ensure_ascii=False, indent=2)
            
            print(f"✓ 已转换: {file_path.name} -> {output_file.name}")
            print(f"输出文件: {output_file.absolute()}")
            
        except Exception as e:
            print(f"✗ 写入文件 {output_file} 时出错: {e}")

def convert_jsonl_files_in_folder(folder_path):
    """转换指定文件夹中的所有JSONL文件"""
    folder_path = Path(folder_path)
    
    if not folder_path.exists():
        print(f"错误: 文件夹 {folder_path} 不存在")
        return
    
    if not folder_path.is_dir():
        print(f"错误: {folder_path} 不是文件夹")
        return
    
    # 创建输出文件夹
    output_folder = folder_path.parent / f"{folder_path.name}_jsonl2json"
    output_folder.mkdir(exist_ok=True)
    
    # 查找所有JSONL文件
    jsonl_files = list(folder_path.glob("*.jsonl"))
    
    if not jsonl_files:
        print(f"在文件夹 {folder_path} 中没有找到JSONL文件")
        return
    
    print(f"找到 {len(jsonl_files)} 个JSONL文件")
    
    # 转换每个JSONL文件
    for jsonl_file in jsonl_files:
        print(f"正在处理: {jsonl_file.name}")
        
        # 转换内容
        json_data = jsonl_to_json(jsonl_file)
        
        if json_data is not None:
            # 创建输出文件路径（保持同名，只改扩展名）
            output_file = output_folder / jsonl_file.with_suffix('.json').name
            
            try:
                # 写入JSON文件
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(json_data, f, ensure_ascii=False, indent=2)
                
                print(f"✓ 已转换: {jsonl_file.name} -> {output_file.name}")
                
            except Exception as e:
                print(f"✗ 写入文件 {output_file} 时出错: {e}")
    
    print(f"\n转换完成！输出文件夹: {output_folder}")

def main():
    # 设置命令行参数
    parser = argparse.ArgumentParser(
        description='将JSONL文件或文件夹中的所有JSONL文件转换为JSON格式'
    )
    parser.add_argument(
        'path',
        type=str,
        help='JSONL文件路径或包含JSONL文件的文件夹路径'
    )
    
    args = parser.parse_args()
    
    # 判断路径类型并执行相应转换
    input_path = Path(args.path)
    
    if input_path.is_file():
        # 处理单个文件
        convert_single_jsonl_file(input_path)
    elif input_path.is_dir():
        # 处理文件夹
        convert_jsonl_files_in_folder(input_path)
    else:
        print(f"错误: 路径 {input_path} 不存在或不是有效的文件/文件夹")

if __name__ == "__main__":
    main()