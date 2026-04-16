# ============================================
# process_jsonl.py - 批量处理 JSONL 文件的步骤分割（Unsloth 加速版）
# ============================================

import os
import json
import sys
import torch
from json_repair import repair_json
from tqdm import tqdm

# ============================================
# 尝试导入 Unsloth（加速推理）
# ============================================

try:
    from unsloth import FastLanguageModel
    UNSLOTH_AVAILABLE = True
    print("[INFO] Unsloth 已安装，将使用加速推理")
except ImportError:
    UNSLOTH_AVAILABLE = False
    print("[INFO] Unsloth 未安装，使用标准 Transformers 推理")
    from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except Exception:
    PEFT_AVAILABLE = False


# ============================================
# 配置区域 - 修改这里
# ============================================

# 微调后的模型路径（训练时保存的路径）
MODEL_PATH = "./math_step_splitter_temp"

# 若为 True，则尝试 4bit；否则常规精度加载
LOAD_IN_4BIT = False

# 是否使用 Unsloth 加速（如果可用）
USE_UNSLOTH = True

# 设备（Unsloth 会自动管理，此变量主要用于标准模式）
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 最大输入长度
MAX_SEQ_LENGTH = 8192

# 生成配置
DEFAULT_MAX_NEW_TOKENS = 8192
DEFAULT_TEMPERATURE = 0.0

# 批量大小（根据显存调整，Unsloth 可以设更大）
BATCH_SIZE = 1

# 输出文件路径
OUTPUT_PATH = "../ttttt/output_seg.jsonl"


# ============================================
# 系统提示词（必须与训练时一致）
# ============================================

SYSTEM_PROMPT = """将解答拆分为数个独立且完整的步骤，不需要管解答正确与否，也不允许篡改解答的内容。请**仅**返回这些步骤的 JSON 数组，示例['步骤1文本', '步骤2文本', ...]，此外不要返回任何其他内容："""


# ============================================
# 断点续传工具函数
# ============================================

def get_marker_path(input_path: str) -> str:
    """获取标记文件路径"""
    return input_path + ".processed"


def load_processed_lines(marker_path: str) -> set:
    """加载已处理的行号"""
    if not os.path.exists(marker_path):
        return set()
    try:
        with open(marker_path, "r", encoding="utf-8") as f:
            return {int(line.strip()) for line in f if line.strip()}
    except Exception:
        return set()


def save_processed_line(marker_path: str, line_num: int):
    """追加记录已处理的行号"""
    with open(marker_path, "a", encoding="utf-8") as f:
        f.write(f"{line_num}\n")


def count_output_lines(output_path: str) -> int:
    """统计输出文件已有多少行"""
    if not os.path.exists(output_path):
        return 0
    try:
        with open(output_path, "r", encoding="utf-8") as f:
            return sum(1 for _ in f)
    except Exception:
        return 0


# ============================================
# 模型加载函数（支持 Unsloth 加速）
# ============================================

def is_peft_adapter_dir(model_path: str) -> bool:
    return os.path.exists(os.path.join(model_path, "adapter_config.json"))


def load_json_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_base_model_name_from_adapter(adapter_dir: str):
    adapter_cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    if not os.path.exists(adapter_cfg_path):
        return None
    cfg = load_json_file(adapter_cfg_path)
    return (
        cfg.get("base_model_name_or_path")
        or cfg.get("base_model")
        or cfg.get("base_model_name")
    )


def safe_load_tokenizer(model_path: str, fallback_base: str = None):
    last_err = None
    for path in [model_path, fallback_base]:
        if not path:
            continue
        try:
            tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            return tok
        except Exception as e:
            last_err = e
    raise RuntimeError(f"加载 tokenizer 失败: {last_err}")


def load_model_unsloth(model_path: str, load_in_4bit: bool = False):
    """
    使用 Unsloth FastLanguageModel 加载模型（2-5倍加速）
    """
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    
    if is_peft_adapter_dir(model_path):
        if not PEFT_AVAILABLE:
            raise RuntimeError("检测到 LoRA 适配器但未安装 peft")
        
        base_model_name = extract_base_model_name_from_adapter(model_path)
        if not base_model_name:
            raise RuntimeError("adapter_config.json 中未找到 base_model_name_or_path")
        
        print(f"[Unsloth] 加载 LoRA 适配器: {model_path}")
        print(f"[Unsloth] Base model: {base_model_name}")
        
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=base_model_name,
            max_seq_length=MAX_SEQ_LENGTH,
            load_in_4bit=load_in_4bit,
            dtype=dtype,
        )
        
        model = PeftModel.from_pretrained(model, model_path)
        
    else:
        print(f"[Unsloth] 加载完整模型: {model_path}")
        
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=MAX_SEQ_LENGTH,
            load_in_4bit=load_in_4bit,
            dtype=dtype,
        )
    
    print("[Unsloth] 启用推理优化 (FastLanguageModel.for_inference)...")
    FastLanguageModel.for_inference(model)
    
    return model, tokenizer


def safe_load_model(model_path: str, load_in_4bit: bool = False, use_unsloth: bool = True):
    """
    加载模型（优先使用 Unsloth 加速）
    """
    if use_unsloth and UNSLOTH_AVAILABLE:
        try:
            return load_model_unsloth(model_path, load_in_4bit)
        except Exception as e:
            print(f"[WARN] Unsloth 加载失败: {e}")
            print("[WARN] 回退到标准 Transformers 加载...")
    
    print("[Standard] 使用标准 Transformers 加载...")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    if is_peft_adapter_dir(model_path):
        if not PEFT_AVAILABLE:
            raise RuntimeError("检测到 adapter_config.json，但未安装 peft")

        base_model_name = extract_base_model_name_from_adapter(model_path)
        if not base_model_name:
            raise RuntimeError("adapter_config.json 中未找到 base_model_name_or_path")

        print(f"[Standard] 加载 LoRA: {model_path}")
        print(f"[Standard] Base: {base_model_name}")

        tokenizer = safe_load_tokenizer(model_path, fallback_base=base_model_name)

        model_kwargs = dict(trust_remote_code=True, torch_dtype=dtype)

        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            model_kwargs["device_map"] = "auto"

        base_model = AutoModelForCausalLM.from_pretrained(base_model_name, **model_kwargs)
        model = PeftModel.from_pretrained(base_model, model_path)
        
        if not load_in_4bit:
            model.to(DEVICE)
        model.eval()
        
        return model, tokenizer

    else:
        print(f"[Standard] 加载完整模型: {model_path}")
        tokenizer = safe_load_tokenizer(model_path)
        model_kwargs = dict(trust_remote_code=True, torch_dtype=dtype)

        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            model_kwargs["device_map"] = "auto"

        model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
        
        if not load_in_4bit:
            model.to(DEVICE)
        model.eval()
        
        return model, tokenizer


# ============================================
# Prompt 构建和解析函数
# ============================================

def build_prompt(tokenizer, question, solution):
    user_content = f"题目：{question}\n解答：{solution}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    try:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
    except Exception:
        prompt = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}\n<|im_end|>\n"
            f"<|im_start|>user\n{user_content}\n<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    return prompt


def extract_json_array_from_text(text: str):
    text = text.strip()

    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()

    try:
        obj = repair_json(text, ensure_ascii=False, return_objects=True)
        if isinstance(obj, list):
            return obj
    except Exception:
        pass

    l = text.find("[")
    r = text.rfind("]")
    if l != -1 and r != -1 and l < r:
        candidate = text[l:r+1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, list):
                obj = [str(item) for item in obj]
                return obj
        except Exception:
            pass

    return None


# ============================================
# 批量推理函数（支持 Unsloth 和断点续传）
# ============================================

def batch_split_solutions(model, tokenizer, items, batch_size=BATCH_SIZE, 
                          marker_path=None, line_numbers=None, 
                          output_path=None, original_items=None,
                          use_unsloth=False):
    """
    批量处理步骤分割（支持 Unsloth 加速和断点续传）
    """
    import signal
    
    results = []
    interrupted = False
    
    def signal_handler(signum, frame):
        nonlocal interrupted
        interrupted = True
        print("\n\n接收到中断信号，正在保存进度...")
    
    old_handler = signal.signal(signal.SIGINT, signal_handler)
    
    # 检测模型所在设备
    model_device = next(model.parameters()).device
    print(f"[INFO] 模型所在设备: {model_device}")
    
    try:
        for i in tqdm(range(0, len(items), batch_size), desc="处理批次"):
            if interrupted:
                break
            
            batch = items[i:i+batch_size]
            batch_line_nums = line_numbers[i:i+batch_size] if line_numbers else []
            batch_original_items = original_items[i:i+batch_size] if original_items else batch
            
            batch_prompts = []
            for item in batch:
                prompt = build_prompt(tokenizer, item["question"], item["solution"])
                batch_prompts.append(prompt)
            
            inputs = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_SEQ_LENGTH,
            )
            
            # 关键修复：确保输入在正确的设备上
            inputs = {k: v.to(model_device) for k, v in inputs.items()}
            
            # 设置生成参数
            gen_kwargs = dict(
                max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
                use_cache=True,
            )
            
            if use_unsloth and UNSLOTH_AVAILABLE:
                # Unsloth 模式：使用 sampling，但避免 max_length 警告
                gen_kwargs["temperature"] = 0.1
                gen_kwargs["do_sample"] = True
                gen_kwargs["top_p"] = 0.95
                # 不设置 pad_token_id 等，让 Unsloth 自动处理
            else:
                # 标准模式
                gen_kwargs["do_sample"] = False
                gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
                gen_kwargs["eos_token_id"] = tokenizer.eos_token_id
                gen_kwargs["repetition_penalty"] = 1.05
            
            # 生成（移除 max_length 限制，避免警告）
            with torch.no_grad():
                outputs = model.generate(**inputs, **gen_kwargs)
            
            input_lengths = inputs["input_ids"].shape[1]
            
            for j, output in enumerate(outputs):
                gen_ids = output[input_lengths:]
                response = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                
                for end_token in ["<|im_end|>", "<|endoftext|>", "</s>"]:
                    pos = response.find(end_token)
                    if pos != -1:
                        response = response[:pos].strip()
                
                steps = extract_json_array_from_text(response)
                
                if output_path and original_items:
                    item_idx = i + j
                    item = batch_original_items[j]
                    
                    if steps is not None:
                        item["segments"] = steps
                    
                    with open(output_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                
                if marker_path and line_numbers:
                    save_processed_line(marker_path, batch_line_nums[j])
                
                results.append(steps)
                
    except Exception as e:
        print(f"\n[ERROR] 处理过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        signal.signal(signal.SIGINT, old_handler)
        if interrupted:
            print(f"\n进度已保存！已处理 {len(results)} / {len(items)} 条数据")
    
    return results


# ============================================
# 主处理函数（支持断点续传）
# ============================================

def process_jsonl(input_path, output_path, model_path, load_in_4bit=False, 
                batch_size=BATCH_SIZE, use_unsloth=True):
    """
    处理 JSONL 文件，使用步骤分割模型重新生成 segments（支持 Unsloth 加速和断点续传）
    """
    print(f"正在加载模型: {model_path}")
    model, tokenizer = safe_load_model(model_path, load_in_4bit=load_in_4bit, use_unsloth=use_unsloth)
    print("模型加载完成！")
    
    if not use_unsloth:
        print(f"当前设备: {DEVICE}")
    
    marker_path = get_marker_path(input_path)
    processed_lines = load_processed_lines(marker_path)
    output_count = count_output_lines(output_path)
    
    total_lines = 0
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                total_lines += 1
    
    remaining_count = total_lines - len(processed_lines)
    
    print("=" * 60)
    print("处理进度统计：")
    print(f"  原文件总行数: {total_lines}")
    print(f"  已处理行数:   {len(processed_lines)} ({len(processed_lines)/total_lines*100:.1f}%)")
    print(f"  未处理行数:   {remaining_count}")
    print(f"  输出文件已有: {output_count} 条")
    print("=" * 60)
    
    if remaining_count == 0:
        print("所有数据已处理完毕！")
        return
    
    print(f"正在读取未处理的数据...")
    items = []
    line_numbers = []
    original_items = []
    
    with open(input_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            
            if line_num in processed_lines:
                continue
            
            try:
                item = json.loads(line)
                items.append(item)
                line_numbers.append(line_num)
                original_items.append(item)
            except json.JSONDecodeError as e:
                print(f"  警告：第 {line_num} 行 JSON 解析失败，跳过: {e}")
                save_processed_line(marker_path, line_num)
    
    print(f"本次将处理 {len(items)} 条未处理数据")
    
    if len(items) == 0:
        print("没有需要处理的数据")
        return
    
    print("开始处理步骤分割... (按 Ctrl+C 可中断并保存进度)")
    segments_list = batch_split_solutions(
        model, 
        tokenizer, 
        items, 
        batch_size=batch_size,
        marker_path=marker_path,
        line_numbers=line_numbers,
        output_path=output_path,
        original_items=original_items,
        use_unsloth=use_unsloth
    )
    
    success_count = sum(1 for s in segments_list if s is not None)
    fail_count = len(segments_list) - success_count
    
    new_processed_count = len(processed_lines) + len(items)
    print("=" * 60)
    print("处理完成！")
    print(f"  本次成功: {success_count}")
    print(f"  本次失败: {fail_count}")
    print(f"  累计已处理: {new_processed_count} / {total_lines} ({new_processed_count/total_lines*100:.1f}%)")
    print(f"  输出文件: {output_path}")
    print(f"  标记文件: {marker_path}")
    print("=" * 60)
    
    if new_processed_count < total_lines:
        print("提示：仍有未处理数据，重新运行脚本将继续处理")


# ============================================
# 命令行入口
# ============================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="使用步骤分割模型处理 JSONL 文件（Unsloth 加速版）")
    parser.add_argument("input", help="输入 JSONL 文件路径")
    parser.add_argument("-o", "--output", default=OUTPUT_PATH, help=f"输出文件路径 (默认: {OUTPUT_PATH})")
    parser.add_argument("-m", "--model", default=MODEL_PATH, help=f"模型路径 (默认: {MODEL_PATH})")
    parser.add_argument("--4bit", action="store_true", dest="use_4bit", help="使用 4bit 量化加载模型")
    parser.add_argument("-b", "--batch-size", type=int, default=BATCH_SIZE, help=f"批处理大小 (默认: {BATCH_SIZE})")
    parser.add_argument("--no-unsloth", action="store_true", help="强制不使用 Unsloth（即使已安装）")

    args = parser.parse_args()
    
    use_unsloth = USE_UNSLOTH and not args.no_unsloth

    process_jsonl(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        load_in_4bit=args.use_4bit,
        batch_size=args.batch_size,
        use_unsloth=use_unsloth
    )
'''
python process_for_seg_gen2.py ../ttttt/input_seg.jsonl
'''