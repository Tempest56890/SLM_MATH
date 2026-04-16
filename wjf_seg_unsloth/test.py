# ============================================
# test.py - 步骤分割模型推理测试脚本（稳定版，不使用 Unsloth fast inference）
# ============================================

import os
import json
import sys
import torch
from json_repair import repair_json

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

# 设备
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 最大输入长度
MAX_SEQ_LENGTH = 8192

# 生成配置
DEFAULT_MAX_NEW_TOKENS = 8192
DEFAULT_TEMPERATURE = 0.0


# ============================================
# 系统提示词（必须与训练时一致）
# ============================================

SYSTEM_PROMPT = """将解答拆分为数个独立且完整的步骤，不需要管解答正确与否，也不允许篡改解答的内容。请**仅**返回这些步骤的 JSON 数组，示例['步骤1文本', '步骤2文本', ...]，此外不要返回任何其他内容："""


# ============================================
# 工具函数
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


def safe_load_model(model_path: str, load_in_4bit: bool = False):
    """
    稳定版加载：
    - 若 model_path 是 LoRA/adapter 目录，则先加载 base model，再套 PeftModel
    - 否则直接加载 AutoModelForCausalLM
    """
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    if is_peft_adapter_dir(model_path):
        if not PEFT_AVAILABLE:
            raise RuntimeError("检测到 adapter_config.json，但未安装 peft。请先安装 peft。")

        base_model_name = extract_base_model_name_from_adapter(model_path)
        if not base_model_name:
            raise RuntimeError("adapter_config.json 中未找到 base_model_name_or_path")

        print(f"检测到 LoRA/adapter 目录: {model_path}")
        print(f"对应 base model: {base_model_name}")

        tokenizer = safe_load_tokenizer(model_path, fallback_base=base_model_name)

        model_kwargs = dict(
            trust_remote_code=True,
            torch_dtype=dtype,
        )

        if load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                model_kwargs["device_map"] = "auto"
            except Exception as e:
                raise RuntimeError(f"4bit 加载失败，请确认 bitsandbytes 可用。错误：{e}")

        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            **model_kwargs
        )

        model = PeftModel.from_pretrained(base_model, model_path)
        if not load_in_4bit:
            model.to(DEVICE)

        model.eval()
        return model, tokenizer

    else:
        print(f"检测到完整模型目录: {model_path}")
        tokenizer = safe_load_tokenizer(model_path)

        model_kwargs = dict(
            trust_remote_code=True,
            torch_dtype=dtype,
        )

        if load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                model_kwargs["device_map"] = "auto"
            except Exception as e:
                raise RuntimeError(f"4bit 加载失败，请确认 bitsandbytes 可用。错误：{e}")

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            **model_kwargs
        )

        if not load_in_4bit:
            model.to(DEVICE)

        model.eval()
        return model, tokenizer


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
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    return prompt


def extract_json_array_from_text(text: str):
    """
    尝试从输出文本中提取 JSON 数组。
    优先直接 json.loads；
    如果失败，则截取第一个 '[' 到最后一个 ']'
    """
    text = text.strip()

    # 先去掉 markdown code fence
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()

    # 直接解析
    try:
        # repair_json 函数帮助修复无效的 JSON 字符串；处理中文/日文/韩文等时，传入 ensure_ascii=False 可以帮助保留原文；传入 return_objects=True 更快，因为直接返回对象。
        obj = repair_json(text, ensure_ascii=False, return_objects=True)
        if isinstance(obj, list):
            return obj
    except Exception:
        pass

    # 截取中间数组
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
# 加载模型
# ============================================

def load_model(model_path, load_in_4bit=False):
    print(f"正在加载模型: {model_path}")
    model, tokenizer = safe_load_model(model_path, load_in_4bit=load_in_4bit)
    print("模型加载完成！")
    print(f"当前设备: {DEVICE}")
    return model, tokenizer


# ============================================
# 推理函数
# ============================================

def split_solution(
    model,
    tokenizer,
    question,
    solution,
    temperature=DEFAULT_TEMPERATURE,
    max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
):
    """
    将数学解答拆分为步骤

    Args:
        question: 题目文本
        solution: 完整解答文本
        temperature: 采样温度（建议 0.0）
        max_new_tokens: 最大生成 token 数

    Returns:
        list: 步骤列表，或 None 如果解析失败
    """
    prompt = build_prompt(tokenizer, question, solution)

    inputs = tokenizer(
        [prompt],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
    )

    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[1]

    gen_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        repetition_penalty=1.05,
        use_cache=True,
    )

    if temperature is not None and temperature > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95
    else:
        gen_kwargs["do_sample"] = False

    with torch.no_grad():
        outputs = model.generate(**gen_kwargs)

    # 只取新生成部分
    gen_ids = outputs[0][input_len:]
    response = tokenizer.decode(gen_ids, skip_special_tokens=False).strip()

    # 去掉可能的终止标记
    for end_token in ["<|im_end|>", "<|endoftext|>"]:
        pos = response.find(end_token)
        if pos != -1:
            response = response[:pos].strip()

    steps = extract_json_array_from_text(response)

    if steps is None:
        print("JSON 解析失败")
        print("模型原始回复：")
        print(response)
        return None

    if not isinstance(steps, list):
        print(f"警告：输出不是列表，而是 {type(steps)}")
        print("模型原始回复：")
        print(response)
        return None

    return steps


# ============================================
# 批量测试函数
# ============================================

def batch_test(model, tokenizer, test_cases):
    results = []

    for i, case in enumerate(test_cases, 1):
        print(f"\n{'='*50}")
        print(f"测试样例 {i}/{len(test_cases)}")
        print(f"{'='*50}")
        print(f"题目: {case['question'][:100]}...")

        steps = split_solution(
            model,
            tokenizer,
            case["question"],
            case["solution"],
            temperature=DEFAULT_TEMPERATURE,
            max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        )

        if steps:
            print(f"\n生成步骤数: {len(steps)}")
            for j, step in enumerate(steps, 1):
                print(f"\n步骤 {j}:")
                print(step)
            results.append({"success": True, "steps": steps})
        else:
            print("生成失败")
            results.append({"success": False, "steps": None})

    return results


# ============================================
# 主函数
# ============================================

def main():
    model, tokenizer = load_model(MODEL_PATH, LOAD_IN_4BIT)

    test_cases = [
        {
            "question": "设函数 $f: \\mathbf{R} \\rightarrow \\mathbf{R}$，定义 $f(x) = x^2$。求该函数的定义域和值域，并判断值域中的元素 $y$ 的原像是否唯一。",
            "solution": "函数 $f(x) = x^2$ 是一个实值函数，其自变量 $x$ 可取所有实数，因此定义域为 $\\mathbf{R}$，即 $(-\\infty, +\\infty)$。\n由于对任意实数 $x$，有 $x^2 \\geqslant 0$，且对于任意 $y \\geqslant 0$，存在实数 $x = \\sqrt{y}$ 或 $x = -\\sqrt{y}$ 使得 $f(x) = y$，因此函数的值域为 $\\{ y \\in \\mathbf{R} \\mid y \\geqslant 0 \\}$，即 $[0, +\\infty)$。\n对于值域中的元素 $y$，考虑其原像（即满足 $f(x) = y$ 的 $x$ 值）。当 $y = 0$ 时，方程 $x^2 = 0$ 有唯一解 $x = 0$；当 $y > 0$ 时，方程 $x^2 = y$ 有两个不同的实数解 $x = \\sqrt{y}$ 和 $x = -\\sqrt{y}$，因此原像不唯一。\n综上所述，除 $y = 0$ 外，值域中每个 $y$ 都有两个不同的原像，故原像不唯一。"
        },
        {
            "question": "求极限 $\\lim_{x\\to 1}(2x - 1)$。",
            "solution": "将极限根据极限的运算法则拆分为两个部分：\n$$\n\\lim_{x\\to 1}(2x - 1) = \\lim_{x\\to 1}2x - \\lim_{x\\to 1}1.\n$$\n计算第一项极限 $\\lim_{x\\to 1}2x$。由于 $2x$ 是连续函数，可直接代入 $x = 1$：\n$$\n\\lim_{x\\to 1}2x = 2 \\cdot 1 = 2.\n$$\n计算第二项极限 $\\lim_{x\\to 1}1$。常数函数的极限等于其本身：\n$$\n\\lim_{x\\to 1}1 = 1.\n$$\n将两部分结果代入原式：\n$$\n\\lim_{x\\to 1}(2x - 1) = 2 - 1 = 1.\n$$"
        },
        {
            "question": "Find the last three digits of the product of the positive roots of $\\sqrt{1995}x^{\\log_{1995}x}=x^2.$",
            "solution": "Okay, so I need to find the last three digits of the product of the positive roots of the equation √(1995) * x^(log_{1995} x) = x². Hmm, let's see. First, let me try to understand the equation and figure out how to solve it. \n\nThe equation is given as √(1995) * x^(log_{1995} x) = x². That looks a bit complicated with the logarithm in the exponent. Maybe I can take logarithms on both sides to simplify it? Or perhaps rewrite the equation using properties of exponents and logarithms. \n\nLet me recall that log_b a = (ln a)/(ln b), so log_{1995} x is equal to (ln x)/(ln 1995). Also, x raised to log_{1995} x can be rewritten using exponentials. Wait, maybe I can express x^(log_{1995} x) as e^{(ln x) * (log_{1995} x)}. But that might not be helpful. Let me think differently.\n\nAlternatively, since the equation has x in the exponent and also x squared, maybe substituting t = log_{1995} x would help. Let me try that. Let’s set t = log_{1995} x, which means that x = 1995^t. Then substituting back into the equation:\n\n√(1995) * (1995^t)^{t} = (1995^t)^2\n\nSimplify both sides:\n\nLeft side: √(1995) * 1995^{t^2}\n\nRight side: 1995^{2t}\n\nSince 1995 is a positive real number, we can equate the exponents on both sides, but first, let's express √(1995) as 1995^{1/2}. So the left side becomes 1995^{1/2} * 1995^{t^2} = 1995^{t^2 + 1/2}\n\nThe right side is 1995^{2t}\n\nTherefore, since the bases are the same and positive, we can set the exponents equal:\n\nt^2 + 1/2 = 2t\n\nThat simplifies to t^2 - 2t + 1/2 = 0. Hmm, quadratic equation. Let's solve for t:\n\nt = [2 ± sqrt(4 - 2)] / 2 = [2 ± sqrt(2)] / 2 = 1 ± (sqrt(2)/2)\n\nSo t = 1 + (√2)/2 or t = 1 - (√2)/2\n\nBut t was defined as log_{1995} x. Therefore, x = 1995^t. So the two solutions for x are:\n\nx1 = 1995^{1 + (√2)/2} and x2 = 1995^{1 - (√2)/2}\n\nTherefore, the positive roots are x1 and x2 as above. The problem asks for the product of the positive roots, which is x1 * x2.\n\nLet's compute that product:\n\nx1 * x2 = 1995^{1 + (√2)/2} * 1995^{1 - (√2)/2} = 1995^{(1 + (√2)/2 + 1 - (√2)/2)} = 1995^{2}\n\nBecause the exponents add up to 1 + 1 + (√2)/2 - (√2)/2 = 2. So the product is 1995 squared. Therefore, the product is 1995². Then we need to find the last three digits of this product.\n\nSo the problem reduces to computing 1995² mod 1000. That is, find the last three digits of 1995 squared.\n\nTo compute 1995² mod 1000, note that 1995 mod 1000 is 995. So 1995 = 1000 + 995. Therefore, 1995² = (1000 + 995)² = 1000² + 2*1000*995 + 995².\n\nCompute each term modulo 1000:\n\n1000² mod 1000 = 0\n\n2*1000*995 mod 1000 = (2000*995) mod 1000. Since 2000 mod 1000 = 0, this term is also 0.\n\nSo 1995² mod 1000 ≡ 995² mod 1000.\n\nTherefore, compute 995² mod 1000.\n\nCompute 995²: 995*995. Let's compute this.\n\nNote that 995 = 1000 - 5. So (1000 - 5)^2 = 1000² - 2*1000*5 + 5² = 1,000,000 - 10,000 + 25 = 990,025.\n\nTherefore, 995² = 990,025. Then 990,025 mod 1000 is 025. So the last three digits are 025.\n\nBut wait, let me verify that. 990,025 divided by 1000 is 990 with a remainder of 25, so yes, the last three digits are 025. Therefore, 1995² mod 1000 is 025.\n\nTherefore, the last three digits of the product of the positive roots are 025.\n\nBut wait, let me double-check. Maybe I made a mistake in calculating 995 squared. Let's do it step by step:\n\n995 * 995:\n\nFirst, compute 1000 * 1000 = 1,000,000\n\nSubtract 5 * 1000 = 5,000\n\nSubtract 5 * 1000 = 5,000\n\nAdd 5 * 5 = 25\n\nWait, that's using the formula (a - b)^2 = a² - 2ab + b². So (1000 - 5)^2 = 1000² - 2*1000*5 + 5² = 1,000,000 - 10,000 + 25 = 990,025. Correct. So 990,025. The last three digits are indeed 025. So 025. Therefore, the answer should be 025. But leading zeros are usually not written, but since the question asks for the last three digits, we need to include the leading zero. So the last three digits are 025.\n\nBut let me confirm once again. Suppose I compute 995 * 995 directly:\n\n995 * 995:\n\nBreak it down as (1000 - 5)(1000 - 5) = 1000*1000 - 5*1000 - 5*1000 + 5*5 = 1,000,000 - 5,000 - 5,000 + 25 = 1,000,000 - 10,000 + 25 = 990,000 + 25 = 990,025. Yep, that's correct.\n\nTherefore, 1995 squared is 1995*1995. But since 1995 = 2000 - 5, maybe compute (2000 - 5)^2 = 2000² - 2*2000*5 + 5² = 4,000,000 - 20,000 + 25 = 3,980,025. Wait, that can't be. Wait, 2000² is 4,000,000, minus 2*2000*5 = 20,000, so 4,000,000 - 20,000 = 3,980,000, plus 25 is 3,980,025. So 1995² is 3,980,025. Then the last three digits are 025. So that's correct. Therefore, the last three digits are 025.\n\nTherefore, the answer is 025, which in boxed form is \\boxed{025}.\n\nBut wait, hold on. Let me check if the problem is indeed asking for the product of the positive roots. In the original equation, we found two positive roots, x1 and x2, whose product is 1995². Therefore, their product is 1995², whose last three digits are 025, as we found. So the answer is 025. But in some contexts, when asked for the last three digits, leading zeros are included, so 025 is correct. However, sometimes they might write it as 25, but since it's three digits, 025 is appropriate. \n\nWait, but let me check once again the problem statement: \"Find the last three digits of the product of the positive roots...\" So yes, the last three digits. Therefore, 025 is the correct answer. Therefore, the final answer is \\boxed{025}.\n\n**Final Answer**\n\\boxed{025}"
        }
    ]

    if len(sys.argv) > 1:
        test_file = sys.argv[1]
        print(f"从文件加载测试数据: {test_file}")
        with open(test_file, 'r', encoding='utf-8') as f:
            test_cases = [json.loads(line) for line in f][:5]

    results = batch_test(model, tokenizer, test_cases)

    output_file = "test_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存到: {output_file}")

    print("\n" + "="*50)
    print("进入交互模式（输入 'quit' 退出）")
    print("="*50)

    while True:
        print("\n请输入题目（或直接回车使用默认测试）：")
        question = input().strip()
        if question.lower() == 'quit':
            break

        if not question:
            question = test_cases[0]["question"]
            solution = test_cases[0]["solution"]
            print("使用默认测试题...")
        else:
            print("请输入解答：")
            solution = input().strip()

        print("\n正在生成步骤...")
        steps = split_solution(
            model,
            tokenizer,
            question,
            solution,
            temperature=DEFAULT_TEMPERATURE,
            max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        )

        if steps:
            print(f"\n成功生成 {len(steps)} 个步骤：")
            for i, step in enumerate(steps, 1):
                print(f"\n[{i}] {step}")
        else:
            print("生成失败，请检查输入或模型输出")


if __name__ == "__main__":
    main()