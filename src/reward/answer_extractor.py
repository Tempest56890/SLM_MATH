# src/reward/answer_extractor.py

import re
from typing import Optional, Dict, Any, List


def extract_between_tags(text: str, start_tag: str, end_tag: str) -> Optional[str]:
    if text is None:
        return None
    pattern = re.escape(start_tag) + r"(.*?)" + re.escape(end_tag)
    m = re.search(pattern, text, flags=re.DOTALL)
    if not m:
        return None
    return m.group(1).strip()


def extract_last_boxed(text: str) -> Optional[str]:
    """
    一个相对简单的 \\boxed{} 提取器。
    注意：
    - 不处理所有复杂嵌套 corner cases
    - 先满足第一版工程可用
    """
    if text is None:
        return None

    matches = []
    key = r"\boxed{"
    start = 0
    while True:
        idx = text.find(key, start)
        if idx == -1:
            break
        i = idx + len(key)
        depth = 1
        content_start = i
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            content = text[content_start:i-1].strip()
            if content:
                matches.append(content)
            start = i
        else:
            break

    if not matches:
        return None
    return matches[-1].strip()


def extract_hash_answer(text: str) -> Optional[str]:
    """
    提取类似 #### 42 的最终答案
    """
    if text is None:
        return None
    matches = re.findall(r"####\s*(.+)", text)
    if not matches:
        return None
    return matches[-1].strip()


def extract_answer_by_modes(
    text: str,
    solution_start_tag: str,
    solution_end_tag: str,
    modes: List[str]
) -> Dict[str, Any]:
    result = {
        "answer": None,
        "mode": None,
    }

    for mode in modes:
        if mode == "solution_tag":
            ans = extract_between_tags(text, solution_start_tag, solution_end_tag)
        elif mode == "boxed":
            ans = extract_last_boxed(text)
        elif mode == "hash":
            ans = extract_hash_answer(text)
        else:
            ans = None

        if ans is not None and ans.strip():
            result["answer"] = ans.strip()
            result["mode"] = mode
            return result

    return result