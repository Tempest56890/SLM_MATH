# src/reward/step_splitter.py

from typing import List


def split_steps(reasoning_text: str, step_separator: str) -> List[str]:
    if reasoning_text is None:
        return []

    text = reasoning_text.strip()
    if not text:
        return []

    if step_separator not in text:
        # 没有显式分隔符时，整个正文视为一步
        return [text]

    parts = [p.strip() for p in text.split(step_separator)]
    parts = [p for p in parts if p]
    return parts