# src/reward/format_checker.py

from typing import Dict, Any

from src.reward.answer_extractor import extract_between_tags, extract_answer_by_modes


def check_format(
    completion: str,
    think_start_tag: str,
    think_end_tag: str,
    step_separator: str,
    solution_start_tag: str,
    solution_end_tag: str,
    require_think_tags: bool = True,
    require_step_separator: bool = False,
    require_solution_tags: bool = True,
    answer_extraction_modes=None,
) -> Dict[str, Any]:
    if answer_extraction_modes is None:
        answer_extraction_modes = ["solution_tag", "boxed", "hash"]

    res = {
        "format_ok": True,
        "has_think_start": think_start_tag in completion,
        "has_think_end": think_end_tag in completion,
        "has_solution_start": solution_start_tag in completion,
        "has_solution_end": solution_end_tag in completion,
        "has_step_separator": step_separator in completion,
        "reasoning_text": "",
        "solution_text": "",
        "extracted_answer": None,
        "answer_extraction_mode": None,
        "errors": [],
    }

    # 1) think 标签检查
    if require_think_tags:
        if not res["has_think_start"] or not res["has_think_end"]:
            res["format_ok"] = False
            res["errors"].append("missing_think_tags")

    # 2) solution 标签检查
    if require_solution_tags:
        if not res["has_solution_start"] or not res["has_solution_end"]:
            res["format_ok"] = False
            res["errors"].append("missing_solution_tags")

    # 3) 提取 reasoning 和 solution
    # reasoning 定义为 think 结束后到 solution 开始前的正文
    reasoning_text = completion

    if res["has_think_end"]:
        parts = completion.split(think_end_tag, 1)
        reasoning_text = parts[1].strip() if len(parts) > 1 else ""

    if res["has_solution_start"]:
        reasoning_text = reasoning_text.split(solution_start_tag, 1)[0].strip()

    solution_text = extract_between_tags(completion, solution_start_tag, solution_end_tag)
    if solution_text is None:
        solution_text = ""

    res["reasoning_text"] = reasoning_text.strip()
    res["solution_text"] = solution_text.strip()

    # 4) step separator 检查
    if require_step_separator:
        if not res["has_step_separator"]:
            res["format_ok"] = False
            res["errors"].append("missing_step_separator")

    # 5) 提取答案
    ext = extract_answer_by_modes(
        text=completion,
        solution_start_tag=solution_start_tag,
        solution_end_tag=solution_end_tag,
        modes=answer_extraction_modes
    )
    res["extracted_answer"] = ext["answer"]
    res["answer_extraction_mode"] = ext["mode"]

    if res["extracted_answer"] is None:
        res["format_ok"] = False
        res["errors"].append("cannot_extract_answer")

    return res