# src/reward/prm_scorer.py

from typing import List, Optional

import torch

from src.reward.models_qwen3 import QwenRerankerModel, try_load_peft_model_if_adapter, safe_tokenizer


class PRMScorer:
    def __init__(
        self,
        model_path: str,
        instruction: str,
        device: str = "cuda",
        max_length: int = 8192,
        pad_offset: int = 0,
        batch_size: int = 1,
    ):
        self.model_path = model_path
        self.instruction = instruction
        self.device = device
        self.max_length = max_length
        self.pad_offset = pad_offset
        self.batch_size = batch_size

        peft_model, tok, _ = try_load_peft_model_if_adapter(model_path)
        if peft_model is not None:
            tokenizer = tok if tok is not None else safe_tokenizer(model_path)
            self.wrapper = QwenRerankerModel(model=peft_model, tokenizer=tokenizer, device=device)
        else:
            tokenizer = safe_tokenizer(model_path)
            self.wrapper = QwenRerankerModel(base_name=model_path, tokenizer=tokenizer, device=device)

    def score_steps(self, question: str, steps: List[str]) -> List[float]:
        """
        逐步打分：
        - 第 i 步的 context 使用前 i-1 步
        - candidate 使用第 i 步
        """
        if not steps:
            return []

        instructions = []
        queries = []
        docs = []

        context_so_far = []
        for step in steps:
            query_txt = f"题目：{question}\n前文：{chr(10).join(context_so_far)}"
            instructions.append(self.instruction)
            queries.append(query_txt)
            docs.append(step)
            context_so_far.append(step)

        with torch.no_grad():
            scores = self.wrapper.score(
                instructions=instructions,
                queries=queries,
                docs=docs,
                max_length=self.max_length,
                batch_size=self.batch_size,
                pad_offset=self.pad_offset,
            )
        return [float(x) for x in scores.cpu().tolist()]


def aggregate_prm_scores(scores: List[float], method: str = "mean") -> float:
    if not scores:
        return 0.0

    if method == "mean":
        return float(sum(scores) / len(scores))

    if method == "min":
        return float(min(scores))

    if method == "last":
        return float(scores[-1])

    if method == "weighted_mean":
        # 线性递增权重，后面的步骤权重更大
        n = len(scores)
        weights = list(range(1, n + 1))
        s = sum(w * x for w, x in zip(weights, scores))
        return float(s / sum(weights))

    raise ValueError(f"Unsupported aggregation method: {method}")