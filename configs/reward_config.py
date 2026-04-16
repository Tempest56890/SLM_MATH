# configs/reward_config.py

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class RewardConfig:
    # ========= 基础路径 =========
    prm_model_path: str = "models/prm/checkpoint"
    prm_device: str = "cuda"
    prm_max_length: int = 8192
    prm_pad_offset: int = 0
    prm_batch_size: int = 1

    # ========= 格式相关 =========
    think_start_tag: str = "<think>"
    think_end_tag: str = "</think>"

    step_separator: str = "\n\n"

    solution_start_tag: str = "<SOLUTION>"
    solution_end_tag: str = "</SOLUTION>"

    # 是否强制要求存在 think 标签
    require_think_tags: bool = True

    # 是否强制要求存在步骤分隔符
    # 注意：如果只有 1 步，天然可能没有 separator，所以这个选项建议默认 False
    require_step_separator: bool = False

    # 是否强制要求存在 solution 标签（但是对于证明题可能没什么最终的 solution 可写？）
    require_solution_tags: bool = True

    # ========= 答案提取 =========
    # 支持的答案提取模式优先级
    answer_extraction_modes: List[str] = field(default_factory=lambda: [
        "solution_tag",
        "boxed",
        "hash"
    ])

    # ========= PRM 聚合 =========
    # 可选: mean / min / last / weighted_mean
    prm_aggregation: str = "min"

    # 若 weighted_mean 生效，则使用这个权重模式
    # 当前实现里默认线性递增权重
    prm_weight_scheme: str = "linear_increasing"

    # 若 reasoning 文本为空、或无法切步，是否给一个保底 PRM 分
    fallback_prm_score: float = 0.0

    # ========= 格式奖励 =========
    format_reward_if_ok: float = 0.1
    format_reward_if_bad: float = -1.0

    # ========= 有 ground truth 时的分层奖励 =========
    # 最终希望满足：correct > wrong > malformed
    correct_base_reward: float = 1.0
    wrong_base_reward: float = -0.2
    malformed_base_reward: float = -1.0

    # PRM 在正确/错误/无GT三种情况下的权重
    alpha_correct: float = 0.5
    alpha_wrong: float = 0.2
    alpha_no_gt: float = 1.0

    # 是否对 PRM 分数做归一化
    normalize_prm_score: bool = False

    # ========= Math Verify =========
    use_math_verify: bool = True

    # ========= PRM instruction =========
    prm_instruction: str = (
        "以下给出一道数学题目，以及可能已有的部分数学答案片段作为前文（若不存在则前文显示为空），"
        "再给出一个候选数学文本片段作为前文的后续的部分解答步骤，请判断该候选数学答案片段是否质量够高"
        "（包括：对正确解答题目有利；逻辑连贯一致；推导严谨自洽；无跳步漏步；无循环论证；符合题意；"
        "计算无误；符号规范；讨论完备；不应用错误定理或术语；等等）。Answer only \"yes\" or \"no\"."
    )

    # ========= debug =========
    verbose: bool = False