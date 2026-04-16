# src/reward/reward_pipeline.py

from typing import Optional, Dict, Any

from configs.reward_config import RewardConfig
from src.reward.format_checker import check_format
from src.reward.step_splitter import split_steps
from src.reward.prm_scorer import PRMScorer, aggregate_prm_scores


def normalize_score(x: float) -> float:
    """
    当前 PRM 输出本身已经是 [0,1] 概率。
    如果后面你换别的 reward model，这里可以改。
    """
    return max(0.0, min(1.0, float(x)))


class MathVerifierWrapper:
    def __init__(self, use_math_verify: bool = True):
        self.use_math_verify = use_math_verify
        self.available = False
        self.parse = None
        self.verify = None

        if use_math_verify:
            try:
                from math_verify import parse, verify
                self.parse = parse
                self.verify = verify
                self.available = True
            except Exception:
                self.available = False

    def is_correct(self, gold: str, pred: str) -> bool:
        if gold is None or pred is None:
            return False

        gold = gold.strip()
        pred = pred.strip()

        if self.available:
            try:
                g = self.parse(gold)
                p = self.parse(pred)
                if g == [] or p == []:
                    return gold == pred
                return bool(self.verify(g, p))
            except Exception:
                pass

        # fallback: 简单字符串比较
        return gold == pred


class RewardPipeline:
    def __init__(self, cfg: RewardConfig):
        self.cfg = cfg
        self.prm = PRMScorer(
            model_path=cfg.prm_model_path,
            instruction=cfg.prm_instruction,
            device=cfg.prm_device,
            max_length=cfg.prm_max_length,
            pad_offset=cfg.prm_pad_offset,
            batch_size=cfg.prm_batch_size,
        )
        self.verifier = MathVerifierWrapper(use_math_verify=cfg.use_math_verify)

    def compute_reward(
        self,
        question: str,
        completion: str,
        ground_truth: Optional[str] = None,
        has_ground_truth: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if has_ground_truth is None:
            has_ground_truth = ground_truth is not None

        fmt = check_format(
            completion=completion,
            think_start_tag=self.cfg.think_start_tag,
            think_end_tag=self.cfg.think_end_tag,
            step_separator=self.cfg.step_separator,
            solution_start_tag=self.cfg.solution_start_tag,
            solution_end_tag=self.cfg.solution_end_tag,
            require_think_tags=self.cfg.require_think_tags,
            require_step_separator=self.cfg.require_step_separator,
            require_solution_tags=self.cfg.require_solution_tags,
            answer_extraction_modes=self.cfg.answer_extraction_modes,
        )

        result = {
            "question": question,
            "completion": completion,
            "has_ground_truth": has_ground_truth,
            "ground_truth": ground_truth,
            "format": fmt,
            "steps": [],
            "step_scores": [],
            "prm_score": self.cfg.fallback_prm_score,
            "answer_correct": None,
            "reward": None,
            "reward_breakdown": {},
        }

        # 如果格式不对，默认直接走 malformed 逻辑
        if not fmt["format_ok"]:
            result["reward"] = self.cfg.malformed_base_reward
            result["reward_breakdown"] = {
                "tier": "malformed",
                "format_ok": False,
                "base_reward": self.cfg.malformed_base_reward,
            }
            return result

        # 切步
        steps = split_steps(fmt["reasoning_text"], self.cfg.step_separator)
        result["steps"] = steps

        # PRM 打分
        if steps:
            step_scores = self.prm.score_steps(question=question, steps=steps)
            prm_score = aggregate_prm_scores(step_scores, self.cfg.prm_aggregation)
        else:
            step_scores = []
            prm_score = self.cfg.fallback_prm_score

        if self.cfg.normalize_prm_score:
            prm_score = normalize_score(prm_score)

        result["step_scores"] = step_scores
        result["prm_score"] = prm_score

        # 有 ground truth：分层奖励
        if has_ground_truth and ground_truth is not None:
            pred_answer = fmt["extracted_answer"]
            answer_correct = self.verifier.is_correct(ground_truth, pred_answer)
            result["answer_correct"] = answer_correct

            if answer_correct:
                reward = self.cfg.correct_base_reward + self.cfg.alpha_correct * prm_score
                tier = "correct"
                base_reward = self.cfg.correct_base_reward
                alpha = self.cfg.alpha_correct
            else:
                reward = self.cfg.wrong_base_reward + self.cfg.alpha_wrong * prm_score
                tier = "wrong"
                base_reward = self.cfg.wrong_base_reward
                alpha = self.cfg.alpha_wrong

            result["reward"] = float(reward)
            result["reward_breakdown"] = {
                "tier": tier,
                "format_ok": True,
                "answer_correct": answer_correct,
                "base_reward": base_reward,
                "alpha": alpha,
                "prm_score": prm_score,
            }
            return result

        # 无 ground truth：只用 PRM
        reward = self.cfg.format_reward_if_ok + self.cfg.alpha_no_gt * prm_score
        result["reward"] = float(reward)
        result["reward_breakdown"] = {
            "tier": "no_ground_truth",
            "format_ok": True,
            "base_reward": self.cfg.format_reward_if_ok,
            "alpha": self.cfg.alpha_no_gt,
            "prm_score": prm_score,
        }
        return result