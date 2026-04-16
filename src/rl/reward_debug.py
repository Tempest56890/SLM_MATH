# src/rl/reward_debug.py

import argparse
import json
import sys
import os

# 将项目根目录添加到路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from configs.reward_config import RewardConfig
from src.reward.reward_pipeline import RewardPipeline


def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="jsonl file")
    parser.add_argument("--prm-model-path", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-samples", type=int, default=5)
    parser.add_argument("--prm-aggregation", default="mean", choices=["mean", "min", "last", "weighted_mean"])
    parser.add_argument("--step-separator", default="\n\n")
    parser.add_argument("--require-think-tags", action="store_true")
    parser.add_argument("--require-solution-tags", action="store_true")
    parser.add_argument("--require-step-separator", action="store_true")
    args = parser.parse_args()

    cfg = RewardConfig(
        prm_model_path=args.prm_model_path,
        prm_device=args.device,
        prm_aggregation=args.prm_aggregation,
        step_separator=args.step_separator,
        require_think_tags=args.require_think_tags,
        require_solution_tags=args.require_solution_tags,
        require_step_separator=args.require_step_separator,
        verbose=True,
    )

    pipeline = RewardPipeline(cfg)
    samples = load_jsonl(args.input)[:]

    for i, item in enumerate(samples):
        question = item["question"]
        completion = item["completion"]
        ground_truth = item.get("ground_truth", None)
        has_ground_truth = item.get("has_ground_truth", ground_truth is not None)

        out = pipeline.compute_reward(
            question=question,
            completion=completion,
            ground_truth=ground_truth,
            has_ground_truth=has_ground_truth,
        )

        print("=" * 100)
        print(f"[Sample {i+1}]")
        print("Question:")
        print(question)
        print("\nCompletion:")
        print(completion)
        print("\nGround Truth:", ground_truth)
        print("\nFormat Info:")
        print(json.dumps(out["format"], ensure_ascii=False, indent=2))
        print("\nSteps:")
        for j, s in enumerate(out["steps"]):
            print(f"  [{j}] {s}")
        print("\nStep Scores:", out["step_scores"])
        print("PRM Score:", out["prm_score"])
        print("Answer Correct:", out["answer_correct"])
        print("Reward Breakdown:")
        print(json.dumps(out["reward_breakdown"], ensure_ascii=False, indent=2))
        print("Final Reward:", out["reward"])


if __name__ == "__main__":
    main()
