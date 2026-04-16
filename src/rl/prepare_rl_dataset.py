# src/rl/prepare_rl_dataset.py

import os
import sys
import json
import argparse

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)


SYSTEM_PROMPT = """Your role as a mathematical assistant involves thoroughly exploring questions through a systematic long thinking process before providing the final precise and accurate solutions. 
This requires engaging in a comprehensive cycle of analysis, summarization, exploration, reassessment, reflection, backtracing, and iteration to develop a well-considered thinking process. 

Please structure your response into two main sections: Thought and Solution. 

In the Thought section, each step should include detailed considerations such as analyzing questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps.

In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. 
The solution should remain a logical, accurate, concise expression style and detail necessary steps needed to reach the conclusion.

Requirements:
1. In the Thought section, detail your reasoning process using the specified format: <think> {thought with steps separated by two newline characters} </think>. (That is, put your internal reasoning inside <think> and </think> tag)
2. The Solution section should be after the Thought section. (That is, being after </think>)
3. Use two newline characters to separate major reasoning steps in the Solution section.
4. After the Solution section, put the final answer within \\boxed{} inside <SOLUTION> and </SOLUTION>.

Now, try to solve user's question through the above guidelines.
"""


def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def dump_jsonl(items, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        for x in items:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

def build_prompt_text(question: str) -> str:
    # 与之前SFT时手工拼接风格保持一致
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

def convert_record(item):
    return {
        "id": item.get("id", ""),
        "source": item.get("source", ""),
        "question": item["question"],
        "prompt": build_prompt_text(item["question"]),
        "ground_truth": item.get("ground_truth", None),
        "answer_type": item.get("answer_type", "math_verify"),
        "has_ground_truth": item.get("has_ground_truth", True),
        "metadata": item.get("metadata", {}),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    data = load_jsonl(args.input)
    out = [convert_record(x) for x in data]
    dump_jsonl(out, args.output)

    print(f"[INFO] input size = {len(data)}")
    print(f"[INFO] saved to {args.output}")
    if out:
        print("[INFO] first sample:")
        print(json.dumps(out[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
'''
python src/rl/prepare_rl_dataset.py \
  --input data/processed/rl/STILL_3_RL_90K_rl.jsonl \
  --output data/processed/rl/STILL_3_RL_90K_rl_grpo.jsonl
'''