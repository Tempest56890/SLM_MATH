evalscope eval \
 --model models/sft/qwen3-0.6b-sft-merged \
 --generation-config '{"do_sample":true,"top_p":0.95,"temperature":0.7,"max_tokens":4096}' \
 --datasets math_500 aime24 aime25 aime26 \
 --dataset-args '{"math_500": {"aggregation": "mean"},"aime24": {"aggregation": "mean"},"aime25": {"aggregation": "mean"},"aime26": {"aggregation": "mean"}}' \
 --limit 1
 --ignore-errors

没用