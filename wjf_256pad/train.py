# train.py
"""
Train script for Qwen3-based reranker-style classification (yes/no).
Uses AutoModelForCausalLM (default Qwen/Qwen3-0.6B) and optionally LoRA (PEFT).

Key features:
- optional --use-lora (with rank/alpha/target modules)
- class weighting (pos/neg weights)
- per-epoch checkpoint directories and markdown logs
- dynamic padding with pad_offset:
  for each batch, pad to
      target_len = min(max_length, cur_max_real_len + pad_offset + 1)
  then use logits at each sample's (last_non_pad_pos + pad_offset), clamped
"""
import os
import json
import time
import argparse
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from models_qwen3 import (
    safe_tokenizer,
    safe_model_for_causal,
    QwenRerankerModel,
    tokenize_with_dynamic_pad,
)

PEFT_AVAILABLE = True
try:
    from peft import LoraConfig, get_peft_model, TaskType
except Exception:
    PEFT_AVAILABLE = False


class RerankDataset(Dataset):
    def __init__(self, jsonl_path, instruction=None):
        self.items = []
        with open(jsonl_path, "r", encoding="utf8") as fi:
            for l in fi:
                if not l.strip():
                    continue
                r = json.loads(l)
                q = r.get("question", "")
                ctx = r.get("context", []) or []
                pos = r.get("candidate", "")
                negs = r.get("neg_candidates", []) or []
                query_txt = f"题目：{q}\n前文：{chr(10).join(ctx)}"
                if pos:
                    self.items.append({"instruction": instruction, "query": query_txt, "doc": pos, "label": 1})
                for n in negs:
                    if n:
                        self.items.append({"instruction": instruction, "query": query_txt, "doc": n, "label": 0})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate_fn(batch):
    instructions = [b["instruction"] for b in batch]
    queries = [b["query"] for b in batch]
    docs = [b["doc"] for b in batch]
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    return {"instructions": instructions, "queries": queries, "docs": docs, "labels": labels}


def maybe_wrap_lora(model, args):
    if not args.use_lora:
        return model
    if not PEFT_AVAILABLE:
        raise RuntimeError("PEFT not installed; install `peft` to use --use-lora")
    lora_conf = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=args.lora_target_modules.split(",") if args.lora_target_modules else None,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    model = get_peft_model(model, lora_conf)
    return model


def save_epoch_checkpoint(model, tokenizer, output_base, epoch, run_tag, extra_heads=None):
    out_dir = f"{output_base}_epoch={epoch}_{run_tag}"
    os.makedirs(out_dir, exist_ok=True)
    try:
        model.save_pretrained(out_dir)
    except Exception:
        try:
            base = getattr(model, "base_model", None) or getattr(model, "model", None)
            if base is not None:
                base.save_pretrained(out_dir)
            else:
                torch.save(model.state_dict(), os.path.join(out_dir, "pytorch_model.bin"))
        except Exception as e:
            print("[WARN] failed to save model:", e)
    try:
        tokenizer.save_pretrained(out_dir)
    except Exception:
        print("[WARN] failed to save tokenizer")
    if extra_heads:
        for name, tensor in extra_heads.items():
            try:
                torch.save(tensor, os.path.join(out_dir, name))
            except Exception:
                print(f"[WARN] failed to save extra head {name}")
    return out_dir


def write_epoch_markdown(out_dir, epoch, run_tag, epoch_start_avg, epoch_end_avg, elapsed_seconds, args):
    md_path = os.path.join(out_dir, "train_log.md")
    start_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    duration = time.strftime("%H:%M:%S", time.gmtime(elapsed_seconds))
    header = f"# Epoch {epoch} log (run_tag {run_tag})\n\n"
    meta = f"- saved_dir: `{out_dir}`\n- timestamp_saved: {start_time_str}\n"
    metrics = (
        f"- epoch_start_avg_loss (after step 1): {epoch_start_avg if epoch_start_avg is not None else 'N/A'}\n"
        f"- epoch_end_avg_loss: {epoch_end_avg if epoch_end_avg is not None else 'N/A'}\n"
        f"- epoch_duration: {duration}\n\n"
    )
    args_dict = vars(args)
    conf_lines = ["## Training config\n", "|name|value|\n|---|---|\n"]
    for k, v in sorted(args_dict.items()):
        conf_lines.append(f"|{k}|{v}|\n")
    conf_text = "".join(conf_lines)
    section = "\n".join(["=================", header, meta, metrics, conf_text, "\n\n"])
    with open(md_path, "a", encoding="utf8") as fo:
        fo.write(section)
    return md_path


def train(args):
    device = "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu"

    instruction_text = args.instruction if hasattr(args, "instruction") else (
        "以下给出一道数学题目，以及可能已有的部分数学答案片段作为前文（若不存在则前文显示为空），再给出一个候选数学文本片段作为前文的后续的部分解答步骤，请判断该候选数学答案片段是否质量够高（包括：对正确解答题目有利；逻辑连贯一致；推导严谨自洽；无跳步漏步；无循环论证；符合题意；计算无误；符号规范；讨论完备；不应用错误定理或术语；等等）。Answer only \"yes\" or \"no\"."
    )

    ds = RerankDataset(args.input, instruction=instruction_text)
    print("[INFO] dataset size:", len(ds))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    tokenizer = safe_tokenizer(args.model_name)

    base_model = None
    if args.use_lora:
        base_model = safe_model_for_causal(args.model_name)
        base_model = maybe_wrap_lora(base_model, args)

    if base_model is not None:
        reranker_wrapper = QwenRerankerModel(model=base_model, tokenizer=tokenizer, device=device)
        model_for_opt = base_model
    else:
        model_for_opt = safe_model_for_causal(args.model_name)
        reranker_wrapper = QwenRerankerModel(model=model_for_opt, tokenizer=tokenizer, device=device)

    weights = torch.tensor([args.neg_weight, args.pos_weight], dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model_for_opt.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
    model_for_opt.train()

    try:
        yes_id = tokenizer("yes", add_special_tokens=False).input_ids[0]
        no_id = tokenizer("no", add_special_tokens=False).input_ids[0]
    except Exception:
        yes_id = tokenizer.convert_tokens_to_ids("yes")
        no_id = tokenizer.convert_tokens_to_ids("no")

    run_tag = datetime.now().strftime("%Y%m%d_%H_%M")
    print(f"[INFO] run_tag = {run_tag}")

    try:
        global_step = 0
        for epoch in range(args.epochs):
            epoch_start_time = time.time()
            total_loss = 0.0
            nsteps = 0
            epoch_start_avg = None

            for step, batch in enumerate(dl):
                instructions = batch["instructions"]
                queries = batch["queries"]
                docs = batch["docs"]
                labels = batch["labels"].to(device)

                texts = [reranker_wrapper.format_for_model(ins, q, d) for ins, q, d in zip(instructions, queries, docs)]

                tok, real_lengths, target_len = tokenize_with_dynamic_pad(
                    tokenizer=tokenizer,
                    texts=texts,
                    max_length=args.max_length,
                    pad_offset=args.pad_offset,
                )
                tok = {k: v.to(device) for k, v in tok.items()}

                try:
                    with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                        outputs = model_for_opt(**tok, return_dict=True)
                        logits = outputs.logits
                        attn = tok["attention_mask"]

                        last_pos = attn.sum(dim=1) - 1
                        seq_len = logits.size(1)

                        if args.pad_offset is None or args.pad_offset == 0:
                            target_pos = last_pos
                        else:
                            target_pos = last_pos + int(args.pad_offset)
                            target_pos = torch.clamp(target_pos, min=0, max=seq_len - 1)

                        batch_idx = torch.arange(logits.size(0), device=logits.device)
                        target_logits = logits[batch_idx, target_pos, :]

                        yes_logit = target_logits[:, yes_id]
                        no_logit = target_logits[:, no_id]
                        two = torch.stack([no_logit, yes_logit], dim=1)

                        loss = loss_fn(two, labels)
                        loss_value = loss.item()

                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

                    global_step += 1
                    total_loss += loss_value
                    nsteps += 1

                    if nsteps == 1:
                        epoch_start_avg = total_loss / nsteps
                    if nsteps % 10 == 0:
                        print(
                            f"[epoch {epoch+1}] step {nsteps} avg_loss {total_loss / nsteps:.4f} "
                            f"(target_len={target_len})"
                        )

                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        print("[OOM] CUDA OOM. Try reducing --batch-size, --max-length, --pad-offset, enable LoRA, or use smaller model.")
                        torch.cuda.empty_cache()
                        raise
                    else:
                        raise

            epoch_end_time = time.time()
            epoch_elapsed = epoch_end_time - epoch_start_time
            epoch_end_avg = (total_loss / nsteps) if nsteps > 0 else None
            print(f"[epoch {epoch+1}] epoch avg_loss {epoch_end_avg if epoch_end_avg is not None else 'N/A'}")

            out_dir = save_epoch_checkpoint(model_for_opt, tokenizer, args.output_dir, epoch + 1, run_tag)
            write_epoch_markdown(out_dir, epoch + 1, run_tag, epoch_start_avg, epoch_end_avg, epoch_elapsed, args)

    except Exception as e:
        print("[ERROR] training interrupted:", e)
        raise

    print("[INFO] training finished")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="../models/Qwen3-0.6B")
    parser.add_argument("--input", default="prepared_data/B_coherence.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/reranker_like")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--device", choices=["cuda", "cpu"], default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--pad-offset", type=int, default=0, help="dynamic pad: batch target_len=min(max_length, cur_max_real_len+pad_offset+1)")
    parser.add_argument("--instruction", default="以下给出一道数学题目，以及可能已有的部分数学答案片段作为前文（若不存在则前文显示为空），再给出一个候选数学文本片段作为前文的后续的部分解答步骤，请判断该候选数学答案片段是否质量够高（包括：对正确解答题目有利；逻辑连贯一致；推导严谨自洽；无跳步漏步；无循环论证；符合题意；计算无误；符号规范；讨论完备；不应用错误定理或术语；等等）。Answer only \"yes\" or \"no\".")
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-target-modules", type=str, default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--pos-weight", type=float, default=2.0)
    parser.add_argument("--neg-weight", type=float, default=1.0)

    args = parser.parse_args()
    train(args)

'''
python train.py --use-lora
'''