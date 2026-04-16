# evaluate_models.py
"""
Evaluation script for the Qwen3-based yes/no reranker (using dynamic padding + configurable pad-offset).
- Input: a jsonl file with fields {id, question, context, candidate, neg_candidates:[...]}
- For each record, computes candidate score and neg_scores, compares (candidate - neg) > decision_threshold
- Writes evaluation summary to checkpoint's train_log.md, writes label=0.json with details
- Computes AUC if sklearn available
"""
import os
import json
import math
import argparse
from datetime import datetime

import torch

from models_qwen3 import QwenRerankerModel, try_load_peft_model_if_adapter, safe_tokenizer

try:
    from sklearn.metrics import roc_auc_score
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False


def load_jsonl(path):
    recs = []
    with open(path, "r", encoding="utf8") as fi:
        for l in fi:
            s = l.strip()
            if not s:
                continue
            try:
                recs.append(json.loads(s))
            except Exception:
                continue
    return recs


def append_eval_to_logdir(logdir: str, input_file: str, summary_line: str, auc_val: float, label0_ids: list, decision_threshold: float):
    os.makedirs(logdir, exist_ok=True)
    md_path = os.path.join(logdir, "train_log.md")
    ts = datetime.now().strftime("%Y%m%d-%H:%M:%S")
    sep = "\n=================\n"
    lines = [
        sep,
        f"### Evaluation at {ts}\n",
        f"- input: `{input_file}`\n",
        f"- decision_threshold: {decision_threshold}\n",
        f"- {summary_line}\n",
        f"- AUC: {auc_val if (auc_val is not None and not math.isnan(auc_val)) else 'N/A'}\n"
    ]
    if label0_ids:
        joined = "、".join(label0_ids)
        lines.append(f"- 出现 label=0 的 id 列表：{joined}\n")
    else:
        lines.append(f"- 出现 label=0 的 id 列表：（无）\n")
    with open(md_path, "a", encoding="utf8") as fo:
        fo.write("\n".join(lines) + "\n")
    return md_path


def write_label0_json(logdir: str, label0_records: list):
    os.makedirs(logdir, exist_ok=True)
    outp = os.path.join(logdir, "label=0.json")
    with open(outp, "w", encoding="utf8") as fo:
        json.dump(label0_records, fo, ensure_ascii=False, indent=2)
    return outp


def auc_from_labels_scores(labels, scores):
    if not labels or not scores or len(labels) != len(scores):
        return float("nan")
    if SKLEARN_AVAILABLE:
        try:
            return float(roc_auc_score(labels, scores))
        except Exception:
            pass
    try:
        import numpy as np
    except Exception:
        return float("nan")

    arr = np.array(list(zip(scores, labels)), dtype=[('s', 'f8'), ('l', 'i4')])
    arr.sort(order='s')
    arr = arr[::-1]
    P = float(np.sum(arr['l'] == 1))
    N = float(np.sum(arr['l'] == 0))
    if P == 0 or N == 0:
        return float("nan")
    tp = 0.0
    fp = 0.0
    roc_x = [0.0]
    roc_y = [0.0]
    for s, l in zip(arr['s'], arr['l']):
        if l == 1:
            tp += 1
        else:
            fp += 1
        roc_x.append(fp / N)
        roc_y.append(tp / P)
    auc = 0.0
    for i in range(1, len(roc_x)):
        auc += (roc_x[i] - roc_x[i - 1]) * (roc_y[i] + roc_y[i - 1]) / 2.0
    return float(auc)


def evaluate(model_path: str, input_file: str, device="cuda", eval_batch: int = 1,
             decision_threshold: float = 0.0, max_length: int = 8192, pad_offset: int = 0):
    recs = load_jsonl(input_file)
    if not recs:
        print("[WARN] no records found")
        return

    pairs_instr = []
    pairs_queries = []
    pairs_docs = []
    pair_meta = []

    for r in recs:
        rid = r.get("id", "")
        q = r.get("question", "")
        ctx = r.get("context", []) or []
        cand = r.get("candidate", "")
        negs = r.get("neg_candidates", []) or []
        if not cand or not negs:
            continue
        instruction = "以下给出一道数学题目，以及可能已有的部分数学答案片段作为前文（若不存在则前文显示为空），再给出一个候选数学文本片段作为前文的后续的部分解答步骤，请判断该候选数学答案片段是否质量够高（包括：对正确解答题目有利；逻辑连贯一致；推导严谨自洽；无跳步漏步；无循环论证；符合题意；计算无误；符号规范；讨论完备；不应用错误定理或术语；等等）。Answer only 'yes' or 'no'."
        qtxt = f"题目：{q}\n前文：{chr(10).join(ctx)}"
        docs = [cand] + negs
        for di, doc in enumerate(docs):
            pairs_instr.append(instruction)
            pairs_queries.append(qtxt)
            pairs_docs.append(doc)
            pair_meta.append((rid, di))

    if not pairs_docs:
        print("[WARN] no pairs to evaluate")
        return

    peft_model, tok, adapter_base = try_load_peft_model_if_adapter(model_path)
    if peft_model is not None:
        tokenizer = tok if tok is not None else safe_tokenizer(model_path)
        wrapper = QwenRerankerModel(model=peft_model, tokenizer=tokenizer, device=device)
    else:
        tokenizer = safe_tokenizer(model_path)
        wrapper = QwenRerankerModel(base_name=model_path, tokenizer=tokenizer, device=device)

    all_scores = []
    total = len(pairs_docs)
    for i in range(0, total, eval_batch):
        instr_batch = pairs_instr[i:i + eval_batch]
        q_batch = pairs_queries[i:i + eval_batch]
        docs_batch = pairs_docs[i:i + eval_batch]
        with torch.no_grad():
            scores_tensor = wrapper.score(
                instr_batch,
                q_batch,
                docs_batch,
                max_length=max_length,
                batch_size=len(docs_batch),
                pad_offset=pad_offset
            )
            scores = [float(x) for x in scores_tensor.cpu().tolist()]
        all_scores.extend(scores)
        if (i // eval_batch) % 10 == 0:
            print(f"[eval] processed {min(i + eval_batch, total)}/{total} pairs")

    records_map = {}
    id_to_raw = {r.get("id", ""): r for r in recs}
    idx = 0
    for (rid, di) in pair_meta:
        sc = all_scores[idx]
        idx += 1
        if rid not in records_map:
            records_map[rid] = {"candidate_score": None, "neg_scores": [], "raw_record": id_to_raw.get(rid, None)}
        if di == 0:
            records_map[rid]["candidate_score"] = sc
        else:
            records_map[rid]["neg_scores"].append(sc)

    total_pairs = 0
    positive_labels = 0
    labels_list = []
    scores_for_auc = []
    label0_ids = []
    label0_records = []

    for rid, info in records_map.items():
        cand_sc = info["candidate_score"]
        negs_sc = info["neg_scores"]
        raw = info["raw_record"]
        if cand_sc is None or not negs_sc:
            continue
        any_label0 = False
        causing_negs = []
        for ni, nsc in enumerate(negs_sc):
            total_pairs += 1
            lab = 1 if (cand_sc - nsc) > decision_threshold else 0
            positive_labels += lab
            labels_list.append(lab)
            scores_for_auc.append(cand_sc - nsc)
            if lab == 0:
                any_label0 = True
                causing_negs.append({"neg_index": ni, "neg_score": nsc})
        if any_label0:
            label0_ids.append(rid)
            entry = {
                "id": rid,
                "question": raw.get("question", "") if raw else "",
                "context": raw.get("context", []) if raw else [],
                "candidate": raw.get("candidate", "") if raw else "",
                "candidate_score": cand_sc,
                "neg_candidates": raw.get("neg_candidates", []) if raw else [],
                "neg_scores": negs_sc,
                "causing_negs": causing_negs
            }
            label0_records.append(entry)

    avg_label_fraction = (positive_labels / total_pairs) if total_pairs > 0 else 0.0
    auc_val = auc_from_labels_scores(labels_list, scores_for_auc) if labels_list else float("nan")
    summary = f"[SUMMARY] average label fraction = {avg_label_fraction:.4f} over {total_pairs} pairs"
    print(summary)
    print("AUC =", auc_val if not math.isnan(auc_val) else "N/A")

    model_dir_to_write = model_path if os.path.isdir(model_path) else (os.path.dirname(model_path) or ".")
    append_eval_to_logdir(model_dir_to_write, input_file, summary, auc_val, label0_ids, decision_threshold)
    write_label0_json(model_dir_to_write, label0_records)

    return {"summary": summary, "auc": auc_val, "label0_count": len(label0_ids), "total_pairs": total_pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--eval-batch", type=int, default=1)
    parser.add_argument("--decision-threshold", type=float, default=0.0)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--pad-offset", type=int, default=0, help="dynamic pad: batch target_len=min(max_length, cur_max_real_len+pad_offset+1)")
    args = parser.parse_args()

    res = evaluate(
        args.model_path,
        args.input,
        device=args.device,
        eval_batch=args.eval_batch,
        decision_threshold=args.decision_threshold,
        max_length=args.max_length,
        pad_offset=args.pad_offset
    )
    print("Done. Result:", res)

'''
python evaluate_models.py --input prepared_data/test_B_coherence.jsonl --model-path checkpoints/reranker_like_epoch
'''