# models_qwen3.py
"""
Utilities to safely load Qwen causal LM model and tokenizer,
and wrapper classes used by train.py and evaluate_models.py.

Key points:
- safe_tokenizer, safe_model_for_causal try multiple loading strategies.
- QwenRerankerModel.score(...) supports dynamic padding with pad_offset:
  for each batch, first find the longest real length cur_max_real_len, then
  pad every sample in the batch to:
      target_len = min(max_length, cur_max_real_len + pad_offset + 1)
  and finally read logits at each sample's (last_non_pad_pos + pad_offset),
  clamped to target_len - 1 when target_len is truncated by max_length.
- QwenSegmentationModel included for segmentation inference (kept minimal).
"""
import os
import json
from typing import List, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel

PEFT_AVAILABLE = True
try:
    from peft import PeftModel
except Exception:
    PEFT_AVAILABLE = False


def safe_tokenizer(name: str):
    try:
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        return tok
    except Exception:
        try:
            tok = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            return tok
        except Exception as e:
            raise RuntimeError(f"AutoTokenizer.from_pretrained failed for {name}: {e}")


def safe_model_for_causal(name: str, low_cpu_mem=False):
    try:
        model = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=True)
        return model
    except Exception as e:
        try:
            m = AutoModel.from_pretrained(name, trust_remote_code=True)
            return m
        except Exception:
            raise RuntimeError(f"Cannot load AutoModelForCausalLM (or AutoModel) for {name}: {e}")


def try_load_peft_model_if_adapter(model_dir: str):
    try:
        tok = safe_tokenizer(model_dir)
    except Exception:
        tok = None

    adapter_cfg = os.path.join(model_dir, "adapter_config.json")
    if os.path.exists(adapter_cfg) and PEFT_AVAILABLE:
        try:
            cfg = json.load(open(adapter_cfg, "r", encoding="utf8"))
            base_name = cfg.get("base_model_name_or_path")
            if not base_name:
                base_name = cfg.get("base_model", None)
            base = safe_model_for_causal(base_name)
            peft_model = PeftModel.from_pretrained(base, model_dir)
            return peft_model, tok, base_name
        except Exception as e:
            raise RuntimeError(f"Failed to load PEFT adapter from {model_dir}: {e}")
    return None, tok, None


def tokenize_with_dynamic_pad(tokenizer, texts: List[str], max_length: int, pad_offset: int):
    """
    Dynamic padding strategy:
      1) tokenize without padding
      2) find current batch's longest real length: cur_max_real_len
      3) set target_len = min(max_length, cur_max_real_len + pad_offset + 1)
      4) pad all samples in the batch to target_len

    Returns:
      enc_pt: dict of padded tensors
      real_lengths: tensor [B], each sample's real length before padding
      target_len: int
    """
    if pad_offset is None:
        pad_offset = 0
    pad_offset = int(pad_offset)

    enc = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_attention_mask=True,
    )

    input_ids_list = enc["input_ids"]
    attn_list = enc["attention_mask"]

    real_lengths = [len(x) for x in input_ids_list]
    cur_max_real_len = max(real_lengths) if real_lengths else 0

    target_len = min(max_length, cur_max_real_len + pad_offset + 1)
    target_len = max(target_len, cur_max_real_len)

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise RuntimeError("Tokenizer pad_token_id is None. Please ensure pad_token is set.")

    padded_input_ids = []
    padded_attention_mask = []

    for ids, mask in zip(input_ids_list, attn_list):
        pad_len = target_len - len(ids)
        if pad_len < 0:
            ids = ids[:target_len]
            mask = mask[:target_len]
            pad_len = 0

        if tokenizer.padding_side == "left":
            padded_ids = [pad_id] * pad_len + ids
            padded_mask = [0] * pad_len + mask
        else:
            padded_ids = ids + [pad_id] * pad_len
            padded_mask = mask + [0] * pad_len

        padded_input_ids.append(padded_ids)
        padded_attention_mask.append(padded_mask)

    enc_pt = {
        "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(padded_attention_mask, dtype=torch.long),
    }
    real_lengths = torch.tensor(real_lengths, dtype=torch.long)
    return enc_pt, real_lengths, target_len


class QwenRerankerModel:
    """
    Reranker-like wrapper using AutoModelForCausalLM (Qwen3-0.6B).
    Score method returns a tensor of probabilities (yes probability).

    Dynamic padding:
      For each batch, compute cur_max_real_len from raw tokenized lengths,
      then pad to:
          target_len = min(max_length, cur_max_real_len + pad_offset + 1)
      finally read yes/no logits at each sample's:
          last_non_pad_pos + pad_offset
      clamped to target_len - 1 if max_length truncation prevents enough tail padding.
    """
    def __init__(self, model=None, base_name: Optional[str] = None, tokenizer=None, device="cuda"):
        self.device = device
        if model is not None:
            self.model = model
            self.tokenizer = tokenizer
        else:
            if base_name is None:
                raise ValueError("Either model or base_name must be provided")
            peft_model, tok, adapter_base = try_load_peft_model_if_adapter(base_name)
            if peft_model is not None:
                self.model = peft_model
                self.tokenizer = tok if tokenizer is None else tokenizer
            else:
                self.model = safe_model_for_causal(base_name)
                self.tokenizer = tokenizer if tokenizer is not None else safe_tokenizer(base_name)

        if self.tokenizer is None:
            raise RuntimeError("Tokenizer could not be loaded for QwenRerankerModel")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        try:
            self.yes_id = self.tokenizer("yes", add_special_tokens=False).input_ids[0]
            self.no_id = self.tokenizer("no", add_special_tokens=False).input_ids[0]
        except Exception:
            self.yes_id = None
            self.no_id = None

        self.system = 'Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.model.to(self.device)
        self.model.eval()

    def format_for_model(self, instruction: str, query: str, doc: str):
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": f"<Instruct>: {instruction}\n\n<Query>: {query}\n\n<Document>: {doc}"}
        ]
        txt = None
        try:
            txt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            txt = self.system + "\n" + f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}" + self.suffix
        if not txt.endswith(self.suffix):
            txt = txt + self.suffix
        return txt

    def score(
        self,
        instructions: List[str],
        queries: List[str],
        docs: List[str],
        max_length: int = 8192,
        batch_size: int = 1,
        pad_offset: int = 0
    ):
        self.model.eval()
        out_scores = []
        with torch.no_grad():
            for i in range(0, len(docs), batch_size):
                b_ins = instructions[i:i + batch_size]
                b_q = queries[i:i + batch_size]
                b_d = docs[i:i + batch_size]
                texts = [self.format_for_model(ins, q, d) for ins, q, d in zip(b_ins, b_q, b_d)]

                enc, real_lengths, target_len = tokenize_with_dynamic_pad(
                    self.tokenizer,
                    texts,
                    max_length=max_length,
                    pad_offset=pad_offset
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}

                outputs = self.model(**enc, return_dict=True)
                logits = outputs.logits  # [B, L, V]
                attn = enc["attention_mask"]

                last_pos = attn.sum(dim=1) - 1
                seq_len = logits.size(1)

                if pad_offset is None or pad_offset == 0:
                    target_pos = last_pos
                else:
                    target_pos = last_pos + int(pad_offset)
                    target_pos = torch.clamp(target_pos, min=0, max=seq_len - 1)

                batch_idx = torch.arange(logits.size(0), device=logits.device)
                target_logits = logits[batch_idx, target_pos, :]

                if self.yes_id is None or self.no_id is None:
                    try:
                        self.yes_id = self.tokenizer.convert_tokens_to_ids("yes")
                        self.no_id = self.tokenizer.convert_tokens_to_ids("no")
                    except Exception:
                        raise RuntimeError("Cannot find yes/no token ids in tokenizer vocab.")

                yes_logit = target_logits[:, self.yes_id]
                no_logit = target_logits[:, self.no_id]
                two = torch.stack([no_logit, yes_logit], dim=1)
                probs = torch.nn.functional.softmax(two, dim=1)[:, 1]
                out_scores.append(probs.cpu())

        return torch.cat(out_scores, dim=0)
