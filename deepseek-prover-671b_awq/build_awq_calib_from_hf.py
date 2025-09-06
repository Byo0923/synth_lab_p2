#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_awq_calib_from_hf.py  (fixed)
- HFの4コーパスからAWQキャリブレーション用テキストを生成
- 比率: 4:1:1:2 (DeepMath:OpenWebMath:ProofPile2:FineWebEdu)
- 8件ユニット×128=1024サンプル
- 各サンプルは1–3kトークン(山=2k)。3%で~10kロングを挿入
"""

import os, random, json
from typing import Iterable, Dict, List
from datasets import load_dataset
from transformers import AutoTokenizer

# ---- 設定 ----
DS_META = {
    "deepmath": {
        "name": "zwhe99/DeepMath-103K",      # parquet, fields: question, r1_solution_1..3, final_answer 等
        "configs": [None],                    # configなし
        "splits": ["test", "validation", "train"],
    },
    "owm": {
        "name": "open-web-math/open-web-math",  # fields: text
        "configs": [None],
        "splits": ["test", "train"],            # test あり。無ければ train
    },
    "pp2": {
        "name": "EleutherAI/proof-pile-2",      # fields: text, meta。subset必須
        "configs": ["arxiv", "open-web-math", "algebraic-stack"],  # 優先順
        "splits": ["test", "validation", "train"],
    },
    "fwe": {
        "name": "HuggingFaceFW/fineweb-edu",    # fields: text
        "configs": [None],
        "splits": ["train"],                    # 多くは train のみ
    },
}
RATIO_UNIT = ["deepmath"]*4 + ["owm"]*1 + ["pp2"]*1 + ["fwe"]*2
REPEATS = 128
TARGET_TOKENS_RANGE = (1000, 3000)
LONG_PROB = 0.03
LONG_TARGET_TOKENS = 10_000
MAX_TOKENS_PER_APPEND = 2000
SEED = 42

random.seed(SEED)

# 置換対象: open_stream と StreamPool 内の呼び出し

def open_stream(source_key: str):
    meta = DS_META[source_key]
    for cfg in meta["configs"]:
        for split in meta["splits"]:
            try:
                # PP2 は zst が重いので streaming=False かつ 1%だけ取得
                is_pp2 = (meta["name"] == "EleutherAI/proof-pile-2")
                streaming = not is_pp2
                split_expr = split if streaming else f"{split}[:1%]"
                ds = load_dataset(
                    meta["name"],
                    cfg,
                    split=split_expr,
                    streaming=streaming,
                    trust_remote_code=True,
                )
                ds = ds.shuffle(seed=SEED, buffer_size=10_000) if streaming else ds.shuffle(seed=SEED)
                return ds, cfg, split, streaming
            except Exception:
                continue
    raise RuntimeError(f"no available split for {meta['name']} with configs {meta['configs']}")

def get_text_from_record(rec: Dict, source: str) -> str:
    if source == "deepmath":
        parts = []
        q  = rec.get("question") or ""
        r1 = rec.get("r1_solution_1") or ""
        r2 = rec.get("r1_solution_2") or ""
        r3 = rec.get("r1_solution_3") or ""
        ans= rec.get("final_answer") or ""
        if q:  parts.append("# Problem\n"+str(q))
        cot = "\n\n".join([r1, r2, r3]).strip()
        if cot: parts.append("# Reasoning\n"+cot)
        if ans: parts.append("# Answer\n"+str(ans))
        return "\n\n".join([p for p in parts if p])
    else:
        txt = rec.get("text")
        if isinstance(txt, str) and txt.strip():
            return txt.strip()
        return json.dumps(rec, ensure_ascii=False)


class StreamPool:
    def __init__(self):
        self.streams = {}
        self.iters = {}
        self.cfg_used = {}
        self.split_used = {}
        self.streaming_flag = {}
        for k in DS_META.keys():
            ds, cfg, split, streaming = open_stream(k)
            self.streams[k] = ds
            self.iters[k] = iter(ds)
            self.cfg_used[k] = str(cfg)
            self.split_used[k] = split
            self.streaming_flag[k] = streaming

    def next_record(self, k: str):
        try:
            return next(self.iters[k])
        except StopIteration:
            ds, cfg, split, streaming = open_stream(k)
            self.streams[k] = ds
            self.iters[k] = iter(ds)
            self.cfg_used[k] = str(cfg)
            self.split_used[k] = split
            self.streaming_flag[k] = streaming
            return next(self.iters[k])
        
def concat_to_target(pool: StreamPool, source_key: str, tokenizer, target_tokens: int) -> str:
    texts: List[str] = []
    total = 0
    while total < target_tokens:
        rec = pool.next_record(source_key)
        t = get_text_from_record(rec, source_key)
        if not t:
            continue
        ids = tokenizer.encode(t, add_special_tokens=False)
        if len(ids) > MAX_TOKENS_PER_APPEND:
            ids = ids[:MAX_TOKENS_PER_APPEND]
            t = tokenizer.decode(ids)
        texts.append(t)
        total += len(ids)
    return "\n\n".join(texts)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    random.seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True, trust_remote_code=True)

    pool = StreamPool()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        total_samples = 8 * args.repeats
        long_indices = set(random.sample(range(total_samples), k=max(1, int(total_samples * LONG_PROB))))
        idx = 0
        for _ in range(args.repeats):
            for source_key in RATIO_UNIT:
                if idx in long_indices:
                    target = LONG_TARGET_TOKENS
                else:
                    lo, hi = TARGET_TOKENS_RANGE
                    mid = (lo + hi) // 2
                    target = int(random.triangular(lo, hi, mid))
                sample = concat_to_target(pool, source_key, tok, target)
                if not sample.strip():
                    sample = "Mathematics calibration sample."
                f.write(sample.replace("\r", " ").strip() + "\n")
                idx += 1

    print(f"wrote: {args.out}  samples={8*args.repeats}")
