#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_awq_calib_from_hf_prefetch.py
- 4コーパスを必要量の4倍以上ローカル取得後にAWQキャリブ生成
- 比率: 4:1:1:2 (DeepMath:OpenWebMath:ProofPile2:FineWebEdu)
- 出力: 8件ユニット×repeats、各サンプルは1–3k中心、3%で~10k、2%で60–100k
"""

import os, math, json, random, itertools
from typing import Dict, Iterable, List, Tuple, Optional, Union

from datasets import load_dataset, Dataset, DatasetDict, get_dataset_config_names
from transformers import AutoTokenizer

# ===== データセット定義 =====
DS_META = {
    "deepmath": {  # Subset=default / Split=train
        "name": "zwhe99/DeepMath-103K",
        "configs": [None, "default"],
        "splits": ["train"],
        "trust_remote_code": False,
        "kind": "deepmath",
    },
    "owm": {
        "name": "open-web-math/open-web-math",
        "configs": [None],
        "splits": ["test", "train"],
        "trust_remote_code": False,
        "kind": "generic",
    },
    "pp2": {
        "name": "EleutherAI/proof-pile-2",        # 失敗時は owm にフォールバック
        "configs": [],
        "splits": ["train", "validation", "test"],
        "trust_remote_code": True,
        "kind": "generic",
    },
    "fwe": {
        "name": "HuggingFaceFW/fineweb-edu",
        "configs": ["sample-10BT", "sample-100BT", "default", "CC-MAIN-2024-10"],
        "splits": ["train"],
        "trust_remote_code": False,
        "kind": "generic",
    },
}

# 8件ユニット: 4:1:1:2
RATIO_UNIT = ["deepmath"] * 4 + ["owm"] + ["pp2"] + ["fwe"] * 2

# ===== サンプリング分布 =====
TARGET_RANGE = (1000, 3000)   # 1–3k（山=2k）
LONG_PROB = 0.03              # 3%: 10k ロング
LONG_TARGET = 10_000
EXTRA_LONG_PROB = 0.02        # 2%: 60–100k 超ロング（事前バッファ）
EXTRA_LONG_RANGE = (60_000, 100_000)
MAX_TOKENS_PER_APPEND = 2000
MAX_TOKENS_PER_APPEND_LONG = 8192
SEED = 42

# 期待値: 0.95*2000 + 0.03*10000 + 0.02*80000 = 3800
MEAN_TOKENS_PER_SAMPLE = 3800.0

random.seed(SEED)

def _try_load(name: str, cfg: Optional[str], split: Optional[str],
              trc: bool, slice_expr: Optional[str] = None,
              cache_dir: Optional[str] = None) -> Union[Dataset, DatasetDict]:
    kw = dict(streaming=False, trust_remote_code=trc, cache_dir=cache_dir)
    if split:
        sp = split if slice_expr is None else f"{split}{slice_expr}"
        return load_dataset(name, cfg, split=sp, **kw)
    return load_dataset(name, cfg, **kw)

def choose_name_split_cfg(meta: dict) -> Tuple[str, str, Optional[str]]:
    name, trc = meta["name"], meta["trust_remote_code"]

    # DeepMath
    if name == "zwhe99/DeepMath-103K":
        for cfg in (None, "default"):
            try:
                _ = _try_load(name, cfg, "train", trc, slice_expr="[:1]")
                return name, "train", cfg
            except Exception:
                pass
        _ = _try_load("qingyangzhang/DeepMath-103K-formatted", "default", "train", False, slice_expr="[:1]")
        return "qingyangzhang/DeepMath-103K-formatted", "train", "default"

    # Proof-Pile-2
    if name == "EleutherAI/proof-pile-2":
        try:
            cfgs = get_dataset_config_names(name)
        except Exception:
            cfgs = []
        prefer = ["arxiv", "open-web-math", "openwebmath", "algebraic-stack", "algebraic_stack",
                  "mathlib", "wikipedia", "proofwiki", "stackexchange", "stack_exchange", "default"]
        cfgs_sorted = sorted(set(cfgs or []), key=lambda c: (prefer.index(c) if c in prefer else 999, c))
        for cfg in (cfgs_sorted or prefer):
            for split in ("train", "validation", "test"):
                try:
                    _ = _try_load(name, cfg, split, trc, slice_expr="[:1]")
                    return name, split, cfg
                except Exception:
                    continue
        # フォールバック: OpenWebMath
        fb_name, fb_split, fb_cfg = "open-web-math/open-web-math", "train", None
        _ = _try_load(fb_name, fb_cfg, fb_split, False, slice_expr="[:1]")
        print("[warn] proof-pile-2 unavailable; fallback to open-web-math")
        return fb_name, fb_split, fb_cfg

    # 汎用
    for cfg in (meta["configs"] or [None]):
        for s in meta["splits"]:
            try:
                _ = _try_load(name, cfg, s, trc, slice_expr="[:1]")
                return name, s, cfg
            except Exception:
                continue
    raise RuntimeError(f"No available split for {name}")

def text_from_record(rec: Dict, kind: str) -> str:
    if kind == "deepmath":
        q = rec.get("question") or ""
        r1 = rec.get("r1_solution_1") or ""
        r2 = rec.get("r1_solution_2") or ""
        r3 = rec.get("r1_solution_3") or ""
        ans = rec.get("final_answer") or ""
        parts = []
        if q: parts.append("# Problem\n" + str(q))
        cot = "\n\n".join([r1, r2, r3]).strip()
        if cot: parts.append("# Reasoning\n" + cot)
        if ans: parts.append("# Answer\n" + str(ans))
        s = "\n\n".join([p for p in parts if p])
        if s.strip():
            return s
    t = rec.get("text")
    if isinstance(t, str) and t.strip():
        return t.strip()
    return json.dumps(rec, ensure_ascii=False)

def concat_to_target(iterator: Iterable[Dict], tok, target_tokens: int, kind: str,
                     per_append_cap: int = MAX_TOKENS_PER_APPEND) -> str:
    texts: List[str] = []
    total = 0
    for rec in iterator:
        s = text_from_record(rec, kind)
        if not s: continue
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) > per_append_cap:
            ids = ids[:per_append_cap]; s = tok.decode(ids)
        texts.append(s); total += len(ids)
        if total >= target_tokens: break
    return "\n\n".join(texts)

def main():
    import argparse
    random.seed(SEED)

    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=128)       # 8×repeats
    ap.add_argument("--oversample", type=float, default=4.0)  # 必要量に対する余剰倍率
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--pilot", type=int, default=256)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True, trust_remote_code=True)

    final_samples = 8 * args.repeats
    # 平均トークンに基づいて前取り量を決定
    final_tokens_target = int(final_samples * MEAN_TOKENS_PER_SAMPLE)        # ≈ 3.9M
    prefetch_tokens_target = int(final_tokens_target * args.oversample)      # 4×で ≈ 15.6M

    weights = {"deepmath": 4, "owm": 1, "pp2": 1, "fwe": 2}
    weight_sum = sum(weights.values())

    # name/split/cfg 決定 + 平均トークン推定
    chosen_name: Dict[str, str] = {}
    split_cfg: Dict[str, Tuple[str, Optional[str]]] = {}
    avg_tokens: Dict[str, float] = {}
    for key, meta in DS_META.items():
        nm, split, cfg = choose_name_split_cfg(meta)
        chosen_name[key] = nm
        split_cfg[key] = (split, cfg)
        ds = _try_load(nm, cfg, split, meta["trust_remote_code"], slice_expr=f"[:{args.pilot}]",
                       cache_dir=args.cache_dir)
        total = 0; cnt = 0
        for rec in ds:
            s = text_from_record(rec, meta["kind"])
            if not s: continue
            total += len(tok.encode(s, add_special_tokens=False)); cnt += 1
        avg_tokens[key] = max(1.0, total / max(1, cnt))
        print(f"[info] {key}: name={nm}, split={split}, cfg={cfg}, avg_tokens≈{avg_tokens[key]:.1f}")

    # 事前ダウンロード
    prefetched: Dict[str, Dataset] = {}
    for key, meta in DS_META.items():
        share_tokens = prefetch_tokens_target * (weights[key] / weight_sum)
        need_examples = math.ceil(share_tokens / max(1.0, avg_tokens[key]))
        split, cfg = split_cfg[key]; nm = chosen_name[key]
        print(f"[prefetch] {key}: name={nm}, need_examples≈{need_examples} for share_tokens≈{int(share_tokens):,}")
        ds = _try_load(nm, cfg, split, meta["trust_remote_code"], slice_expr=f"[:{need_examples}]",
                       cache_dir=args.cache_dir)
        prefetched[key] = ds.shuffle(seed=SEED)
        print(f"[prefetch] {key}: downloaded_examples={len(prefetched[key])}")

    # ===== 超ロング(60–100k)サンプルを事前バッファ =====
    extra_long_total = max(1, int(final_samples * EXTRA_LONG_PROB))
    # 重み比率に従ってソースを抽選
    keys = list(weights.keys()); wts = [weights[k] for k in keys]
    chosen_sources = random.choices(keys, weights=wts, k=extra_long_total)
    # 循環イテレータ
    iters = {k: itertools.cycle(prefetched[k]) for k in DS_META.keys()}
    extra_long_pool: Dict[str, List[str]] = {k: [] for k in DS_META.keys()}
    for src in chosen_sources:
        # 60–100k の目標（山=80k）の三角分布
        target = int(random.triangular(EXTRA_LONG_RANGE[0], EXTRA_LONG_RANGE[1],
                                       (EXTRA_LONG_RANGE[0] + EXTRA_LONG_RANGE[1]) // 2))
        sample = concat_to_target(iters[src], tok, target, DS_META[src]["kind"],
                                  per_append_cap=MAX_TOKENS_PER_APPEND_LONG)
        if not sample.strip():
            sample = "Mathematics extra-long calibration sample."
        extra_long_pool[src].append(sample)
    print(f"[buffer] extra_long_total={extra_long_total}  per_source={[len(v) for v in extra_long_pool.values()]}")

    # ===== 出力生成 =====
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        total_samples = final_samples
        # 超ロングの配置
        extra_long_indices = set(random.sample(range(total_samples), k=extra_long_total))
        # 10kロングは、超ロング以外から抽選
        long_k = max(1, int(total_samples * LONG_PROB))
        remaining_indices = list(set(range(total_samples)) - extra_long_indices)
        long_indices = set(random.sample(remaining_indices, k=long_k))

        # 通常用の循環イテレータ（既に iters あり）
        idx = 0
        for _ in range(args.repeats):
            for source_key in RATIO_UNIT:
                if idx in extra_long_indices:
                    # 事前バッファから取り出し。なければ他ソース→最終手段はその場生成
                    buf = extra_long_pool[source_key]
                    if buf:
                        sample = buf.pop()
                    else:
                        # 他のプールから借用
                        borrowed = None
                        for k in extra_long_pool:
                            if extra_long_pool[k]:
                                borrowed = extra_long_pool[k].pop()
                                break
                        if borrowed is not None:
                            sample = borrowed
                        else:
                            # その場で生成
                            target = int(random.triangular(EXTRA_LONG_RANGE[0], EXTRA_LONG_RANGE[1],
                                                           (EXTRA_LONG_RANGE[0] + EXTRA_LONG_RANGE[1]) // 2))
                            sample = concat_to_target(iters[source_key], tok, target,
                                                      DS_META[source_key]["kind"],
                                                      per_append_cap=MAX_TOKENS_PER_APPEND_LONG)
                            if not sample.strip():
                                sample = "Mathematics extra-long calibration sample."
                else:
                    # 通常 or 10k ロング
                    if idx in long_indices:
                        target = LONG_TARGET
                    else:
                        lo, hi = TARGET_RANGE
                        mode = (lo + hi) // 2  # 2000
                        target = int(random.triangular(lo, hi, mode))
                    sample = concat_to_target(iters[source_key], tok, target,
                                              DS_META[source_key]["kind"],
                                              per_append_cap=MAX_TOKENS_PER_APPEND)
                    if not sample.strip():
                        sample = "Mathematics calibration sample."
                f.write(sample.replace("\r", " ").strip() + "\n")
                idx += 1

    print(f"[done] prefetch_tokens_target≈{prefetch_tokens_target:,}  final_samples={final_samples}  wrote: {args.out}")

if __name__ == "__main__":
    main()
