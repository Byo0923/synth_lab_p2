#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, os, json, random
from pathlib import Path
from typing import List
from transformers import AutoTokenizer

MATH_KEYS = ["question","Problem","r1_solution_1","r1_solution_2","r1_solution_3",
             "Chain of Thought (CoT)","solution","final_answer","Answer","text","result"]

def iter_lines(path: str):
    p = Path(path)
    if p.is_dir():
        for fp in p.rglob("*"):
            if fp.suffix.lower() in {".txt",".jsonl",".json"}:
                yield from iter_lines(str(fp))
        return
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line: 
                continue
            if line.startswith("{") and line.endswith("}"):
                try:
                    obj = json.loads(line)
                    # JSON系は数学キー優先で結合
                    parts = []
                    for k in MATH_KEYS:
                        v = obj.get(k)
                        if isinstance(v, str):
                            parts.append(v)
                    if parts:
                        yield "\n\n".join(parts)
                        continue
                except Exception:
                    pass
            yield line

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, help="tokenizer用モデル名")
    ap.add_argument("--target_tokens", type=int, default=800_000)
    ap.add_argument("--max_tokens_per_sample", type=int, default=1600)
    ap.add_argument("--min_tokens_per_sample", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=True)

    pool: List[str] = []
    for inp in args.inputs:
        pool.extend(list(iter_lines(inp)))
    random.shuffle(pool)

    total = 0
    out_lines = []
    for txt in pool:
        ids = tok.encode(txt, add_special_tokens=False)
        n = len(ids)
        if n < args.min_tokens_per_sample:
            continue
        if n > args.max_tokens_per_sample:
            ids = ids[:args.max_tokens_per_sample]
            txt = tok.decode(ids)
            n = len(ids)
        out_lines.append(txt)
        total += n
        if total >= args.target_tokens:
            break

    os.makedirs(Path(args.out).parent, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for t in out_lines:
            f.write(t.replace("\r"," ") + "\n")
    print(f"wrote: {args.out}  samples={len(out_lines)}  approx_tokens={total}")

if __name__ == "__main__":
    main()
