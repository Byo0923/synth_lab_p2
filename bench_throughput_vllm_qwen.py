#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bench_throughput_vllm.py
vLLM 起動 + メモリCSVロギング（親のみ） + 内蔵コーパスでスループット計測 + GPUメモリ最大サマリー
依存: psutil, pynvml
"""

# --- must be at the very top ---
import os, multiprocessing as mp
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
os.environ.setdefault("VLLM_USE_V1", "0")
os.environ.setdefault("VLLM_PLUGINS", "")  # 未設定ならプラグイン自動読込を抑止
os.environ.pop("VLLM_MAX_CONCURRENT_WORKERS", None)
print("VLLM_MAX_CONCURRENT_WORKERS =", os.environ.get("VLLM_MAX_CONCURRENT_WORKERS"))

try:
    mp.set_start_method("fork", force=True)
except RuntimeError:
    pass
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "fork")

print(f"[debug] mp start method={mp.get_start_method()}  "
      f"NO_TORCHVISION={os.environ.get('TRANSFORMERS_NO_TORCHVISION')}")
# --- add above this line ---

import csv, time, socket, argparse, threading, pathlib, sys, re, random, gc
from datetime import datetime

# ===== OOM対策: 親・子共通で有効 =====
os.environ.setdefault("PYTORCH_DISABLE_DYNAMO", "1")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512,garbage_collection_threshold:0.9")
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")  # Qwen3 MoEに推奨
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")  # Flash Attention強制

def _raise_rlimits():
    try:
        import resource as r
        soft, hard = r.getrlimit(r.RLIMIT_AS)
        if soft < hard: r.setrlimit(r.RLIMIT_AS, (hard, hard))
        soft, hard = r.getrlimit(r.RLIMIT_MEMLOCK)
        if soft < hard: r.setrlimit(r.RLIMIT_MEMLOCK, (hard, hard))
        soft, hard = r.getrlimit(r.RLIMIT_NOFILE)
        tgt = min(1048576, hard)
        if soft < tgt: r.setrlimit(r.RLIMIT_NOFILE, (tgt, hard))
    except Exception:
        pass

def is_worker_process() -> bool:
    return __name__ == "__mp_main__"

# ===== メモリロガー =====
def start_mem_logger(path: str, interval: float):
    stop_ev = threading.Event()
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _snapshot(psutil, N, have_nv):
        p = psutil.Process()
        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()
        rss = p.memory_info().rss
        vms = p.memory_info().vms
        try:
            with open("/proc/self/maps","r") as f:
                maps = sum(1 for _ in f)
        except Exception:
            maps = -1
        row = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "cpu_used_gb": round((vm.total - vm.available)/1e9, 3),
            "cpu_avail_gb": round(vm.available/1e9, 3),
            "swap_used_gb": round(sw.used/1e9, 3),
            "rss_gb": round(rss/1e9, 3),
            "vms_gb": round(vms/1e9, 3),
            "open_fds": getattr(p, "num_fds", lambda: -1)(),
            "maps_count": maps,
        }
        if have_nv:
            try:
                n = N.nvmlDeviceGetCount()
                row["gpu_count"] = n
                for i in range(n):
                    h = N.nvmlDeviceGetHandleByIndex(i)
                    mem = N.nvmlDeviceGetMemoryInfo(h)
                    util = N.nvmlDeviceGetUtilizationRates(h)
                    row[f"gpu{i}_mem_used_mb"] = int(mem.used/1e6)
                    row[f"gpu{i}_mem_total_mb"] = int(mem.total/1e6)
                    row[f"gpu{i}_util_pct"] = util.gpu
                    row[f"gpu{i}_mem_util_pct"] = util.memory
            except Exception:
                row["gpu_count"] = -1
        else:
            row["gpu_count"] = 0
        return row

    def _run():
        import psutil
        try:
            import pynvml as N
            N.nvmlInit()
            have_nv = True
        except Exception:
            N = None
            have_nv = False

        head = _snapshot(psutil, N, have_nv)
        cols = list(head.keys())
        for i in range(8):
            for pat in ("gpu{i}_mem_used_mb","gpu{i}_mem_total_mb","gpu{i}_util_pct","gpu{i}_mem_util_pct"):
                col = pat.format(i=i)
                if col not in cols:
                    cols.append(col)

        new_file = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            if new_file:
                w.writeheader(); f.flush()
            w.writerow(head); f.flush()
            try:
                while not stop_ev.is_set():
                    w.writerow(_snapshot(psutil, N, have_nv)); f.flush()
                    stop_ev.wait(interval)
            finally:
                if have_nv:
                    try: N.nvmlShutdown()
                    except Exception: pass

    th = threading.Thread(target=_run, name="mem_logger", daemon=True)
    th.start()
    return stop_ev, th

# ===== CSV 集計（既存の表示用は維持） =====
def summarize_csv(csv_path: pathlib.Path):
    csv_path = pathlib.Path(csv_path)
    print(f"[log] CSV file: {csv_path.resolve()}")
    if not csv_path.exists():
        print("[warn] CSV not found"); return
    pat_used = re.compile(r"^gpu(\d+)_mem_used_mb$")
    pat_total = re.compile(r"^gpu(\d+)_mem_total_mb$")
    max_used, totals, peak_sum_mb = {}, {}, 0
    with csv_path.open("r", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            row_sum = 0
            for k, v in row.items():
                if not v: continue
                m = pat_used.match(k)
                if m:
                    i = int(m.group(1))
                    try: mb = int(v)
                    except ValueError: continue
                    max_used[i] = max(mb, max_used.get(i, 0)); row_sum += mb
                m2 = pat_total.match(k)
                if m2:
                    i2 = int(m2.group(1))
                    try: totals[i2] = max(totals.get(i2, 0), int(v))
                    except ValueError: pass
            peak_sum_mb = max(peak_sum_mb, row_sum)
    if not max_used:
        print("[warn] No GPU columns found"); return
    print("[summary] GPU peak usage per device:")
    for i in sorted(max_used.keys()):
        used_gb = max_used[i] / 1024.0
        tot_gb = (totals.get(i, 0) / 1024.0) if totals.get(i, 0) else 0.0
        pct = (max_used[i] / totals[i] * 100.0) if totals.get(i, 0) else 0.0
        print(f"  GPU{i}: {used_gb:.2f} / {tot_gb:.2f} GB ({pct:.1f}%)")
    print(f"[summary] Peak sum across GPUs: {peak_sum_mb/1024.0:.2f} GB")

# ===== 追加: メモリCSVを解析してピーク値を返す =====
def parse_mem_csv(csv_path: pathlib.Path):
    csv_path = pathlib.Path(csv_path)
    pat_used = re.compile(r"^gpu(\d+)_mem_used_mb$")
    pat_total = re.compile(r"^gpu(\d+)_mem_total_mb$")
    max_used, totals, peak_sum_mb = {}, {}, 0
    if not csv_path.exists():
        return {"per_gpu_gb": {}, "per_gpu_total_gb": {}, "peak_sum_gb": None}
    with csv_path.open("r", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            row_sum = 0
            for k, v in row.items():
                if not v: continue
                m = pat_used.match(k)
                if m:
                    i = int(m.group(1))
                    try:
                        mb = int(v)
                        max_used[i] = max(mb, max_used.get(i, 0))
                        row_sum += mb
                    except ValueError:
                        pass
                m2 = pat_total.match(k)
                if m2:
                    i2 = int(m2.group(1))
                    try:
                        totals[i2] = max(totals.get(i2, 0), int(v))
                    except ValueError:
                        pass
            peak_sum_mb = max(peak_sum_mb, row_sum)
    per_gpu_gb = {i: u/1024.0 for i, u in max_used.items()}
    per_gpu_total_gb = {i: (totals.get(i, 0)/1024.0) for i in max_used.keys()}
    return {"per_gpu_gb": per_gpu_gb, "per_gpu_total_gb": per_gpu_total_gb,
            "peak_sum_gb": (peak_sum_mb/1024.0 if peak_sum_mb else 0.0)}

# ===== 追加: サマリーCSV ユーティリティ =====
def _short_kv_tag(s: str):
    if not s: return "kv_auto"
    t = s.lower()
    if "float16" in t or "fp16" in t: return "kv_f16"
    if "bfloat16" in t or "bf16" in t: return "kv_bf16"
    if "fp8" in t: return "kv_fp8"
    if "int8" in t: return "kv_i8"
    return "kv_auto"

def _short_pref_tag(v):
    if isinstance(v, bool): return "pc1" if v else "pc0"
    if isinstance(v, str): return "pc1" if v.lower() in ("on","true","1") else ("pc0" if v.lower() in ("off","false","0") else "pcx")
    return "pcx"

def make_summary_filename(max_len: int, max_gen: int, num_prompts:int, kv_tag: str, pref_tag: str):
    return f"qwen_ml{max_len}_mg{max_gen}_np{num_prompts}_{kv_tag}_{pref_tag}.csv"

def write_summary_csv(path: pathlib.Path, row: dict):
    cols = [
        "ts","host","model","tp","util",
        "max_len","max_gen","num_prompts",
        "prefill_tokens","decode_tokens","total_tokens",
        "elapsed_sec","decode_tps","total_tps",
        "kv_cache_dtype","prefix_caching","dtype","quant",
        "mem_csv","gpu_peak_sum_gb"
    ]
    # 追加で各GPUピーク列も出力（gpu0_peak_gb 等）。存在すれば自動で列拡張。
    extra_gpu_cols = [k for k in row.keys() if k.startswith("gpu") and k.endswith("_peak_gb")]
    all_cols = cols + extra_gpu_cols
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_cols)
        if new_file: w.writeheader()
        w.writerow({k: row.get(k) for k in all_cols})

# ===== 内蔵コーパス =====
_BASE_SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "In data processing, throughput measures how many tokens are handled per second.",
    "Large language models require careful memory management during inference.",
    "Vectorized attention and KV cache improve decoding speed significantly.",
    "Benchmarking should separate prefill and decode phases for clarity.",
    "Distributed tensor parallelism scales model parameters across GPUs.",
    "Numerical stability matters when using half-precision arithmetic.",
    "Tokenization converts text to token IDs before model execution.",
]

def build_corpus(num_prompts: int, tokenizer, max_model_len: int, gen_max_tokens: int):
    random.seed(0)
    prompts, budget = [], max_model_len - gen_max_tokens - 16
    while len(prompts) < num_prompts:
        k = random.randint(2, 12)
        txt = " ".join(random.choices(_BASE_SENTENCES, k=k))
        ids = tokenizer.encode(txt)
        if not ids: continue
        if len(ids) > budget:
            ids = ids[:budget]
            txt = tokenizer.decode(ids, skip_special_tokens=True)
        prompts.append(txt)
    return prompts

# ===== メイン =====
def main():
    _raise_rlimits()

    ap = argparse.ArgumentParser()
    ap.add_argument("--log-file", default="mem_log.csv")
    ap.add_argument("--log-interval", type=float, default=2.0)
    ap.add_argument("--model", default="Qwen/Qwen3-235B-A22B-Thinking-2507")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--util", type=float, default=0.90)
    ap.add_argument("--num-prompts", type=int, default=256)
    ap.add_argument("--max-gen", type=int, default=512)
    ap.add_argument("--quantization", type=str, default="fp8", choices=["none", "fp8"], 
                    help="Quantization method (none or fp8)")
    ap.add_argument("--kv-cache-dtype", type=str, default="auto",
                    help="KV cache data type (auto, fp8, fp16)")
    args = ap.parse_args()

    # 重依存プリロードは fork のときのみ（spawn では無益）
    def _preload_heavy_modules():
        import importlib  # noqa: F401
        import sympy      # noqa: F401
        from torch.utils import checkpoint  # noqa: F401
        from torch.fx.experimental import symbolic_shapes  # noqa: F401
        import transformers  # noqa: F401

    if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork") == "fork":
        _preload_heavy_modules()

    from vllm import LLM, SamplingParams

    stop_ev = th = None
    try:
        # LLM 構築前に余計なゴミを回収
        gc.collect()

        # --- LLM初期化（FP8量子化対応） ---
        llm_config = {
            "model": args.model,
            "tensor_parallel_size": args.tp,
            "max_model_len": args.max_len,
            "enforce_eager": True,
            "trust_remote_code": True,  # Qwen3 MoEモデルに必要
            "gpu_memory_utilization": args.util,
        }
        
        # FP8量子化の設定
        if args.quantization == "fp8":
            llm_config["quantization"] = "fp8"
            # FP8の場合、dtypeは自動的に適切に設定される
            print("[info] Using FP8 quantization")
        else:
            llm_config["dtype"] = "float16"  # 非量子化の場合
            
        # KVキャッシュの設定
        if args.kv_cache_dtype != "auto":
            llm_config["kv_cache_dtype"] = args.kv_cache_dtype
            print(f"[info] KV cache dtype: {args.kv_cache_dtype}")

        llm = LLM(**llm_config)

        # ここでロガー開始（初期化時のOOMを避ける）
        if not is_worker_process():
            stop_ev, th = start_mem_logger(args.log_file, args.log_interval)

        sp = SamplingParams(temperature=0.2, top_p=0.9, max_tokens=args.max_gen)

        tok = llm.get_tokenizer()
        prompts = build_corpus(
            num_prompts=args.num_prompts,
            tokenizer=tok,
            max_model_len=args.max_len,
            gen_max_tokens=args.max_gen,
        )
        print(f"[bench] builtin_corpus num_prompts={len(prompts)}")
        
        # プロンプトの検証
        if not prompts:
            raise ValueError("No valid prompts generated!")
        
        # 各プロンプトが空でないことを確認
        for i, p in enumerate(prompts):
            if not p or p.isspace():
                print(f"[warn] Empty prompt at index {i}, replacing with default")
                prompts[i] = "Please tell me about artificial intelligence."

        prefill_tokens = sum(len(tok.encode(p)) for p in prompts)
        t0 = time.perf_counter()
        results = llm.generate(prompts, sp)
        dt = time.perf_counter() - t0

        decode_tokens = 0
        for r in results:
            try:
                decode_tokens += len(r.outputs[0].token_ids)
            except Exception:
                decode_tokens += len(tok.encode(r.outputs[0].text))
        total_tokens = prefill_tokens + decode_tokens

        if results:
            print(results[0].outputs[0].text)

        decode_tps = decode_tokens / dt if dt > 0 else 0.0
        total_tps = total_tokens / dt if dt > 0 else 0.0
        print("[throughput]"
              f" elapsed_sec={dt:.3f}"
              f" prompts={len(prompts)}"
              f" prefill_tokens={prefill_tokens}"
              f" decode_tokens={decode_tokens}"
              f" total_tokens={total_tokens}"
              f" decode_tps={decode_tps:.2f}"
              f" total_tps={total_tps:.2f}")

        # ---- 追加: サマリーCSV出力 ----
        # KV / prefix 設定の取得
        kv_dtype_str, prefix_cached = args.kv_cache_dtype, None
        try:
            eng = llm.llm_engine
            kv = getattr(getattr(eng, "cache_config", None), "kv_cache_dtype", None)
            if kv is not None:
                kv_dtype_str = str(getattr(kv, "name", kv))
        except Exception:
            pass
        try:
            pc = getattr(llm.llm_engine, "enable_prefix_caching", None)
            if isinstance(pc, bool): prefix_cached = pc
        except Exception:
            pass

        # メモリCSVからピークVRAMを取得
        mem_stats = parse_mem_csv(pathlib.Path(args.log_file))
        peak_sum_gb = mem_stats.get("peak_sum_gb")
        per_gpu = mem_stats.get("per_gpu_gb", {})
        
        # データタイプを判定
        if args.quantization == "fp8":
            dtype_str = "fp8"
            quant_str = "fp8"
        else:
            dtype_str = "float16"
            quant_str = "none"
            
        # サマリー行
        row = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "host": socket.gethostname(),
            "model": args.model,
            "tp": args.tp,
            "util": args.util,
            "max_len": args.max_len,
            "max_gen": args.max_gen,
            "num_prompts": args.num_prompts,
            "prefill_tokens": prefill_tokens,
            "decode_tokens": decode_tokens,
            "total_tokens": total_tokens,
            "elapsed_sec": round(dt, 6),
            "decode_tps": round(decode_tps, 3),
            "total_tps": round(total_tps, 3),
            "kv_cache_dtype": kv_dtype_str,
            "prefix_caching": prefix_cached if prefix_cached is not None else "unknown",
            "dtype": dtype_str,
            "quant": quant_str,
            "mem_csv": str(pathlib.Path(args.log_file).resolve()),
            "gpu_peak_sum_gb": round(peak_sum_gb, 3) if peak_sum_gb is not None else None,
        }
        for i, gb in per_gpu.items():
            row[f"gpu{i}_peak_gb"] = round(gb, 3)

        # 自動ファイル名（短縮タグ）
        kv_tag = _short_kv_tag(kv_dtype_str)
        pref_tag = _short_pref_tag(prefix_cached if prefix_cached is not None else "x")
        summary_name = make_summary_filename(args.max_len, args.max_gen, args.num_prompts, kv_tag, pref_tag)
        summary_path = pathlib.Path(summary_name)
        write_summary_csv(summary_path, row)
        print(f"[summary_csv] {summary_path.resolve()}")

    finally:
        if stop_ev: stop_ev.set()
        if th: th.join(timeout=5)
        summarize_csv(pathlib.Path(args.log_file))

if __name__ == "__main__":
    main()