#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vLLM 起動 + メモリCSVロギング（親のみ）
依存: psutil, nvidia-ml-py もしくは pynvml
"""

# --- must be at the very top ---
import os, multiprocessing as mp

# 余計なバックエンドを抑止
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
os.environ.setdefault("VLLM_USE_V1", "0")  # 必要なら

# これを最初に追加（必ず vllm を import する前）
os.environ.pop("VLLM_MAX_CONCURRENT_WORKERS", None)
print("VLLM_MAX_CONCURRENT_WORKERS =", os.environ.get("VLLM_MAX_CONCURRENT_WORKERS"))


# vLLM ワーカーは fork に（Linux 前提）
try:
    mp.set_start_method("fork", force=True)
except RuntimeError:
    pass
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "fork")

print(f"[debug] mp start method={mp.get_start_method()}  "
      f"NO_TORCHVISION={os.environ.get('TRANSFORMERS_NO_TORCHVISION')}")
# --- add above this line ---

import csv, time, socket, argparse, threading, pathlib, sys
from datetime import datetime

# ===== OOM対策: 親・子共通で有効 =====
os.environ.setdefault("PYTORCH_DISABLE_DYNAMO", "1")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512,garbage_collection_threshold:0.9")


# ulimit 相当（権限なければ無視）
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

# 子プロセスでは __name__ は "__mp_main__" になる
def is_worker_process() -> bool:
    return __name__ == "__mp_main__"

# ===== メモリロガー（遅延import・親のみ起動） =====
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
        # 遅延 import（子での再実行を避ける）
        import psutil
        try:
            # nvidia-ml-py は pynvml と互換API
            import pynvml as N
            N.nvmlInit()
            have_nv = True
        except Exception:
            N = None
            have_nv = False

        # 列定義
        head = _snapshot(psutil, N, have_nv)
        cols = list(head.keys())
        for i in range(8):  # H100×8想定で列を先行確保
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

# ===== メイン =====
def main():
    _raise_rlimits()

    ap = argparse.ArgumentParser()
    ap.add_argument("--log-file", default="mem_log.csv")
    ap.add_argument("--log-interval", type=float, default=2.0)
    ap.add_argument("--model", default="QuixiAI/DeepSeek-R1-0528-AWQ")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--util", type=float, default=0.90)
    ap.add_argument("--prompt", default="Solve: ∫_0^1 x^2 dx")
    args = ap.parse_args()

    # 親だけロガー起動
    stop_ev = th = None
    if not is_worker_process():
        stop_ev, th = start_mem_logger(args.log_file, args.log_interval)

    # --- 追加：重い依存を親でプリロードして子にCoW共有させる ---
    def _preload_heavy_modules():
        import importlib  # noqa: F401
        import sympy      # noqa: F401
        from torch.utils import checkpoint  # noqa: F401
        from torch.fx.experimental import symbolic_shapes  # noqa: F401
        import transformers  # noqa: F401
        # ここでは torch.cuda を絶対に触らない（CUDAコンテキストが親に張り付くため）

    _preload_heavy_modules()
    # --- ここまで追加 ---


    from vllm import LLM, SamplingParams

    try:
        llm = LLM(
            model="QuixiAI/DeepSeek-R1-0528-AWQ",
            quantization="awq_marlin",
            dtype="float16",
            tensor_parallel_size=8,
            max_model_len=16384,
            enforce_eager=True,
        )

        sp = SamplingParams(temperature=0.2, top_p=0.9, max_tokens=512)
        out = llm.generate([args.prompt], sp)[0].outputs[0].text
        print(out)
    finally:
        if stop_ev:
            stop_ev.set()
        if th:
            th.join(timeout=5)

if __name__ == "__main__":
    main()
