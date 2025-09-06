# convert_to_awq.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, os, random, warnings, time, threading, subprocess, shutil, sys, types
from typing import List, Dict, Any
import psutil

# ===== 環境変数（できるだけ早く） =====
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TQDM_DISABLE", "1")
# safetensors の mmap 問題を根本回避（下の monkey patch と併用）
os.environ.setdefault("SAFETENSORS_FAST_OPEN", "0")
os.environ.setdefault("SAFETENSORS_DISABLE_MMAP", "1")

# ===== Triton を使わない経路前提でスタブ =====
if os.environ.get("AWQ_STUB_TRITON", "1") == "1":
    try:
        import triton  # noqa
    except BaseException:
        dummy = types.ModuleType("triton")
        dummy.__version__ = "0"
        sys.modules["triton"] = dummy

warnings.filterwarnings("ignore", category=UserWarning)

import torch
from transformers import AutoTokenizer
from awq import AutoAWQForCausalLM

# ---- RoPE 補修 ----
from inspect import signature
try:
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
except Exception:
    LlamaRotaryEmbedding = None

# ==== safetensors の mmap を使わないよう Transformers を monkey patch ====
def _patch_transformers_load_state_dict():
    try:
        import transformers.modeling_utils as mu
        from safetensors.torch import load_file as st_load_file

        def _no_mmap_load_state_dict(checkpoint_file, *args, **kwargs):
            if checkpoint_file.endswith(".safetensors"):
                # safetensors は CPU に非mmapでロード
                return st_load_file(checkpoint_file, device="cpu")
            # それ以外（.bin 等）は通常ロードを CPU に
            return torch.load(checkpoint_file, map_location="cpu")

        mu.load_state_dict = _no_mmap_load_state_dict
        print("[patch] transformers.modeling_utils.load_state_dict -> safetensors.torch.load_file(device='cpu')")
    except Exception as e:
        print(f"[patch warn] load_state_dict patch failed: {e}")

_patch_transformers_load_state_dict()

# -------------------- ユーティリティ --------------------
def log_gpu_and_ram():
    ts = time.strftime("%H:%M:%S")
    print(f"[GPU] {ts}")
    if shutil.which("nvidia-smi"):
        try:
            q = "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,name --format=csv,nounits,noheader"
            out = subprocess.check_output(f"nvidia-smi {q}", shell=True, text=True).strip().splitlines()
            for i, line in enumerate(out):
                util, used, total, temp, name = [x.strip() for x in line.split(",")]
                print(f"GPU{i}: {int(util):3d}% | {int(used):7d} / {int(total):7d} MiB | {int(temp):2d}C | {name}")
        except Exception as e:
            print(f"(nvidia-smi failed: {e})")
    else:
        print("nvidia-smi not found")
    vm = psutil.virtual_memory()
    rss_gb = psutil.Process().memory_info().rss / (1024**3)
    print(f"RAM:{vm.used/1024/1024/1024:7.1f} / {vm.total/1024/1024/1024:6.0f} GiB ({int(vm.percent):2d}%) | RSS:{rss_gb:6.1f} GiB")

def start_monitor_thread(interval_sec=10):
    def _loop():
        while getattr(t, "_run", True):
            log_gpu_and_ram()
            for _ in range(interval_sec):
                if not getattr(t, "_run", True):
                    break
                time.sleep(1)
    t = threading.Thread(target=_loop, daemon=True)
    t._run = True  # type: ignore
    t.start()
    return t

def stop_monitor_thread(t):
    if t:
        t._run = False  # type: ignore

def load_calib_texts(path: str, n_samples: int, max_chars: int) -> List[str]:
    texts = []
    files = []
    if path:
        if os.path.isdir(path):
            for root, _, fs in os.walk(path):
                for f in fs:
                    if f.endswith((".txt", ".jsonl", ".json")):
                        files.append(os.path.join(root, f))
        else:
            files = [path]
    for fp in files:
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                if s.startswith("{") and s.endswith("}"):
                    try:
                        obj = json.loads(s)
                        cand = obj.get("text") or obj.get("result") or obj.get("prompt") or ""
                        if cand:
                            s = str(cand)
                        else:
                            continue
                    except Exception:
                        pass
                texts.append(s[:max_chars])
    random.shuffle(texts)
    return texts[:n_samples] if n_samples > 0 else texts

def ensure_top_level_rope(model):
    core = getattr(model, "model", None)
    if core is None:
        return
    if getattr(core, "rotary_emb", None) is not None:
        return

    import torch.nn as nn
    class _StubRoPE(nn.Module):
        def forward(self, *args, **kwargs):
            return None
        __call__ = forward

    try:
        try:
            from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding as _LRE  # type: ignore
        except Exception:
            _LRE = None

        if _LRE is None:
            core.rotary_emb = _StubRoPE()
            print("[rope] attach STUB (no LlamaRotaryEmbedding)")
            return

        cfg = model.config
        try:
            sig = signature(_LRE.__init__)
            if "config" in sig.parameters:
                core.rotary_emb = _LRE(cfg)
            else:
                head_dim = cfg.hidden_size // cfg.num_attention_heads
                max_pos = getattr(cfg, "max_position_embeddings", 131072)
                theta   = getattr(cfg, "rope_theta", getattr(cfg, "rope_theta_base", 10000))
                kwargs = {}
                if "dim" in sig.parameters: kwargs["dim"] = head_dim
                if "head_dim" in sig.parameters: kwargs["head_dim"] = head_dim
                if "max_position_embeddings" in sig.parameters: kwargs["max_position_embeddings"] = max_pos
                if "base" in sig.parameters: kwargs["base"] = theta
                if "rope_theta" in sig.parameters: kwargs["rope_theta"] = theta
                core.rotary_emb = _LRE(**kwargs)
            print("[rope] attach LlamaRotaryEmbedding")
        except Exception as e:
            print(f"[rope] fallback to STUB: {e}")
            core.rotary_emb = _StubRoPE()
    except Exception as e:
        print(f"[rope] unexpected error, attach STUB: {e}")
        core.rotary_emb = _StubRoPE()

def safe_load_model(model_id: str, torch_dtype):
    # 明示メモリ制限（H100 80GB×可視枚数, CPU 512GiB）
    n_gpu = torch.cuda.device_count()
    max_memory = {f"cuda:{i}": "78GiB" for i in range(n_gpu)}  # 余裕を確保
    max_memory["cpu"] = "512GiB"
    offload_folder = os.path.abspath("./offload_awq")
    os.makedirs(offload_folder, exist_ok=True)

    tries = [
        {"name": "balanced",   "kwargs": dict(device_map="balanced")},
        {"name": "sequential", "kwargs": dict(device_map="sequential")},
        {"name": "None",       "kwargs": dict(device_map=None)},
    ]
    last_err = None
    for idx, t in enumerate(tries, 1):
        print(f">> loading BF16 model (try {idx}: device_map={t['name']})")
        try:
            model = AutoAWQForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                max_memory=max_memory,
                offload_folder=offload_folder,
                **t["kwargs"],
            )
            return model
        except Exception as e:
            print(f"[warn] load try {idx} failed: {type(e).__name__}: {e}")
            last_err = e
            time.sleep(1)
    raise last_err  # type: ignore

# -------------------- main --------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--calib", default=None)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--max-chars", type=int, default=2048)
    p.add_argument("--w-bits", type=int, default=4)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--zero-point", type=int, default=1)
    args = p.parse_args()

    torch.set_grad_enabled(False)

    # CUDA 事前チェック（デバイス未検出のループ防止）
    if torch.cuda.device_count() == 0 or not torch.cuda.is_available():
        raise SystemExit("[fatal] CUDA が利用できません。CUDA_VISIBLE_DEVICES/ドライバ/環境を確認してください。")

    mon = start_monitor_thread(10)
    try:
        print(">> loading tokenizer")
        tok = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=True)
        log_gpu_and_ram()

        model = safe_load_model(args.model, torch.bfloat16)
        ensure_top_level_rope(model)
        # ここで必ず存在させる（無ければ即座に分かるように）
        assert hasattr(model.model, "rotary_emb"), "[fatal] rotary_emb not attached"
        print(f"[rope] ok: {type(model.model.rotary_emb).__name__}")

        print(">> preparing calib data")
        calib_texts = load_calib_texts(args.calib, args.samples, args.max_chars) if args.calib else \
                      (["Calibration sample."] * args.samples)

        quant_cfg: Dict[str, Any] = {
            "w_bit": args.w_bits,
            "q_group_size": args.group_size,
            "zero_point": bool(args.zero_point),
            # "version": "GEMM",  # Triton 不要経路（必要なら解禁）
        }
        print(f">> quantizing: w_bit={quant_cfg['w_bit']}, q_group_size={quant_cfg['q_group_size']}, zero_point={quant_cfg['zero_point']}")

        with torch.no_grad():
            model.quantize(tokenizer=tok, calib_data=calib_texts, quant_config=quant_cfg)

        print(">> saving quantized AWQ")
        os.makedirs(args.out, exist_ok=True)
        model.save_quantized(args.out, format="awq", safetensors=True)
        tok.save_pretrained(args.out)
        print(">> done:", args.out)
    finally:
        stop_monitor_thread(mon)

if __name__ == "__main__":
    main()
