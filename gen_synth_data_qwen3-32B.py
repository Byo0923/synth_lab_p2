#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_synth_data_qwen3-32B.py

Qwen3-32B 統合推論スクリプト
  - task切替でプロンプト生成のみ差し替え: --task {ocr, deepmath}
  - BACKEND 切替で vLLM / HF を選択可能 (既定: vllm)
  - 再開用キャッシュ、VRAMモニタ、最大トークン長ログなど従来機能は共通

環境変数:
  BACKEND=hf|vllm         # 既定: vllm
  BATCH_SIZE=int          # 既定: 4（arg未指定時）
  USE_CACHE=0|1           # HF generate(use_cache) 切替 (既定: 1)
  ATTN_IMPL=auto|flash_attention_2|eager   # HF の attn 実装 (既定:auto)
  VLLM_GPU_UTIL=0.90      # vLLM gpu_memory_utilization (既定:0.90)
  PROMPT_TOKEN_LIMIT=int  # 入力トークン上限（既定: 15*1024）
  MAX_NEW_TOKENS=int      # 生成トークン上限（既定: 15*1024）
"""

import os, sys, re, shutil, json, argparse, threading, time, subprocess, logging, traceback, random
from pathlib import Path
from datetime import datetime

import torch
from tqdm import tqdm
from transformers import (
    AutoConfig, AutoModelForCausalLM, AutoTokenizer,
    GenerationConfig, set_seed, logging as hf_logging,
)

# '30k+512' のような表記に対応
from parse_int_env import parse_int_env

# ========== モード別デフォルト ==========
TASK_CHOICES = ("ocr", "deepmath", "make_data")

DEFAULTS = {
    "ocr": {
        "out_dir": "synthetic_data/Qwen3-32B/from_ocr/harvard",
        "log_dir": "logs/Qwen3-32B/from_ocr/harvard",
        "input_jsonl": "/home/Competition2025/P07/shareP07/JinseiShiraishi/data_synth/ocr/cleaned_outputs/harvard.jsonl",
        "cache_path":  "/home/Competition2025/P07/shareP07/K_Nishizawa/synth_lab/cache/OCR/harvard",
        "log_tag": "Qwen3-32B_from_OCR",
        "vram_tag": "Qwen3-32B_vllm_OCR_vram_usage.csv",
    },
    "deepmath": {
        "out_dir": "synthetic_data/Qwen3-32B/from_DeepMath_103k" ,
        "log_dir": "/home/Competition2025/P07/shareP07/K_Nishizawa/synth_lab/logs/Qwen3-32B/from_DeepMath_103k/0000",
        "input_jsonl": "/home/Competition2025/P07/shareP07/K_Nishizawa/synth_lab/SeedData/DeepMath103k/0000.jsonl",
        "cache_path":  "/home/Competition2025/P07/shareP07/K_Nishizawa/synth_lab/cache/Qwen3-32B_from_DeepMath_103k/0000",
        "log_tag": "Qwen3-32B_from_DeepMath_103k",
        "vram_tag": "Qwen3-32B_vllm_DeepMath_vram_usage.csv",
    },
    "make_data": {
        "out_dir": "synthetic_data/Qwen3-32B/from_ocr/harvard-input" ,
        "log_dir": "logs/Qwen3-32B/from_ocr/harvard-input",
        "input_jsonl": "/home/Competition2025/P07/shareP07/K_Nishizawa/synth_lab/synthetic_data/Qwen3-32B/from_OCR/harvard/data_20250812101312_9083.jsonl",
        "cache_path":  "/home/Competition2025/P07/shareP07/K_Nishizawa/synth_lab/cache/OCR/harvard-input",
        "log_tag": "Qwen3-32B_from_OCR",
        "vram_tag": "Qwen3-32B_vllm_OCR_vram_usage.csv",
    },    
}

# ========== 引数 ==========
def parse_args():
    p = argparse.ArgumentParser(description="Qwen3-32B inference (vLLM/HF) unified with resume cache")
    p.add_argument("--task", choices=TASK_CHOICES, required=True, help="プロンプト生成モード: ocr / deepmath")
    p.add_argument("--input-jsonl", default=None, help="入力JSONLのパス（未指定ならtask既定値）")
    p.add_argument("--out-dir", default=None, help="生成データの保存先（未指定ならtask既定値）")
    p.add_argument("--log-dir", default=None, help="LOGの保存先（未指定ならtask既定値）")
    p.add_argument("--cache-path",  default=None, help="途中再開用キャッシュファイル（未指定ならtask既定値）")
    p.add_argument("--batch-size",  type=int, default=None, help="バッチサイズ。未指定なら環境変数BATCH_SIZE、なければ4")
    p.add_argument("--model-name",  default="Qwen/Qwen3-32B", help="HuggingFaceモデル名（既定: Qwen/Qwen3-32B）")
    p.add_argument("--gpu-limit-gib", type=int, default=75, help="device_map=auto の各GPU最大メモリ(GiB)上限（HF用）")
    p.add_argument("--prompts-toml", default="prompts_make_question.toml", help="OCRモード用 prompts.toml のパス")
    return p.parse_args()

# ========== グローバル設定 ==========
PROMPT_TOKEN_LIMIT = parse_int_env("PROMPT_TOKEN_LIMIT", 15*1024)
MAX_NEW_TOKENS     = parse_int_env("MAX_NEW_TOKENS",     15*1024)

# 行バッファリング
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)

# 一時ディレクトリ
os.environ.setdefault("TMPDIR", "/dev/shm/pillow_cache")
os.makedirs(os.environ["TMPDIR"], exist_ok=True)

# Triton キャッシュ
os.environ.setdefault("TRITON_CACHE_DIR", "/dev/shm/triton_cache")
os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)

# ========== vLLM import 遅延 ==========
def _maybe_import_vllm():
    from vllm import LLM, SamplingParams
    return LLM, SamplingParams

# ========== 便利ログ ==========
def _env_snapshot(model_name):
    try:
        import vllm
        vllm_ver = getattr(vllm, "__version__", "unknown")
    except Exception:
        vllm_ver = "not_imported"
    info = {
        "python": sys.version.replace("\n"," "),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "num_gpus": torch.cuda.device_count(),
        "model_name": model_name,
        "BACKEND": os.getenv("BACKEND","(unset)"),
        "BATCH_SIZE": os.getenv("BATCH_SIZE","(unset)"),
        "PROMPT_TOKEN_LIMIT": PROMPT_TOKEN_LIMIT,
        "MAX_NEW_TOKENS": MAX_NEW_TOKENS,
        "VLLM_GPU_UTIL": os.getenv("VLLM_GPU_UTIL","(unset)"),
        "ATTN_IMPL": os.getenv("ATTN_IMPL","(unset)"),
        "vllm_version": vllm_ver,
    }
    logging.info("ENV SNAPSHOT: %s", info)
    for i in range(torch.cuda.device_count()):
        try:
            logging.info("GPU[%d]: %s", i, torch.cuda.get_device_name(i))
        except Exception:
            pass

def _gpu_snapshot(prefix="GPU SNAPSHOT"):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            encoding="utf-8"
        ).strip()
        logging.info("%s:\n%s", prefix, out)
    except Exception as e:
        logging.info("%s: nvidia-smi failed: %s", prefix, e)

class StallLogger(threading.Thread):
    def __init__(self, label: str, interval: float = 300.0):
        super().__init__(daemon=True)
        self.label = label
        self.interval = interval
        self._stop = threading.Event()
        self._t0 = time.time()
    def run(self):
        while not self._stop.is_set():
            elapsed = time.time() - self._t0
            logging.info("[STALL] waiting in %s (%.1fs elapsed)...", self.label, elapsed)
            _gpu_snapshot(prefix=f"GPU SNAPSHOT while waiting: {self.label}")
            self._stop.wait(self.interval)
    def stop(self):
        self._stop.set()

# ========== VRAMモニタ ==========
max_vram_usage = []
_monitor_stop = threading.Event()

def get_gpu_memory():
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,nounits,noheader'],
            encoding='utf-8'
        )
        return [int(x) for x in out.strip().splitlines()]
    except Exception as e:
        logging.warning("nvidia-smi 呼び出しに失敗: %s", e)
        return []

def _monitor_vram(log_path: str, interval: float = 5.0):
    global max_vram_usage
    usage = get_gpu_memory()
    if not usage:
        logging.warning("VRAMモニタ: GPU情報が取得できませんでした。ログをスキップします。")
        return
    usage_gib = [u / 1024 for u in usage]
    max_vram_usage = usage_gib[:]
    with open(log_path, 'w') as f:
        f.write("timestamp," + ",".join(f"GPU({i}) [GiB]" for i in range(len(usage))) + "\n")
        while not _monitor_stop.is_set():
            usage = get_gpu_memory()
            if usage:
                usage_gib = [u / 1024 for u in usage]
                for i, u in enumerate(usage_gib):
                    if u > max_vram_usage[i]:
                        max_vram_usage[i] = u
                ts = time.strftime("%Y-%m-%d %H:%M:%S")
                f.write(ts + "," + ",".join(f"{u:.2f}" for u in usage_gib) + "\n")
                f.flush()
            time.sleep(interval)

# ========== トークン関連 ==========
def truncate_to_tokens(text: str, tokenizer, max_tokens: int) -> str:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    ids = ids[:max_tokens]
    return tokenizer.decode(ids, skip_special_tokens=True)

def count_tokens(text: str, tokenizer) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))

def get_processed_num():
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            return int(f.read().strip() or "0")
    except Exception:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        return 0

max_prompt_tokens_seen = 0
max_output_tokens_seen = 0
max_total_tokens_seen  = 0

def _maybe_log_token_max(prompt_len: int, output_len: int):
    global max_prompt_tokens_seen, max_output_tokens_seen, max_total_tokens_seen
    total_len = prompt_len + output_len
    if prompt_len > max_prompt_tokens_seen:
        logging.info("[MAX TOKENS] New max prompt tokens: %d (prev %d)", prompt_len, max_prompt_tokens_seen)
        max_prompt_tokens_seen = prompt_len
    if output_len > max_output_tokens_seen:
        logging.info("[MAX TOKENS] New max output tokens: %d (prev %d)", output_len, max_output_tokens_seen)
        max_output_tokens_seen = output_len
    if total_len > max_total_tokens_seen:
        logging.info("[MAX TOKENS] New max total tokens: %d = prompt(%d) + output(%d) (prev %d)",
                     total_len, prompt_len, output_len, max_total_tokens_seen)
        max_total_tokens_seen = total_len
    return True

# ========== HF 互換パッチ ==========
def patch_prep_inputs_if_needed(model):
    try:
        model_cls = model.__class__
        _orig_prep = model_cls.prepare_inputs_for_generation
        def _patched_prepare_inputs_for_generation(self, input_ids, **model_kwargs):
            outputs = _orig_prep(self, input_ids, **model_kwargs)
            attn = outputs.get("attention_mask", None)
            pkvs = model_kwargs.get("past_key_values", None)
            if attn is not None and pkvs is not None and hasattr(pkvs, "get_max_length"):
                expected = pkvs.get_max_length()
                actual = attn.size(-1)
                if actual != expected:
                    pad_len = expected - actual
                    if pad_len > 0:
                        pad = torch.ones(
                            attn.shape[:-1] + (pad_len,),
                            dtype=attn.dtype,
                            device=attn.device,
                        )
                        outputs["attention_mask"] = torch.cat([attn, pad], dim=-1)
            return outputs
        model_cls.prepare_inputs_for_generation = _patched_prepare_inputs_for_generation
        logging.info("[INFO] Patched prepare_inputs_for_generation for attention_mask auto-padding")
    except Exception as e:
        logging.warning("prepare_inputs_for_generation パッチをスキップ: %s", e)

    try:
        for name, module in list(sys.modules.items()):
            if name.endswith("modeling_deepseek"):
                if hasattr(module, "DynamicCache"):
                    cls = module.DynamicCache
                    if not hasattr(cls, "get_max_length") and hasattr(cls, "get_seq_length"):
                        cls.get_max_length = cls.get_seq_length
                        logging.info(f"[INFO] Patched DynamicCache.get_max_length in module {name}")
                break
    except Exception as e:
        logging.debug("DynamicCache の互換パッチは不要/失敗: %s", e)

# ========== モデル/トークナイザ構築 ==========
def _build_hf_model_and_tokenizer(model_name: str, NUM_GPUS: int, GPU_LIMIT_GIB: int):
    logging.info("[2/6] Loading config …")
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)

    max_mem_map = {i: f"{GPU_LIMIT_GIB}GiB" for i in range(NUM_GPUS)}
    logging.info(f"• max_memory map: {max_mem_map}")

    attn_impl = os.getenv("ATTN_IMPL", "auto")
    attn_kw = {}
    if attn_impl == "flash_attention_2":
        attn_kw["attn_implementation"] = "flash_attention_2"
    elif attn_impl == "eager":
        attn_kw["attn_implementation"] = "eager"
    else:
        try:
            import flash_attn  # noqa: F401
            attn_kw["attn_implementation"] = "flash_attention_2"
            logging.info("flash_attn が検出されました。flash_attention_2 を使用します。")
        except Exception:
            logging.info("flash_attn 未検出。デフォルトのアテンション実装を使用します。")

    logging.info("[4/6] Loading model onto GPUs …")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        config=config,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
        max_memory=max_mem_map,
        low_cpu_mem_usage=True,
        **attn_kw,
    )
    try:
        print(model.hf_device_map)
    except Exception:
        pass
    model.tie_weights()
    model.eval()
    patch_prep_inputs_if_needed(model)
    logging.info("✅ Model loaded")

    logging.info("[5/6] Loading tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    logging.info("✅ Tokenizer loaded")
    return model, tokenizer

def _build_vllm_and_params(model_name: str, NUM_GPUS: int):
    LLM, SamplingParams = _maybe_import_vllm()
    gpu_util = float(os.getenv("VLLM_GPU_UTIL", "0.90"))
    logging.info("[4/6] Initializing vLLM engine … (tensor_parallel_size=%d, gpu_memory_utilization=%.2f)", NUM_GPUS, gpu_util)
    llm = LLM(
        model=model_name,
        dtype="bfloat16",
        trust_remote_code=True,
        tensor_parallel_size=max(1, NUM_GPUS),
        gpu_memory_utilization=gpu_util,
    )
    try:
        eng = llm.llm_engine
        mcfg = eng.model_config
        pcfg = eng.parallel_config
        scfg = eng.scheduler_config
        logging.info("vLLM MODEL CONFIG: max_model_len=%s, dtype=%s", str(getattr(mcfg,"max_model_len",None)), str(getattr(mcfg,"dtype",None)))
        logging.info("vLLM PARALLEL CONFIG: tensor_parallel_size=%s, pipeline_parallel_size=%s", str(getattr(pcfg,"tensor_parallel_size",None)), str(getattr(pcfg,"pipeline_parallel_size",None)))
        logging.info("vLLM SCHEDULER CONFIG: max_num_seqs=%s", str(getattr(scfg,"max_num_seqs",None)))
    except Exception as e:
        logging.info("vLLM config dump failed: %s", e)

    logging.info("✅ vLLM engine ready")
    return llm, SamplingParams

# ========== プロンプト生成（タスク切替） ==========
def _load_ocr_prompts(prompts_toml_path: str):
    try:
        import tomllib  # py3.11+
    except Exception:
        import tomli as tomllib
    with open(prompts_toml_path, "rb") as f:
        cfg = tomllib.load(f)
    templates = [
        cfg["prompts"]["PROMPT_A"],
        cfg["prompts"]["PROMPT_B"],
        cfg["prompts"]["PROMPT_C"],
        cfg["prompts"]["PROMPT_D"],
    ]
    from itertools import cycle
    return cycle(templates)

# lazy import: DeepMath
_generate_prompt_fn = None
def _ensure_deepmath_import():
    global _generate_prompt_fn
    if _generate_prompt_fn is None:
        from generate_prompt_from_DeepMath103 import generate_prompt
        _generate_prompt_fn = generate_prompt
    return _generate_prompt_fn

def build_prompts(task: str, obj: dict, batch_size: int, seed: int, ocr_cycle=None):
    """タスク別に raw_prompts(list[str]) を作る。戻り値は list[str]"""
    raw_prompts = []
    if task == "ocr":
        if ocr_cycle is None:
            raise RuntimeError("OCR templates not loaded")
        text_in = str(obj.get("text", ""))
        for _ in range(4):
            base = next(ocr_cycle)
            raw_prompts.append(f"{base}{text_in}\n>>>")  # 従来どおり終端 '>>>'
        return raw_prompts
    
    if task == "make_data":
        if ocr_cycle is None:
            raise RuntimeError("OCR templates not loaded")
        text_in = str(obj.get("result", ""))
        for _ in range(4):
            base = next(ocr_cycle)
            raw_prompts.append(f"{base}{text_in}\n>>>")  # 従来どおり終端 '>>>'
        return raw_prompts
    
    # deepmath
    gen = _ensure_deepmath_import()
    n = max(1, batch_size // 4)
    for _ in range(n):
        out = gen(obj, seed) if gen.__code__.co_argcount >= 2 else gen()
        if isinstance(out, (list, tuple)):
            raw_prompts.extend([str(x) for x in out])
        else:
            raw_prompts.append(str(out))
    return raw_prompts

# ========== 共通ループ（HF / vLLM） ==========
def run_hf_loop(task, model, tokenizer, gcfg: GenerationConfig, batch_size: int,
                use_cache_flag: bool, input_jsonl: str, cache_path: str,
                ocr_cycle):
    logging.info("------------------------------------------------------")
    logging.info("      Setup complete. Beginning generation.       ")
    tok = tokenizer

    processed_num = get_processed_num()
    logging.info("RESUME: processed_num=%d (cache_path=%s)", processed_num, cache_path)

    # 入力行数（進捗用）
    CHUNK_SIZE = 1 << 20
    total_lines = 0
    with open(input_jsonl, "rb") as f:
        for buf in iter(lambda: f.read(CHUNK_SIZE), b""):
            total_lines += buf.count(b"\n")
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                total_lines += 1
    logging.info("INPUT SUMMARY: total_lines=%d", total_lines)

    count_line = 0
    with open(input_jsonl, "r", encoding="utf-8") as r:
        for line in tqdm(r, total=total_lines, unit="lines", desc="Processing(vLLM)"):
            count_line += 1
            logging.info(f"===== count_line {count_line} / {total_lines} =====")
            if not line.strip():
                logging.warning("Line No.%d is blank → skip", count_line)
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                logging.warning("Line No.%d is JSONDecodeError → skip", count_line)
                continue
            if count_line <= processed_num:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                logging.warning("Line No.%d is JSONDecodeError → skip", count_line)
                continue

            raw_prompts = build_prompts(task, obj, batch_size, seed, ocr_cycle)
            # 長さチェックとトリム
            prompt_token_lens = [count_tokens(p, tok) for p in raw_prompts]
            logging.info("[HF] prompt_token_lens=%s (limit=%d)", prompt_token_lens, PROMPT_TOKEN_LIMIT)

            prompts = []
            trimmed_cnt = 0
            for i, p in enumerate(raw_prompts):
                before = prompt_token_lens[i]
                t = truncate_to_tokens(p, tok, PROMPT_TOKEN_LIMIT)
                after = count_tokens(t, tok)
                if before > after or before > PROMPT_TOKEN_LIMIT:
                    trimmed_cnt += 1
                    logging.warning("Prompt[%d] truncated: %d → %d tokens (limit=%d)", i, before, after, PROMPT_TOKEN_LIMIT)
                prompts.append(t)
            if trimmed_cnt:
                logging.warning("Total trimmed: %d / %d prompts (limit=%d)", trimmed_cnt, len(raw_prompts), PROMPT_TOKEN_LIMIT)

            inputs = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=PROMPT_TOKEN_LIMIT)
            input_lens = inputs["attention_mask"].sum(dim=1).tolist()
            logging.info("[HF] input_lens=%s; gcfg.max_new_tokens=%s", input_lens, str(gcfg.max_new_tokens))

            stall = StallLogger("HF.generate"); stall.start()
            try:
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        generation_config=gcfg,
                        use_cache=bool(use_cache_flag),
                        return_dict_in_generate=True,
                        output_attentions=False,
                        output_scores=False,
                        pad_token_id=tok.eos_token_id,
                    )
            finally:
                stall.stop()

            seqs = outputs.sequences if hasattr(outputs, "sequences") else outputs
            if hasattr(outputs, "sequences_attention_mask") and outputs.sequences_attention_mask is not None:
                seq_lens = outputs.sequences_attention_mask.sum(dim=1).tolist()
            else:
                seq_lens = [int(seqs.size(1))] * len(input_lens)

            gen_lens = [max(0, sl - il) for sl, il in zip(seq_lens, input_lens)]
            for il, gl in zip(input_lens, gen_lens):
                _maybe_log_token_max(il, gl)
            logging.info("[HF] gen_lens=%s", gen_lens)

            results = tok.batch_decode(seqs, skip_special_tokens=True)
            logging.info("✅ Generation complete")

            with open(out_path, "a", encoding="utf-8") as f:
                for p, rtxt in zip(prompts, results):
                    record = {"prompt": p, "result": rtxt if isinstance(rtxt, str) else str(rtxt)}
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

            processed_num += 1  # ← 1行処理したので +1（行数ベースに統一）
            with open(cache_path, "w", encoding="utf-8") as cf:
                cf.write(str(processed_num)); cf.flush(); os.fsync(cf.fileno())

def run_vllm_loop(task, llm, SamplingParams, model_name: str, gcfg: GenerationConfig, batch_size: int,
                  input_jsonl: str, cache_path: str, ocr_cycle):
    logging.info("------------------------------------------------------")
    logging.info("      Setup complete (vLLM). Beginning generation.       ")

    sp = SamplingParams(max_tokens=MAX_NEW_TOKENS, temperature=0.0, top_p=1.0)
    tok_for_count = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    processed_num = get_processed_num()
    logging.info("RESUME: processed_num=%d (cache_path=%s)", processed_num, cache_path)

    # 入力行数（進捗用）
    CHUNK_SIZE = 1 << 20
    total_lines = 0
    with open(input_jsonl, "rb") as f:
        for buf in iter(lambda: f.read(CHUNK_SIZE), b""):
            total_lines += buf.count(b"\n")
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                total_lines += 1
    logging.info("INPUT SUMMARY: total_lines=%d", total_lines)

    try:
        eng = llm.llm_engine
        ctx = int(getattr(eng.model_config, "max_model_len", 32768))
    except Exception:
        ctx = 32768

    count_line = 0
    with open(input_jsonl, "r", encoding="utf-8") as r:
        for line in tqdm(r, total=total_lines, unit="lines", desc="Processing(vLLM)"):
            count_line += 1
            logging.info(f"===== count_line {count_line} / {total_lines} =====")
            if not line.strip():
                logging.warning("Line No.%d is blank → skip", count_line)
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                logging.warning("Line No.%d is JSONDecodeError → skip", count_line)
                continue
            if count_line <= processed_num:
                continue

            raw_prompts = build_prompts(task, obj, batch_size, seed, ocr_cycle)
            prompt_token_lens = [count_tokens(p, tok_for_count) for p in raw_prompts]
            logging.info("[vLLM] prompt_token_lens=%s (limit=%d)", prompt_token_lens, PROMPT_TOKEN_LIMIT)

            prompts, trimmed_cnt = [], 0
            for i, p in enumerate(raw_prompts):
                before = prompt_token_lens[i]
                t = truncate_to_tokens(p, tok_for_count, PROMPT_TOKEN_LIMIT)
                after = count_tokens(t, tok_for_count)
                if before > after or before > PROMPT_TOKEN_LIMIT:
                    trimmed_cnt += 1
                    logging.warning("Prompt[%d] truncated: %d → %d tokens (limit=%d)", i, before, after, PROMPT_TOKEN_LIMIT)
                prompts.append(t)
            if trimmed_cnt:
                logging.warning("Total trimmed: %d / %d prompts (limit=%d)", trimmed_cnt, len(raw_prompts), PROMPT_TOKEN_LIMIT)

            worst_prompt = max((count_tokens(p, tok_for_count) for p in prompts), default=0)
            if worst_prompt + MAX_NEW_TOKENS > ctx:
                logging.warning("[vLLM] prompt_len(%d)+MAX_NEW_TOKENS(%d) exceeds ctx(%d). Generation may hang/fail.",
                                worst_prompt, MAX_NEW_TOKENS, ctx)

            logging.info("[5/5] Generating with vLLM… (batch=%d)", len(prompts))
            stall = StallLogger("vLLM.generate"); stall.start()
            t0 = time.time()
            try:
                outputs = llm.generate(prompts, sp)
            finally:
                stall.stop()
            logging.info("vLLM.generate done in %.2f sec", time.time() - t0)

            with open(out_path, "a", encoding="utf-8") as f:
                for p, o in zip(prompts, outputs):
                    prompt_len = len(getattr(o, "prompt_token_ids", []) or [])
                    gen_len = 0
                    text_out = ""
                    if o.outputs:
                        text_out = o.outputs[0].text
                        if hasattr(o.outputs[0], "token_ids") and o.outputs[0].token_ids is not None:
                            gen_len = len(o.outputs[0].token_ids)
                        else:
                            gen_len = len(tok_for_count.encode(text_out, add_special_tokens=False))
                    _maybe_log_token_max(prompt_len, gen_len)
                    record = {"prompt": p, "result": text_out if isinstance(text_out, str) else str(text_out)}
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

            processed_num += 1  # ← 1行処理ごとに +1（行数ベース）
            with open(cache_path, "w", encoding="utf-8") as f:
                f.write(str(processed_num)); f.flush(); os.fsync(f.fileno())
# ========== main ==========
if __name__ == "__main__":
    args = parse_args()
    task = args.task
    assert task in TASK_CHOICES

    model_name = args.model_name
    GPU_LIMIT_GIB = args.gpu_limit_gib

    # ログセットアップ
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    job_id = os.getenv("SLURM_JOB_ID")
    run_tag = job_id if job_id is not None else timestamp

    log_dir = DEFAULTS[task]["log_dir"]
    log_tag = DEFAULTS[task]["log_tag"]
    LOG_FILE      = f"{log_dir}/{run_tag}_{log_tag}.log"
    VRAM_LOG_FILE = f"{log_dir}/{run_tag}_{DEFAULTS[task]['vram_tag']}"

    Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
    Path(VRAM_LOG_FILE).parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)]
    )

    hf_logging.set_verbosity_debug()
    logging.info("▶︎ Logging initialized; output to %s", LOG_FILE)

    # 入出力パス
    input_jsonl = args.input_jsonl or DEFAULTS[task]["input_jsonl"]
    cache_path  = args.cache_path  or DEFAULTS[task]["cache_path"]
    out_dir  = args.out_dir  or DEFAULTS[task]["out_dir"]
    log_dir  = args.log_dir  or DEFAULTS[task]["log_dir"]

    # 出力ファイル
    os.system(f"mkdir -p {out_dir}")
    current_time_no_symbols = datetime.now().strftime("%Y-%m-%d %H:%M:%S").replace("-", "").replace(":", "").replace(" ", "")
    out_name = f"generated_data_{current_time_no_symbols}_{run_tag}.jsonl"
    out_path = f"{out_dir}/{out_name}"
    if not os.path.exists(out_path):
        with open(out_path, "w", encoding="utf-8"):
            pass
    logging.info("WILL WRITE: %s", out_path)

    # 乱数シード
    pid = os.getpid()
    seed = int(pid) + int(datetime.now().timestamp())
    random.seed(seed); set_seed(seed)
    logging.info("Setting seed : %d", seed)

    # 環境スナップショット
    _env_snapshot(model_name)
    _gpu_snapshot(prefix="GPU SNAPSHOT at start")

    # VRAMモニタ
    monitor_thread = threading.Thread(target=_monitor_vram, args=(VRAM_LOG_FILE, 5.0), daemon=True)
    monitor_thread.start()
    logging.info("▶︎ VRAM monitoring started; logging to %s", VRAM_LOG_FILE)

    # 速度系
    try: torch.backends.cuda.matmul.allow_tf32 = True
    except Exception: pass
    try: torch.set_float32_matmul_precision("high")
    except Exception: pass

    # 生成設定
    gcfg = GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=0.0,
        top_p=1.0,
        repetition_penalty=1.0,
        do_sample=False
    )
    logging.info("✅ GenerationConfig set: %s", gcfg)

    # バッチサイズ
    env_batch  = int(os.getenv("BATCH_SIZE", "4"))
    batch_size = args.batch_size if args.batch_size is not None else env_batch
    logging.info("Effective batch_size=%d (env BATCH_SIZE=%d, arg=%s)",
                 batch_size, env_batch, str(args.batch_size))

    # OCRテンプレ（必要時のみ）
    ocr_cycle = None
    if task == "ocr" or "make_data":
        try:
            ocr_cycle = _load_ocr_prompts(args.prompts_toml)
        except Exception as e:
            logging.error("OCR用 prompts.toml の読み込みに失敗: %s", e)
            raise

    backend = os.getenv("BACKEND", "vllm").lower()
    use_cache_flag = int(os.getenv("USE_CACHE", "1"))
    NUM_GPUS = torch.cuda.device_count()
    logging.info(f"✅ Detected {NUM_GPUS} GPU(s)")
    logging.info("Selected BACKEND = %s", backend)

    try:
        if backend == "vllm":
            llm, SamplingParams = _build_vllm_and_params(model_name, NUM_GPUS)
            run_vllm_loop(task, llm, SamplingParams, model_name, gcfg, batch_size,
                          input_jsonl, cache_path, ocr_cycle)
            logging.info("Using vllm")
        else:
            model, tokenizer = _build_hf_model_and_tokenizer(model_name, NUM_GPUS, GPU_LIMIT_GIB)
            run_hf_loop(task, model, tokenizer, gcfg, batch_size, use_cache_flag,
                        input_jsonl, cache_path, ocr_cycle)
            logging.info("Using transformers")
    except Exception as e:
        logging.error("エラー発生: %s", e)
        logging.error(traceback.format_exc())
    finally:
        _monitor_stop.set()
        try: monitor_thread.join(timeout=2.0)
        except Exception: pass
        logging.info("▶︎ Script finished. Max VRAM usage (GiB): %s",
                     ", ".join(f"{u:.2f}" for u in max_vram_usage) if max_vram_usage else "N/A")
        logging.info("Output JSONL: %s", out_path)
