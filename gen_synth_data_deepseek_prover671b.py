#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BF16 → 4bit 量子化＋推論スクリプト
"""
# python gen_synth_data_deepseek_prover671b.py [GPU Num Int. 8 or 6] 

from pathlib import Path

model_dir = Path("/home/Competition2025/P05/shareP05/models/quantized_prover_v2_4bit")
BASE_TOKENIZER_DIR = Path("/home/Competition2025/P05/shareP05/models/quantized_prover_v2_4bit")
GPU_LIMIT_GIB = 70
map_path = Path("/home/Competition2025/P05/shareP05/workspace/knishizawa/synth_lab_p2/custom_device_map_8GPU.json")
# GPU_LIMIT_GIB = 78
# map_path = Path("/home/Competition2025/P07/shareP07/K_Nishizawa/synth_lab/custom_device_map_6GPU.json")
out_dir = "university_math_out"  # 出力ディレクトリ

import os, sys, re
# ─── 出力を行バッファリングモードに ────────────────────────────────────
if hasattr(sys.stdout, "reconfigure"):
    # Python3.7+ ならこれで OK
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)

# Pillow などが使うテンポラリ (ImportError 回避用)
os.environ["TMPDIR"] = "/dev/shm/pillow_cache"
os.makedirs(os.environ["TMPDIR"], exist_ok=True)

# 0) Triton キャッシュ先を exec 可能な場所に移す
os.environ["TRITON_CACHE_DIR"] = "/dev/shm/triton_cache"
os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)

import threading, time, subprocess, logging
from datetime import datetime
import json
import traceback
import random

import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    GenerationConfig,
    set_seed,
    logging as hf_logging,
)

from generate_prompt import generate_prompt

# ─── Python ログ設定 ─────────────────────────────────────────────────────
# 現在時刻を「YYYYMMDD_HHMM」の形式で取得
timestamp = datetime.now().strftime("%Y%m%d_%H%M")
job_id = os.getenv("SLURM_JOB_ID")                    # Slurm 内なら数値文字列

# Slurm で走っていればその JobID、そうでなければ従来の timestamp を使う
run_tag = job_id if job_id is not None else timestamp

# ── ログファイル名 ────────────────────────────────────────
LOG_FILE      = f"DeepSeek-Prover-V2-671B_4bit_{run_tag}.log"
VRAM_LOG_FILE = f"vram_usage_{run_tag}.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
# Transformers ログを INFO レベル以上で出力
hf_logging.set_verbosity_info()
logging.info("▶︎ Logging initialized; output to %s", LOG_FILE)

# ────────────────────────────────────────────────────────────────────────────
# VRAM モニタリング用ユーティリティ
# ────────────────────────────────────────────────────────────────────────────

# デバイスごとの最大使用量を保持
max_vram_usage = []
# スレッド終了フラグ
_monitor_stop = threading.Event()

def get_gpu_memory():
    """nvidia-smi で各 GPU の使用メモリ (MiB) をリストで返す"""
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,nounits,noheader'], 
        encoding='utf-8'
    )
    return [int(x) for x in out.strip().splitlines()]

def _monitor_vram(log_path: str, interval: float = 5.0):
    """5 秒ごとに VRAM 使用量を取得してログ＆最大値を更新"""
    global max_vram_usage
    # 初回にデバイス数を決定して max_vram_usage を初期化
    usage = get_gpu_memory()                            # [MiB]
    usage_gib = [u / 1024 for u in usage]               # [GiB]
    max_vram_usage = usage_gib
    with open(log_path, 'w') as f:
        f.write("timestamp," + ",".join(f"GPU({i}) [GiB]" for i in range(len(usage))) + "\n")
        while not _monitor_stop.is_set():
            usage = get_gpu_memory()                            # [MiB]
            usage_gib = [u / 1024 for u in usage]               # [GiB]
            # 最大値を更新
            for i, u in enumerate(usage_gib):
                if u > max_vram_usage[i]:
                    max_vram_usage[i] = u
            # ログ出力（GiB 表示）
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            f.write(ts + "," + ",".join(f"{u:.2f}" for u in usage_gib) + "\n")
            f.flush()
            time.sleep(interval)
# ────────────────────────────────────────────────────────────────────────────

# 出力ディレクトリを作成
os.makedirs(out_dir, exist_ok=True)

# 出力ファイル名を生成（タイムスタンプとランダム数を含める）
current_time_no_symbols = datetime.now().strftime(
    "%Y-%m-%d %H:%M:%S").replace("-", "").replace(":", "").replace(" ", "")
out_path = f"{out_dir}/university_math_{current_time_no_symbols}_{random.randint(0,10000)}.jsonl"
# ファイルがなければ新規作成しておく（空作成だけ）
if not os.path.exists(out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        pass

def main():
    logging.info("▶︎ Script start")
    logging.info("[1/6] Initializing various settings")

    # ───── VRAM モニタリングスレッド開始 ─────
    monitor_thread = threading.Thread(target=_monitor_vram, args=(VRAM_LOG_FILE, 5.0), daemon=True)
    monitor_thread.start()
    logging.info("▶︎ VRAM monitoring started; logging to %s", VRAM_LOG_FILE)

    # ─── 引数から GPU 数を取得 ──────────────────────────────────────────
    if len(sys.argv) < 2:
        logging.info(f"Usage: {sys.argv[0]} <Setting SET_NUM_GPUS (6 or 8)>")
        sys.exit(1)

    try:
        SET_NUM_GPUS = int(sys.argv[1])
        logging.info(f"Set SET_NUM_GPUS is {SET_NUM_GPUS} .")
        if SET_NUM_GPUS not in (6, 8):
            raise ValueError()
    except ValueError:
        logging.info("Error: <SET_NUM_GPUS> must be integer 6 or 8")
        sys.exit(1)

    # ───── GPU 環境チェック ─────
    NUM_GPUS = torch.cuda.device_count()
    if NUM_GPUS != SET_NUM_GPUS:
        sys.exit(f"❌ Error: SET_NUM_GPUS:{SET_NUM_GPUS} is not actual GPU num {NUM_GPUS}.")
    logging.info(f"✅ Detected {NUM_GPUS} GPU(s)")

    # ─── GPU 数に応じてマップとメモリ上限を切り替え ───────────────────────
    if SET_NUM_GPUS == 8:
        GPU_LIMIT_GIB = 65
        map_path = Path("/home/Competition2025/P05/shareP05/workspace/knishizawa/synth_lab_p2/custom_device_map_8GPU.json")
    else:  # 6 GPUs
        GPU_LIMIT_GIB = 78
        map_path = Path("/home/Competition2025/P05/shareP05/workspace/knishizawa/synth_lab_p2/custom_device_map_6GPU.json")

    # ───── パス設定 ─────
    hf_repo = "deepseek-ai/DeepSeek-Prover-V2-671B"
    if not model_dir.exists():
        sys.exit(f"❌ Quantized weights not found at: {model_dir}")

    # ───── 乱数シード ─────
    # プロセスIDとタイムスタンプでユニークなシードを生成
    pid = os.getpid()
    seed = int(pid) + int(datetime.now().timestamp())
    random.seed(seed)
    set_seed(seed)
    logging.info(f"Setiing seed : {seed}" )

    logging.info("[2/6] Loading config …" )
    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)

    # ───── 3) max_memory マップ作成 ─────
    max_mem_map = {i: f"{GPU_LIMIT_GIB}GiB" for i in range(NUM_GPUS)}
    logging.info(f"    • max_memory map: {max_mem_map}")

    # ───── カスタムマップをファイルからロード ─────
    logging.info("[3/6] Building the custom device_map")
    if not map_path.exists():
        sys.exit(f"❌ custom device map not found: {map_path}")
    with open(map_path, "r", encoding="utf-8") as mf:
        custom_map = json.load(mf)
    logging.info(f"✅ Loaded custom_map from {map_path}")
    logging.debug(f"custom_map : {custom_map}")

    # 4bit 設定（保存済み4bit重みを直接ロードするため未使用）

    # ───── 4) モデル読み込み ─────
    logging.info("[4/6] Loading 4bit-quantized model onto GPUs …")
    model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            config=config,
            torch_dtype=torch.bfloat16,      
            trust_remote_code=True,
            local_files_only=True,
            device_map=custom_map,
            max_memory=max_mem_map,
            low_cpu_mem_usage=True,
        )

    # デバイスマップ確認（"cpu" がないことをチェック）
    print(model.hf_device_map)

    # eval のみで十分
    model.eval()

    # モデルインスタンスのクラスを取得
    model_cls = model.__class__
    # 元の prepare_inputs_for_generation を保存
    _orig_prep = model_cls.prepare_inputs_for_generation

    # _orig_prep = model_cls.prepare_inputs_for_generation の直後に定義し直し
    def _patched_prepare_inputs_for_generation(self, input_ids, **model_kwargs):
        outs = _orig_prep(self, input_ids, **model_kwargs)

        attn = outs.get("attention_mask", None)
        pkvs = model_kwargs.get("past_key_values", None)
        if attn is not None and pkvs is not None:
            # past_len を取得（get_max_length 優先。無ければ seen_tokens）
            if hasattr(pkvs, "get_max_length") and callable(pkvs.get_max_length):
                past_len = pkvs.get_max_length()
            else:
                past_len = getattr(pkvs, "seen_tokens", 0)

            cur_len = outs["input_ids"].size(-1)
            expected = past_len + cur_len          # ← ここが重要
            actual   = attn.size(-1)

            if actual < expected:
                pad_len = expected - actual
                pad = torch.ones(attn.shape[:-1] + (pad_len,),
                                dtype=attn.dtype, device=attn.device)
                outs["attention_mask"] = torch.cat([attn, pad], dim=-1)
            elif actual > expected:
                # 余剰分だけ先頭を削る（末尾=直近トークンを保持）
                outs["attention_mask"] = attn[..., actual - expected:]

        return outs

    # 3) パッチを当てる
    model_cls.prepare_inputs_for_generation = _patched_prepare_inputs_for_generation

    # sys.modules にロード済みの modeling_deepseek モジュールを探す
    for name, module in sys.modules.items():
        if name.endswith("modeling_deepseek"):
            if hasattr(module, "DynamicCache"):
                cls = module.DynamicCache
                # get_max_length が無ければ get_seq_length を別名で提供
                if not hasattr(cls, "get_max_length") and hasattr(cls, "get_seq_length"):
                    cls.get_max_length = cls.get_seq_length
                # seen_tokens が無ければプロパティで提供（HF>=4.43 対応）
                if not hasattr(cls, "seen_tokens"):
                    try:
                        cls.seen_tokens = property(lambda self: self.get_seq_length())
                    except Exception:
                        cls.seen_tokens = property(lambda self: 0)
                logging.info(f"[INFO] Patched DynamicCache.get_max_length/seen_tokens in module {name}")
            break
    logging.info("✅ Model loaded")

    # ───── 6) トークナイザー読み込み ─────
    logging.info("[5/6] Loading tokenizer …")
    # tokenizer は model_dir に無ければベースへフォールバック
    tok_dir = model_dir if (model_dir/"tokenizer.json").exists() or (model_dir/"tokenizer.model").exists() else BASE_TOKENIZER_DIR
    tokenizer = AutoTokenizer.from_pretrained(
        tok_dir,
        trust_remote_code=True,
        local_files_only=True,
        use_fast=False
    )
    logging.info("✅ Tokenizer loaded")

    # ───── 7) GenerationConfig 設定 ─────
    logging.info("[6/6] Loading GenerationConfig …")
    gcfg = GenerationConfig(max_new_tokens=2048, temperature=0.7, top_p=0.9, repetition_penalty=1.1, do_sample=True)
    logging.info(f"✅ GenerationConfig set:\n{gcfg}")

    # ───── 8) 推論用プロンプト準備 ─────
    logging.info("------------------------------------------------------")
    logging.info("      Setup complete. Beginning generation.       ") 
    
    for iteration in range(500):
        logging.info(f"===== Iteration {iteration} =====")

        # ランダムにプロンプトを選択
        prompt = generate_prompt()
        logging.info(f"Prompt is:\n{prompt}")

        # embed_tokens のデバイスへ入力を配置
        embed_dev = model.hf_device_map.get("model.embed_tokens", "cuda:0")
        inputs = tokenizer(prompt, return_tensors="pt").to(embed_dev)

        # ───── 9) 推論実行 ─────
        logging.info("[5/5] Generating… (use_cache=True)")
        with torch.no_grad():
            outputs = model.generate(**inputs, generation_config=gcfg, use_cache=True)
        result = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        logging.info("✅ Generation complete")

        # ───── 10) 結果を文字列化して保存 ─────
        result_str = result if isinstance(result, str) else str(result)
        logging.info("\n[5/5] === OUTPUT ===")
        logging.info(result_str)

        # JSONL形式でファイルに保存
        record = {
            "prompt": prompt,
            "result": result_str
        }
        with open(out_path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
