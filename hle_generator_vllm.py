#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hle_generator_vllm.py
固定温度戦略による継続的バッチ生成システム（vLLM版）
"""

# === 最優先でメモリ対策 ===
import os
import sys

# Accelerateを無効化
os.environ["TRANSFORMERS_NO_ACCELERATE"] = "1"
os.environ["ACCELERATE_DISABLE_RICH"] = "1"

# メモリ制限を緩和
import resource
try:
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (hard, hard))
    
    soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
    resource.setrlimit(resource.RLIMIT_DATA, (hard, hard))
    
    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK, (min(67108864, hard), hard))  # 64MB
except:
    pass

# --- must be at the very top ---
import os, multiprocessing as mp
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
os.environ.setdefault("VLLM_USE_V1", "0")
os.environ.setdefault("VLLM_PLUGINS", "")
os.environ.pop("VLLM_MAX_CONCURRENT_WORKERS", None)

try:
    mp.set_start_method("fork", force=True)
except RuntimeError:
    pass
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "fork")

# --- OOM対策: 親・子共通で有効 ---
os.environ.setdefault("PYTORCH_DISABLE_DYNAMO", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512,garbage_collection_threshold:0.9")
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")

import json
import time
import random
import argparse
import pathlib
import gc
import signal
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from tqdm import tqdm

# カスタムモジュールをインポート
from prompt_generator import generate_batch_prompts
from hle_parser import improved_parse_response, enhance_prompt_for_retry
from hle_task import GenerationTask, TaskStateManager

def _raise_rlimits():
    """リソース制限を引き上げ"""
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

class FixedTempContinuousGenerator:
    """固定温度戦略による継続的生成"""
    
    def __init__(
        self,
        llm,
        tokenizer,
        batch_size: int = 80,
        max_tokens: int = 8192,
        temperature: float = 0.5,
        top_p: float = 0.95,
        max_retries: int = 2
    ):
        self.llm = llm
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.max_retries = max_retries
        
        # タスク管理
        self.pending_tasks: List[GenerationTask] = []
        self.completed_tasks: List[GenerationTask] = []
        self.failed_tasks: List[GenerationTask] = []
        self.abandoned_tasks: List[GenerationTask] = []
        
        # 統計
        self.stats = {
            "total_attempted": 0,
            "total_succeeded": 0,
            "total_failed": 0,
            "total_abandoned": 0,
            "total_parse_errors": 0,
            "total_slow_batches": 0,
            "total_batches": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0,
            "start_time": datetime.now().isoformat()
        }
        
        # 実行制御
        self.should_stop = False
        self.total_problems = 0
        self.timestamp = ""
        self.state_manager = TaskStateManager()
        
        # シグナルハンドラーを設定
        signal.signal(signal.SIGTERM, self.handle_shutdown)
        signal.signal(signal.SIGINT, self.handle_shutdown)
    
    def handle_shutdown(self, signum, frame):
        """グレースフルシャットダウン"""
        print(f"\n[info] Received signal {signum}, finishing current batch...")
        self.should_stop = True
    
    def add_tasks(self, prompt_data_list: List[Dict]):
        """新しいタスクを追加"""
        for prompt_data in prompt_data_list:
            task = GenerationTask(prompt_data=prompt_data)
            self.pending_tasks.append(task)
    
    def prepare_batch_prompts(self, batch: List[GenerationTask]) -> List[str]:
        """バッチ用のプロンプトを準備"""
        prompts = []
        for task in batch:
            if task.attempt_count > 0:
                enhanced_prompt = enhance_prompt_for_retry(
                    task.prompt_data["prompt"], 
                    task.attempt_count,
                    task.parse_error
                )
                prompts.append(enhanced_prompt)
            else:
                prompts.append(task.prompt_data["prompt"])
        return prompts
    
    def get_next_batch(self) -> List[GenerationTask]:
        """優先度ベースのバッチ構成"""
        batch = []
        
        # リトライタスクを優先度でソート
        retryable = [t for t in self.failed_tasks if t.attempt_count < self.max_retries]
        retryable.sort(key=lambda t: getattr(t, 'retry_priority', 0), reverse=True)
        
        # 高優先度タスク（通常速度）
        fast_tasks = [t for t in retryable if getattr(t, 'retry_priority', 0) >= 0]
        # 低優先度タスク（遅い）
        slow_tasks = [t for t in retryable if getattr(t, 'retry_priority', 0) < 0]
        
        # バッチ構成：高速タスク優先
        while len(batch) < self.batch_size and fast_tasks:
            task = fast_tasks.pop(0)
            self.failed_tasks.remove(task)
            batch.append(task)
        
        # 新規タスク
        while len(batch) < self.batch_size and self.pending_tasks:
            batch.append(self.pending_tasks.pop(0))
        
        # 遅いタスクは最大20%まで
        max_slow = max(1, self.batch_size // 5)
        slow_added = 0
        while len(batch) < self.batch_size and slow_tasks and slow_added < max_slow:
            task = slow_tasks.pop(0)
            self.failed_tasks.remove(task)
            batch.append(task)
            slow_added += 1
            
        return batch
    
    def count_tokens(self, text: str) -> int:
        """テキストのトークン数をカウント"""
        try:
            tokens = self.tokenizer.encode(text)
            return len(tokens)
        except:
            return len(text) // 4
    
    def process_batch(self, batch: List[GenerationTask]) -> Dict[str, int]:
        """最適化されたバッチ処理（タイムアウト検出付き）"""
        from vllm import SamplingParams
        import time
        
        if not batch:
            return {"success": 0, "failed": 0, "abandoned": 0}
        
        prompts = self.prepare_batch_prompts(batch)
        
        # より厳格な制限で無限生成を防ぐ
        sp = SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=min(self.max_tokens, 6000),  # 上限を設定
            stop=["```\n\n", "</json>", "[END]", "\n\n\n\n"],
            # 繰り返しを防ぐ
            repetition_penalty=1.1,
            frequency_penalty=0.1,
        )
        
        print(f"  Processing {len(batch)} tasks (temp={self.temperature})")
        batch_start = time.time()
        
        # タスクの開始時間記録
        for task in batch:
            task.start_time = datetime.fromtimestamp(batch_start)
        
        try:
            # 生成実行（ブロッキング）
            print(f"  Starting generation at {time.strftime('%H:%M:%S')}")
            results = self.llm.generate(prompts, sp)
            batch_duration = time.time() - batch_start
            
        except Exception as e:
            print(f"  [ERROR] Generation failed: {e}")
            # エラー処理
            return self._handle_batch_error(batch)
        
        # 処理時間の評価
        print(f"  Batch completed in {batch_duration:.1f}s")
        avg_time = batch_duration / len(batch)
        
        # 異常に遅いバッチの検出
        SLOW_THRESHOLD = 900  # 15分
        VERY_SLOW_THRESHOLD = 1200  # 20分
        
        if batch_duration > VERY_SLOW_THRESHOLD:
            print(f"  ⚠⚠ VERY SLOW batch: {avg_time:.1f}s/sample")
            self.stats["total_slow_batches"] += 1
            # 全タスクを低優先度でリトライ
            for task in batch:
                task.slow_generation = True
                task.retry_priority = -2
        elif batch_duration > SLOW_THRESHOLD:
            print(f"  ⚠ Slow batch: {avg_time:.1f}s/sample")
            self.stats["total_slow_batches"] += 1
            # タスクにマーク
            for task in batch:
                task.slow_generation = True
                task.retry_priority = -1
        
        # 通常の結果処理
        counts = {"success": 0, "failed": 0, "abandoned": 0}
        
        for i, (task, result) in enumerate(zip(batch, results)):
            task.attempt_count += 1
            self.stats["total_attempted"] += 1
            
            # 完了時間を記録
            task.end_time = datetime.fromtimestamp(batch_start + batch_duration)
            task.generation_time = batch_duration
            
            # 結果処理
            response_text = result.outputs[0].text
            task.response_text = response_text
            
            # トークン数計算と統計更新
            self._update_token_stats(task, result, prompts[i])
            
            # 個別の処理速度を評価
            if task.completion_tokens > 0:
                tokens_per_second = task.completion_tokens / max(1, avg_time)
                if tokens_per_second < 5:
                    print(f"    Task {i+1}: Very slow ({tokens_per_second:.1f} tok/s)")
                    task.slow_generation = True
            
            print(f"    Task {i+1}/{len(batch)}: {task.completion_tokens} tokens")
            
            # パース処理（フォールバックなし）
            parsed, parse_error = improved_parse_response(response_text)
            
            if parsed:
                # 成功
                task.last_status = "success" if task.attempt_count == 1 else "retry_success"
                task.parsed_problems = parsed
                self.completed_tasks.append(task)
                self.stats["total_succeeded"] += 1
                counts["success"] += 1
                print(f"      ✓ Success (attempt {task.attempt_count})")
            else:
                # 失敗
                task.last_status = "parse_failed"
                task.parse_error = parse_error
                self.stats["total_parse_errors"] += 1
                print(f"      ✗ Parse failed: {parse_error}")
                
                if task.attempt_count >= self.max_retries:
                    # 放棄
                    self.abandoned_tasks.append(task)
                    self.stats["total_abandoned"] += 1
                    counts["abandoned"] += 1
                    print(f"        → Abandoned")
                else:
                    # リトライ（優先度設定）
                    if getattr(task, 'slow_generation', False):
                        task.retry_priority = getattr(task, 'retry_priority', -1)
                    else:
                        task.retry_priority = 0
                    self.failed_tasks.append(task)
                    counts["failed"] += 1
                    print(f"        → Will retry (priority: {task.retry_priority})")
        
        return counts
    
    def _handle_batch_error(self, batch: List[GenerationTask]) -> Dict[str, int]:
        """エラー処理の共通化"""
        counts = {"success": 0, "failed": 0, "abandoned": 0}
        for task in batch:
            task.attempt_count += 1
            task.last_status = "generation_error"
            if task.attempt_count >= self.max_retries:
                self.abandoned_tasks.append(task)
                self.stats["total_abandoned"] += 1
                counts["abandoned"] += 1
            else:
                self.failed_tasks.append(task)
                counts["failed"] += 1
        return counts
    
    def _update_token_stats(self, task, result, prompt):
        """トークン統計の更新"""
        if hasattr(result.outputs[0], 'token_ids'):
            task.completion_tokens = len(result.outputs[0].token_ids)
        else:
            task.completion_tokens = self.count_tokens(result.outputs[0].text)
        
        task.prompt_tokens = self.count_tokens(prompt)
        task.total_tokens = task.prompt_tokens + task.completion_tokens
        
        self.stats["total_prompt_tokens"] += task.prompt_tokens
        self.stats["total_completion_tokens"] += task.completion_tokens
        self.stats["total_tokens"] += task.total_tokens

    def run(self, total_problems: int, output_dir: pathlib.Path):
        """継続的生成を実行"""
        self.total_problems = total_problems
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print("="*60)
        print("[FIXED TEMPERATURE CONTINUOUS GENERATION]")
        print("="*60)
        print(f"Target: {total_problems} problems")
        print(f"Batch size: {self.batch_size}")
        print(f"Temperature: {self.temperature}")
        print(f"Max retries: {self.max_retries}")
        print("="*60 + "\n")
        
        # 出力ファイル
        output_path = output_dir / f"hle_fixed_temp_{self.timestamp}.jsonl"
        print(f"[info] Output: {output_path}")
        
        # 初期プロンプトを生成
        print(f"[info] Generating {total_problems} initial prompts...")
        initial_prompts = generate_batch_prompts(n=total_problems)
        self.add_tasks(initial_prompts)
        
        batch_count = 0
        last_sync_count = 0
        
        with tqdm(total=total_problems, desc="Generating problems") as pbar:
            while (not self.should_stop and 
                   (self.pending_tasks or 
                    any(t.attempt_count < self.max_retries for t in self.failed_tasks))):
                
                batch = self.get_next_batch()
                if not batch:
                    break
                
                batch_count += 1
                self.stats["total_batches"] = batch_count
                print(f"\n[Batch {batch_count}]")
                
                # バッチ構成を表示
                new_count = sum(1 for t in batch if t.attempt_count == 0)
                retry_count = len(batch) - new_count
                slow_count = sum(1 for t in batch if getattr(t, 'slow_generation', False))
                print(f"  Composition: {new_count} new, {retry_count} retry ({slow_count} slow)")
                
                # バッチを処理
                counts = self.process_batch(batch)
                
                # 成功したタスクを保存
                for task in self.completed_tasks[-counts["success"]:]:
                    self.state_manager.save_successful_task(task, output_path)
                    pbar.update(1)
                    
                    # 定期的に同期
                    if self.stats["total_succeeded"] - last_sync_count >= 5:
                        self.state_manager.force_sync(output_path)
                        last_sync_count = self.stats["total_succeeded"]
                
                # 統計表示
                print(f"  Results: {counts['success']} success, "
                      f"{counts['failed']} retry, {counts['abandoned']} abandoned")
                print(f"  Overall: {self.stats['total_succeeded']}/{total_problems} "
                      f"({self.stats['total_succeeded']/max(1, self.stats['total_attempted'])*100:.1f}%)")
                
                # チェックポイント保存
                self.state_manager.save_checkpoint(
                    output_dir, batch_count, self.stats,
                    len(self.pending_tasks), len(self.failed_tasks),
                    len(self.completed_tasks), len(self.abandoned_tasks)
                )
                
                # 目標達成チェック
                if self.stats["total_succeeded"] >= total_problems:
                    print(f"\n[info] Target reached!")
                    break
        
        # 最終同期
        self.state_manager.force_sync(output_path)
        
        # 最終統計
        print("\n" + "="*60)
        print("[FINAL STATISTICS]")
        print("="*60)
        print(f"Total succeeded: {self.stats['total_succeeded']}/{total_problems}")
        print(f"Total abandoned: {self.stats['total_abandoned']}")
        print(f"Total slow batches: {self.stats['total_slow_batches']}")
        print(f"Success rate: {self.stats['total_succeeded']/max(1, self.stats['total_attempted'])*100:.1f}%")
        print(f"Total tokens: {self.stats['total_tokens']:,}")
        print(f"Output file: {output_path}")
        
        # サマリー保存
        self.state_manager.save_summary(
            output_dir, self.timestamp, self.stats,
            self.total_problems, self.batch_size, self.temperature,
            len(self.pending_tasks), len(self.failed_tasks),
            len(self.completed_tasks), len(self.abandoned_tasks)
        )
        
def cleanup_stale_cache():
    """古いキャッシュをクリーンアップ"""
    from pathlib import Path
    
    cache_dir = Path.home() / ".cache" / "vllm"
    if not cache_dir.exists():
        return
    
    # GPU P2Pキャッシュのみクリア（モデルキャッシュは残す）
    for p2p_file in cache_dir.glob("gpu_p2p_access_cache*.json"):
        try:
            # 24時間以上古いファイルのみ削除
            if (time.time() - p2p_file.stat().st_mtime) > 86400:
                p2p_file.unlink()
                print(f"[info] Cleaned old cache: {p2p_file.name}")
        except:
            pass

def main():
    _raise_rlimits()
    
    ap = argparse.ArgumentParser(description="Fixed Temperature HLE Generator")
    
    # Model configuration
    ap.add_argument("--model", default="Qwen/Qwen3-235B-A22B-Thinking-2507")
    ap.add_argument("--tp", type=int, default=8, help="Tensor parallelism degree")
    ap.add_argument("--max-model-len", type=int, default=262144)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    ap.add_argument("--quantization", type=str, default="fp8", choices=["none", "fp8"])
    ap.add_argument("--kv-cache-dtype", type=str, default="auto")
    
    # Generation configuration
    ap.add_argument("--num-problems", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=64, help="Batch size")
    # ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-retries", type=int, default=2)
    
    # Output configuration
    ap.add_argument("--output-dir", type=str, default="outputs")
    
    args = ap.parse_args()

    # 出力ディレクトリ作成
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # vLLM初期化
    if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork") == "fork":
        import importlib
        import sympy
        from torch.utils import checkpoint
        from torch.fx.experimental import symbolic_shapes
        import transformers
    
    from vllm import LLM
    
    gc.collect()
    
    print("[info] Initializing vLLM...")
    print(f"[info] Model: {args.model}")
    print(f"[info] TP: {args.tp}, GPU Memory: {args.gpu_memory_utilization}")
    print(f"[info] Batch size: {args.batch_size}")
    print(f"[info] Max model len: {args.max_model_len}")

    
    llm_config = {
        "model": args.model,
        "tensor_parallel_size": args.tp,
        "max_model_len": args.max_model_len,
        "enforce_eager": True,
        "trust_remote_code": True,
        "gpu_memory_utilization": args.gpu_memory_utilization,
    }
    
    if args.quantization == "fp8":
        llm_config["quantization"] = "fp8"
        print("[info] Using FP8 quantization")
    
    if args.kv_cache_dtype != "auto":
        llm_config["kv_cache_dtype"] = args.kv_cache_dtype
    
    llm = LLM(**llm_config)
    print("[info] vLLM initialized successfully\n")
    
    # トークナイザーを取得
    tokenizer = llm.get_tokenizer()
    
    # 生成器を作成
    generator = FixedTempContinuousGenerator(
        llm=llm,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        max_retries=args.max_retries
    )
    
    try:
        generator.run(
            total_problems=args.num_problems,
            output_dir=output_dir
        )
    except KeyboardInterrupt:
        print("\n[info] Interrupted by user")
    except Exception as e:
        print(f"\n[error] Unexpected error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if generator.timestamp:
            generator.state_manager.save_summary(
                output_dir, generator.timestamp, generator.stats,
                generator.total_problems, generator.batch_size, generator.temperature,
                len(generator.pending_tasks), len(generator.failed_tasks),
                len(generator.completed_tasks), len(generator.abandoned_tasks)
            )
            print("[info] Final state saved")

if __name__ == "__main__":
    cleanup_stale_cache()
    main()