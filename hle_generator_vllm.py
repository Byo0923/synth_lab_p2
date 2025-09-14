#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hle_generator_fixed_temp.py
固定温度戦略による継続的バッチ生成システム（デバッグ強化版）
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
os.environ.setdefault("VLLM_CPU_OFFLOAD_GB", "0")  # CPUオフロードを無効化
os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "0")  # CPU KVキャッシュを無効化

import json
import time
import random
import argparse
import pathlib
import gc
import re
import threading
import signal
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from tqdm import tqdm

# HLEプロンプト生成システムをインポート
from prompt_generator import (
    generate_hle_prompt, 
    generate_batch_prompts,
    FIELD_WEIGHTS
)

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

@dataclass
class GenerationTask:
    """生成タスクを管理"""
    prompt_data: Dict
    attempt_count: int = 0
    last_status: str = "pending"
    task_id: str = field(default_factory=lambda: f"{datetime.now().timestamp()}_{random.randint(1000, 9999)}")
    response_text: str = ""
    parsed_problems: List[Dict] = field(default_factory=list)
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    parse_error: str = ""  # パースエラーの詳細
    prompt_tokens: int = 0  # 入力トークン数
    completion_tokens: int = 0  # 出力トークン数
    total_tokens: int = 0  # 合計トークン数
    generation_time: float = 0.0  # 生成時間（秒）
    timing_source: str = ""  # タイミング情報のソース

def improved_parse_response(response_text: str) -> Tuple[Optional[List[Dict]], str]:
    """
    改善されたレスポンスパーサー
    戻り値: (パース結果, エラーメッセージ)
    """
    if not response_text:
        return None, "Empty response"
    
    if len(response_text.strip()) < 10:
        return None, f"Response too short: {len(response_text.strip())} chars"
    
    text = response_text.strip()
    
    # 1. 標準的なJSON配列
    try:
        if text.startswith('['):
            if not text.endswith(']'):
                last_brace = text.rfind('}')
                if last_brace > 0:
                    text = text[:last_brace+1] + ']'
            
            parsed = json.loads(text)
            if isinstance(parsed, list) and len(parsed) > 0:
                valid_problems = []
                invalid_count = 0
                for i, item in enumerate(parsed):
                    if isinstance(item, dict):
                        missing_keys = []
                        for k in ["Problem", "Chain of Thought (CoT)", "Answer"]:
                            if k not in item:
                                missing_keys.append(k)
                        
                        if not missing_keys:
                            valid_problems.append(item)
                        else:
                            invalid_count += 1
                            if invalid_count == 1:  # 最初のエラーだけ記録
                                error_msg = f"Item {i} missing keys: {missing_keys}"
                
                if valid_problems:
                    return valid_problems, ""
                else:
                    return None, f"No valid problems found in {len(parsed)} items"
            else:
                return None, f"Not a valid list or empty list"
    except json.JSONDecodeError as e:
        error_msg = f"JSON decode error at position {e.pos}: {e.msg}"
    except Exception as e:
        error_msg = f"Parse error: {str(e)}"
    
    # 2. 単一のJSONオブジェクト
    try:
        brace_count = 0
        start_idx = -1
        end_idx = -1
        
        for i, char in enumerate(text):
            if char == '{':
                if start_idx == -1:
                    start_idx = i
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0 and start_idx != -1:
                    end_idx = i
                    break
        
        if start_idx >= 0 and end_idx > start_idx:
            json_text = text[start_idx:end_idx+1]
            parsed = json.loads(json_text)
            
            missing_keys = []
            for k in ["Problem", "Chain of Thought (CoT)", "Answer"]:
                if k not in parsed:
                    missing_keys.append(k)
            
            if not missing_keys:
                return [parsed], ""
            else:
                return None, f"Single object missing keys: {missing_keys}"
    except (json.JSONDecodeError, ValueError) as e:
        pass
    
    # 両方失敗
    return None, error_msg if 'error_msg' in locals() else "Could not parse as JSON array or object"

def enhance_prompt_for_retry(original_prompt: str, attempt_number: int, parse_error: str = "") -> str:
    """
    リトライ時にプロンプトを強化
    parse_error: 前回のパースエラーメッセージ
    """
    if attempt_number == 1:
        # 1回目のリトライ：形式を強調 + エラー情報を含める
        enhancement = f"""
CRITICAL: Your previous response could not be parsed correctly.
Error: {parse_error}

You MUST return ONLY a valid JSON array, starting with [ and ending with ].
DO NOT include any explanatory text, markdown formatting, or code blocks.

Required structure for EACH problem:
{{
  "Problem": "clear problem statement",
  "Chain of Thought (CoT)": "detailed step-by-step reasoning (500+ words)",
  "Answer": "final answer"
}}

Example of CORRECT format:
[{{"Problem": "problem text", "Chain of Thought (CoT)": "detailed reasoning", "Answer": "solution"}}]

Now, generate the problem again following this EXACT format:
"""
    else:
        # 2回目のリトライ：最も厳密な指示
        enhancement = f"""
FINAL ATTEMPT - STRICT JSON REQUIRED:
Previous error: {parse_error}

Return ONLY this structure with NO other text:
[
  {{
    "Problem": "Your problem statement here",
    "Chain of Thought (CoT)": "Your detailed reasoning here (500+ words)",
    "Answer": "Your answer here"
  }}
]
START YOUR RESPONSE WITH [ AND END WITH ]
"""
    
    # 元のプロンプトの最後の指示部分を強化版に置き換え
    if "Format your response" in original_prompt:
        parts = original_prompt.split("Format your response")
        return parts[0] + enhancement
    else:
        return original_prompt + "\n\n" + enhancement

class FixedTempContinuousGenerator:
    """固定温度戦略による継続的生成（デバッグ強化版）"""
    
    def __init__(
        self,
        llm,
        tokenizer,  # トークナイザーを追加
        batch_size: int = 16,  # デフォルトを16に変更
        max_tokens: int = 8192,
        temperature: float = 0.5,
        top_p: float = 0.95,
        timeout_seconds: int = 900,
        max_retries: int = 2
    ):
        self.llm = llm
        self.tokenizer = tokenizer  # トークナイザーを保存
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.timeout_seconds = timeout_seconds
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
            "total_timeouts": 0,
            "total_parse_errors": 0,
            "total_batches": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0,
            "start_time": datetime.now().isoformat(),
            "metrics_available": False,  # メトリクスの利用可否を記録
            "timing_sources": {}  # タイミングソースの統計
        }
        
        # 実行制御
        self.should_stop = False
        self.total_problems = 0
        self.timestamp = ""
        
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
        """
        バッチ用のプロンプトを準備
        リトライタスクはプロンプトを強化
        """
        prompts = []
        for task in batch:
            if task.attempt_count > 0:
                # リトライ：プロンプトを強化（エラー情報を含める）
                enhanced_prompt = enhance_prompt_for_retry(
                    task.prompt_data["prompt"], 
                    task.attempt_count,
                    task.parse_error
                )
                prompts.append(enhanced_prompt)
            else:
                # 新規：通常のプロンプト
                prompts.append(task.prompt_data["prompt"])
        return prompts
    
    def get_next_batch(self) -> List[GenerationTask]:
        """
        次のバッチを構成
        失敗タスク（1回失敗のみ）を優先、残りを新規で埋める
        """
        batch = []
        
        # 1回失敗のタスクを優先（2回失敗は諦める）
        retryable = [
            t for t in self.failed_tasks 
            if t.attempt_count < self.max_retries
        ]
        
        while len(batch) < self.batch_size and retryable:
            task = retryable.pop(0)
            self.failed_tasks.remove(task)
            batch.append(task)
        
        # 新規タスクで埋める
        while len(batch) < self.batch_size and self.pending_tasks:
            task = self.pending_tasks.pop(0)
            batch.append(task)
        
        return batch
    
    def count_tokens(self, text: str) -> int:
        """テキストのトークン数をカウント"""
        try:
            tokens = self.tokenizer.encode(text)
            return len(tokens)
        except:
            # エラー時は概算値を返す（文字数 / 4）
            return len(text) // 4
    
    def process_batch(self, batch: List[GenerationTask]) -> Dict[str, int]:
        """
        バッチを処理（個別タスクの完了時間を追跡）
        """
        from vllm import SamplingParams
        from datetime import datetime, timedelta
        
        if not batch:
            return {"success": 0, "failed": 0, "abandoned": 0}
        
        # プロンプトを準備（リトライは強化）
        prompts = self.prepare_batch_prompts(batch)
        
        # 固定温度でサンプリング
        sp = SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stop=["```\n\n", "</json>", "[END]", "\n\n\n\n"]
        )
        
        print(f"  Processing {len(batch)} tasks (temp={self.temperature})")
        
        # 各タスクの開始時間を記録
        batch_start_time = datetime.now()
        for task in batch:
            task.start_time = batch_start_time
        
        # vLLMでの生成（タイムアウトなし、個別に処理）
        try:
            print(f"  Starting generation at {batch_start_time.strftime('%H:%M:%S')}")
            gen_results = self.llm.generate(prompts, sp)
            batch_end_time = datetime.now()
            batch_duration = (batch_end_time - batch_start_time).total_seconds()
            print(f"  Batch completed in {batch_duration:.1f} seconds")
        except Exception as e:
            print(f"[error] Generation failed: {e}")
            # 全タスクを失敗として処理
            for task in batch:
                task.attempt_count += 1
                task.last_status = "generation_error"
                task.parse_error = str(e)
                if task.attempt_count >= self.max_retries:
                    self.abandoned_tasks.append(task)
                    self.stats["total_abandoned"] += 1
                else:
                    self.failed_tasks.append(task)
            return {"success": 0, "failed": len(batch), "abandoned": 0}
        
        counts = {"success": 0, "failed": 0, "abandoned": 0}
        
        # 各結果を個別に処理
        for i, (task, result, prompt) in enumerate(zip(batch, gen_results, prompts)):
            task.attempt_count += 1
            self.stats["total_attempted"] += 1
            
            # タイミング情報の取得を試みる
            timing_source = "fallback"
            
            # 1. RequestOutputからメトリクスを取得（利用可能な場合）
            if hasattr(result, 'metrics'):
                self.stats["metrics_available"] = True
                print(f"    [DEBUG] Task {i+1}: RequestOutput.metrics available")
                
                # finished_timeを確認（floatの場合はdatetimeに変換）
                if hasattr(result.metrics, 'finished_time'):
                    finished_time = result.metrics.finished_time
                    # floatの場合はUNIXタイムスタンプとして扱う
                    if isinstance(finished_time, (int, float)):
                        task.end_time = datetime.fromtimestamp(finished_time)
                    else:
                        task.end_time = finished_time
                    timing_source = "metrics.finished_time"
                    print(f"      -> Using metrics.finished_time (type: {type(finished_time)})")
                    
                # time_to_first_tokenとtime_per_output_tokenを確認
                elif hasattr(result.metrics, 'time_to_first_token'):
                    ttft = result.metrics.time_to_first_token
                    if hasattr(result.metrics, 'time_per_output_token'):
                        tpot = result.metrics.time_per_output_token
                        output_tokens = len(result.outputs[0].token_ids) if hasattr(result.outputs[0], 'token_ids') else 0
                        estimated_duration = ttft + (tpot * output_tokens)
                        task.end_time = task.start_time + timedelta(seconds=estimated_duration)
                        timing_source = "metrics.ttft+tpot"
                        print(f"      -> Using time_to_first_token + time_per_output_token")
                    else:
                        task.end_time = task.start_time + timedelta(seconds=ttft)
                        timing_source = "metrics.ttft_only"
                        print(f"      -> Using time_to_first_token only")
                        
                # completion_timeやその他のフィールドを確認
                elif hasattr(result.metrics, 'completion_time'):
                    completion_time = result.metrics.completion_time
                    # floatの場合はUNIXタイムスタンプとして扱う
                    if isinstance(completion_time, (int, float)):
                        task.end_time = datetime.fromtimestamp(completion_time)
                    else:
                        task.end_time = completion_time
                    timing_source = "metrics.completion_time"
                    print(f"      -> Using metrics.completion_time (type: {type(completion_time)})")
                else:
                    print(f"      -> metrics exists but no timing fields found")
                    # メトリクスの内容をデバッグ出力
                    print(f"      -> Available metric fields: {dir(result.metrics)}")
            else:
                print(f"    [DEBUG] Task {i+1}: No RequestOutput.metrics available")
            
            # 2. RequestOutput自体のフィールドを確認
            if timing_source == "fallback" and hasattr(result, 'finished_time'):
                finished_time = result.finished_time
                # floatの場合はUNIXタイムスタンプとして扱う
                if isinstance(finished_time, (int, float)):
                    task.end_time = datetime.fromtimestamp(finished_time)
                else:
                    task.end_time = finished_time
                timing_source = "request_output.finished_time"
                print(f"      -> Using RequestOutput.finished_time (type: {type(finished_time)})")
            
            # 3. フォールバック：現在時刻を使用
            if timing_source == "fallback":
                task.end_time = datetime.now()
                print(f"      -> Using fallback (current time)")
            
            # タイミングソースを記録
            task.timing_source = timing_source
            if timing_source not in self.stats["timing_sources"]:
                self.stats["timing_sources"][timing_source] = 0
            self.stats["timing_sources"][timing_source] += 1
            
            # 生成時間を計算
            task.generation_time = (task.end_time - task.start_time).total_seconds()
            
            print(f"    Task {i+1}/{len(batch)} (ID: {task.task_id[:10]}...) completed in {task.generation_time:.1f}s [source: {timing_source}]")
            
            # 生成結果の処理
            response_text = result.outputs[0].text
            task.response_text = response_text
            
            # トークン数のカウント（token_idsが利用可能な場合はそれを使用）
            if hasattr(result.outputs[0], 'token_ids'):
                task.completion_tokens = len(result.outputs[0].token_ids)
                print(f"      Token count from token_ids: {task.completion_tokens}")
            else:
                task.completion_tokens = self.count_tokens(response_text)
                print(f"      Token count from tokenizer: {task.completion_tokens}")
            
            task.prompt_tokens = self.count_tokens(prompt)
            task.total_tokens = task.prompt_tokens + task.completion_tokens
            
            # 統計に追加
            self.stats["total_prompt_tokens"] += task.prompt_tokens
            self.stats["total_completion_tokens"] += task.completion_tokens
            self.stats["total_tokens"] += task.total_tokens
            
            # レスポンス長とトークン数の表示
            print(f"      Response length: {len(response_text)} chars")
            print(f"      Token count: {task.prompt_tokens} prompt + {task.completion_tokens} completion = {task.total_tokens} total")
            
            # スループットの計算と表示
            if task.generation_time > 0:
                tokens_per_sec = task.completion_tokens / task.generation_time
                print(f"      Generation speed: {tokens_per_sec:.1f} tokens/sec")
            
            # パース試行
            parsed, parse_error = improved_parse_response(response_text)
            
            if parsed:
                # パース成功
                task.last_status = "success" if task.attempt_count == 1 else "retry_success"
                task.parsed_problems = parsed
                self.completed_tasks.append(task)
                self.stats["total_succeeded"] += 1
                counts["success"] += 1
                print(f"      ✓ Success (attempt {task.attempt_count})")
            else:
                # パース失敗
                task.last_status = "parse_failed"
                task.parse_error = parse_error
                self.stats["total_parse_errors"] += 1
                print(f"      ✗ Parse failed (attempt {task.attempt_count})")
                print(f"        Error: {parse_error}")
                
                if task.attempt_count >= self.max_retries:
                    # 最大試行回数に達した
                    self.abandoned_tasks.append(task)
                    self.stats["total_abandoned"] += 1
                    counts["abandoned"] += 1
                    print(f"        → Abandoned after {task.attempt_count} attempts")
                else:
                    # 再試行対象
                    self.failed_tasks.append(task)
                    counts["failed"] += 1
                    print(f"        → Will retry (attempt {task.attempt_count}/{self.max_retries})")
        
        return counts
      
    def save_successful_task(self, task: GenerationTask, output_path: pathlib.Path):
        """成功したタスクを即座に保存（アトミック書き込み）"""
        print(f"      [Save] Saving task to: {output_path}")
        record = {
            "task_id": task.task_id,
            "input_prompt": task.prompt_data["prompt"],
            "prompt_metadata": task.prompt_data["metadata"],
            "raw_response": task.response_text,
            "parsed_problems": task.parsed_problems,
            "attempt_count": task.attempt_count,
            "status": task.last_status,
            "generation_time": task.generation_time,  # 正確な生成時間
            "timing_source": task.timing_source,  # タイミング情報のソース
            "prompt_tokens": task.prompt_tokens,
            "completion_tokens": task.completion_tokens,
            "total_tokens": task.total_tokens,
            "timestamp": datetime.now().isoformat()
        }
        
        # アトミックな追記
        with output_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()  # バッファを即座にフラッシュ
    
    def save_checkpoint(self, output_dir: pathlib.Path, batch_num: int):
        """チェックポイントを保存（アトミック）"""
        checkpoint_path = output_dir / f"checkpoint_batch_{batch_num:04d}.json"
        checkpoint = {
            "batch_number": batch_num,
            "timestamp": datetime.now().isoformat(),
            "stats": self.stats,
            "queue_status": {
                "pending": len(self.pending_tasks),
                "retry_queue": len(self.failed_tasks),
                "completed": len(self.completed_tasks),
                "abandoned": len(self.abandoned_tasks)
            },
            "success_rate": self.stats["total_succeeded"] / max(1, self.stats["total_attempted"]) * 100,
            "parse_error_rate": self.stats["total_parse_errors"] / max(1, self.stats["total_attempted"]) * 100,
            "avg_prompt_tokens": self.stats["total_prompt_tokens"] / max(1, self.stats["total_succeeded"]),
            "avg_completion_tokens": self.stats["total_completion_tokens"] / max(1, self.stats["total_succeeded"])
        }
        
        # アトミックな書き込み
        temp_path = checkpoint_path.with_suffix('.tmp')
        with temp_path.open("w", encoding="utf-8") as f:
            json.dump(checkpoint, f, ensure_ascii=False, indent=2)
        temp_path.replace(checkpoint_path)
        
        print(f"  [Checkpoint] Saved to {checkpoint_path.name}")
    
    def save_summary(self, output_dir: pathlib.Path):
        """サマリーを保存（上書き更新、アトミック）"""
        summary_path = output_dir / f"summary_{self.timestamp}.json"
        summary = {
            "last_updated": datetime.now().isoformat(),
            "start_time": self.stats["start_time"],
            "elapsed_time": str(datetime.now() - datetime.fromisoformat(self.stats["start_time"])),
            "configuration": {
                "total_problems": self.total_problems,
                "batch_size": self.batch_size,
                "temperature": self.temperature,
                "timeout_seconds": self.timeout_seconds,
                "max_retries": self.max_retries
            },
            "results": self.stats,
            "queue_status": {
                "pending": len(self.pending_tasks),
                "retry_queue": len(self.failed_tasks),
                "completed": len(self.completed_tasks),
                "abandoned": len(self.abandoned_tasks)
            },
            "success_rate": self.stats["total_succeeded"] / max(1, self.stats["total_attempted"]) * 100,
            "parse_error_rate": self.stats["total_parse_errors"] / max(1, self.stats["total_attempted"]) * 100,
            "problems_per_minute": self.stats["total_succeeded"] / max(1, (datetime.now() - datetime.fromisoformat(self.stats["start_time"])).total_seconds() / 60),
            "token_statistics": {
                "total_prompt_tokens": self.stats["total_prompt_tokens"],
                "total_completion_tokens": self.stats["total_completion_tokens"],
                "total_tokens": self.stats["total_tokens"],
                "avg_prompt_tokens": self.stats["total_prompt_tokens"] / max(1, self.stats["total_succeeded"]),
                "avg_completion_tokens": self.stats["total_completion_tokens"] / max(1, self.stats["total_succeeded"]),
                "avg_total_tokens": self.stats["total_tokens"] / max(1, self.stats["total_succeeded"])
            },
            "timing_statistics": {
                "metrics_available": self.stats["metrics_available"],
                "timing_sources": self.stats["timing_sources"]
            }
        }
        
        # アトミックな書き込み
        temp_path = summary_path.with_suffix('.tmp')
        with temp_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        temp_path.replace(summary_path)
    
    def save_detailed_state(self, state_path: pathlib.Path):
        """中断からの再開用に詳細な状態を保存（アトミック）"""
        state = {
            "timestamp": datetime.now().isoformat(),
            "stats": self.stats,
            "configuration": {
                "batch_size": self.batch_size,
                "temperature": self.temperature,
                "timeout_seconds": self.timeout_seconds,
                "max_retries": self.max_retries
            },
            "queue_details": {
                "pending_count": len(self.pending_tasks),
                "failed_count": len(self.failed_tasks),
                "completed_count": len(self.completed_tasks),
                "abandoned_count": len(self.abandoned_tasks),
                "failed_task_ids": [t.task_id for t in self.failed_tasks],
                "failed_attempts": [t.attempt_count for t in self.failed_tasks],
                "parse_errors": [t.parse_error for t in self.failed_tasks]
            }
        }
        
        # アトミックな書き込み
        temp_path = state_path.with_suffix('.tmp')
        with temp_path.open("w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        temp_path.replace(state_path)
    
    def force_sync(self, output_path: pathlib.Path):
        """ファイルシステムに強制同期"""
        try:
            with output_path.open("a") as f:
                os.fsync(f.fileno())
        except:
            pass
    
    def run(self, total_problems: int, output_dir: pathlib.Path):
        """継続的生成を実行（デバッグ強化版）"""
        self.total_problems = total_problems
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print("="*60)
        print("[FIXED TEMPERATURE CONTINUOUS GENERATION - DEBUG VERSION]")
        print("="*60)
        print(f"Target: {total_problems} problems")
        print(f"Batch size: {self.batch_size}")
        print(f"Temperature: {self.temperature} (fixed)")
        print(f"Timeout: {self.timeout_seconds/60:.1f} minutes")
        print(f"Max retries: {self.max_retries}")
        print(f"High-frequency saving: ENABLED")
        print(f"Debug output: ENABLED")
        print(f"Token counting: ENABLED")
        print(f"Timing tracking: ENABLED (with source detection)")
        print("="*60 + "\n")
        
        # 出力ファイル
        output_path = output_dir / f"hle_fixed_temp_{self.timestamp}.jsonl"
        state_file = output_dir / f"state_{self.timestamp}.json"
       
        print(f"[info] output_path : {output_path}")
        print(f"[info] state_file : {state_file}")
        
        # 初期プロンプトを生成
        print(f"[info] Generating {total_problems} initial prompts...")
        initial_prompts = generate_batch_prompts(n=total_problems)
        self.add_tasks(initial_prompts)
        
        # 初期状態を保存
        self.save_detailed_state(state_file)
        self.save_summary(output_dir)
        
        batch_count = 0
        last_sync_count = 0
        
        with tqdm(total=total_problems, desc="Generating problems") as pbar:
            while (not self.should_stop and 
                   (self.pending_tasks or 
                    any(t.attempt_count < self.max_retries for t in self.failed_tasks))):
                
                # 次のバッチを構成
                batch = self.get_next_batch()
                
                if not batch:
                    print("[info] No more tasks to process")
                    break
                
                batch_count += 1
                self.stats["total_batches"] = batch_count
                print(f"\n[Batch {batch_count}]")
                
                # バッチ内訳を表示
                new_count = sum(1 for t in batch if t.attempt_count == 0)
                retry_count = len(batch) - new_count
                print(f"  Composition: {new_count} new, {retry_count} retry")
                
                # バッチを処理
                counts = self.process_batch(batch)
                
                # 成功したタスクを即座に保存
                success_in_batch = 0
                for task in self.completed_tasks[-counts["success"]:]:
                    self.save_successful_task(task, output_path)
                    pbar.update(1)
                    success_in_batch += 1
                    
                    # 5サンプルごとにfsyncを強制（データの永続化を保証）
                    if self.stats["total_succeeded"] - last_sync_count >= 5:
                        self.force_sync(output_path)
                        last_sync_count = self.stats["total_succeeded"]
                        print(f"    [Sync] Data persisted to disk (total: {self.stats['total_succeeded']})")
                
                # 統計表示
                print(f"  Results: {counts['success']} success, "
                      f"{counts['failed']} retry queued, "
                      f"{counts['abandoned']} abandoned")
                print(f"  Overall: {self.stats['total_succeeded']}/{total_problems} completed "
                      f"(success rate: {self.stats['total_succeeded']/max(1, self.stats['total_attempted'])*100:.1f}%, "
                      f"parse error rate: {self.stats['total_parse_errors']/max(1, self.stats['total_attempted'])*100:.1f}%)")
                print(f"  Token usage: {self.stats['total_tokens']:,} total "
                      f"({self.stats['total_prompt_tokens']:,} prompt + {self.stats['total_completion_tokens']:,} completion)")
                print(f"  Timing sources used: {self.stats['timing_sources']}")
                
                # 毎バッチでチェックポイントとサマリーを保存
                self.save_checkpoint(output_dir, batch_count)
                self.save_summary(output_dir)
                self.save_detailed_state(state_file)
                
                # 目標達成チェック
                if self.stats["total_succeeded"] >= total_problems:
                    print(f"\n[info] Target reached: {self.stats['total_succeeded']}/{total_problems}")
                    break
                
                # 停止シグナルをチェック
                if self.should_stop:
                    print("\n[info] Graceful shutdown initiated...")
                    break
        
        # 最終同期
        self.force_sync(output_path)
        
        # 最終統計
        print("\n" + "="*60)
        print("[FINAL STATISTICS]")
        print("="*60)
        print(f"Total succeeded: {self.stats['total_succeeded']}/{total_problems}")
        print(f"Total abandoned: {self.stats['total_abandoned']}")
        print(f"Total parse errors: {self.stats['total_parse_errors']}")
        print(f"Total batches: {self.stats['total_batches']}")
        print(f"Success rate: {self.stats['total_succeeded']/max(1, self.stats['total_attempted'])*100:.1f}%")
        print(f"Parse error rate: {self.stats['total_parse_errors']/max(1, self.stats['total_attempted'])*100:.1f}%")
        print(f"Total tokens used: {self.stats['total_tokens']:,}")
        print(f"  - Prompt tokens: {self.stats['total_prompt_tokens']:,}")
        print(f"  - Completion tokens: {self.stats['total_completion_tokens']:,}")
        if self.stats["total_succeeded"] > 0:
            print(f"Average tokens per problem:")
            print(f"  - Prompt: {self.stats['total_prompt_tokens']/self.stats['total_succeeded']:.0f}")
            print(f"  - Completion: {self.stats['total_completion_tokens']/self.stats['total_succeeded']:.0f}")
            print(f"  - Total: {self.stats['total_tokens']/self.stats['total_succeeded']:.0f}")
        print(f"\nTiming information:")
        print(f"  - Metrics available: {self.stats['metrics_available']}")
        print(f"  - Timing sources distribution: {self.stats['timing_sources']}")
        print(f"Output file: {output_path}")
        
        # 最終サマリーを保存
        self.save_summary(output_dir)
        print(f"Summary saved: summary_{self.timestamp}.json")
        
        if self.should_stop:
            print("\n[info] Generation stopped by user signal")
            print(f"[info] Partial results saved: {self.stats['total_succeeded']} problems")

def main():
    _raise_rlimits()
    
    ap = argparse.ArgumentParser(description="Fixed Temperature HLE Generator (Debug Version)")
    
    # Model configuration
    ap.add_argument("--model", default="Qwen/Qwen3-235B-A22B-Thinking-2507")
    ap.add_argument("--tp", type=int, default=8,
                    help="Tensor parallelism degree (default: 8)")
    ap.add_argument("--max-model-len", type=int, default=131072)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.95,  # デフォルトを0.95に変更
                    help="GPU memory utilization (default: 0.95)")
    ap.add_argument("--quantization", type=str, default="fp8", choices=["none", "fp8"])
    ap.add_argument("--kv-cache-dtype", type=str, default="auto")
    
    # Generation configuration
    ap.add_argument("--num-problems", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16,  # デフォルトを16に変更
                    help="Batch size (default: 16)")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.5,
                    help="Fixed temperature for all generation")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--timeout-minutes", type=int, default=15,
                    help="Timeout in minutes (default: 15)")
    ap.add_argument("--max-retries", type=int, default=2,
                    help="Maximum retries before abandoning (default: 2)")
    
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
    print(f"[info] Tensor Parallelism (TP): {args.tp}")
    print(f"[info] GPU Memory Utilization: {args.gpu_memory_utilization}")
    print(f"[info] Batch Size: {args.batch_size}")
    
    llm_config = {
        "model": args.model,
        "tensor_parallel_size": args.tp,
        "max_model_len": args.max_model_len,
        "enforce_eager": True,
        "trust_remote_code": True,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "cpu_offload_gb": 0,  # CPUオフロードを明示的に無効化
    }
    
    if args.quantization == "fp8":
        llm_config["quantization"] = "fp8"
        print("[info] Using FP8 quantization")
    elif args.quantization == "none":
        print("[info] No additional quantization")
    else:
        llm_config["dtype"] = "float16"
    
    if args.kv_cache_dtype != "auto":
        llm_config["kv_cache_dtype"] = args.kv_cache_dtype
    
    print(f"[info] Total GPUs required: {args.tp}")
    print(f"[info] CPU offload: DISABLED")
    
    llm = LLM(**llm_config)
    print("[info] vLLM initialized successfully\n")
    
    # トークナイザーを取得
    tokenizer = llm.get_tokenizer()
    
    # 生成器を作成（トークナイザーを渡す）
    generator = FixedTempContinuousGenerator(
        llm=llm,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        timeout_seconds=args.timeout_minutes * 60,
        max_retries=args.max_retries
    )
    
    try:
        # 実行
        generator.run(
            total_problems=args.num_problems,
            output_dir=output_dir
        )
    except KeyboardInterrupt:
        print("\n[info] Interrupted by user, saving current state...")
    except Exception as e:
        print(f"\n[error] Unexpected error: {e}")
        print("[info] Saving current state...")
        import traceback
        traceback.print_exc()
    finally:
        # 最終的な状態を確実に保存
        if generator.timestamp:
            generator.save_summary(output_dir)
            print("[info] Final state saved")

if __name__ == "__main__":
    main()