#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hle_solver_vllm.py
Humanity's Last Exam解答システム（vLLM版）- Parquetファイル対応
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
import multiprocessing as mp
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
import argparse
import pathlib
import gc
import signal
import base64
import pandas as pd
import pyarrow.parquet as pq
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from tqdm import tqdm


@dataclass
class HLEQuestion:
    """HLE問題のデータ構造"""
    question_id: str
    subject: str
    question: str
    choices: Optional[List[str]] = None
    question_type: str = "text"  # text, multiple_choice, short_answer
    has_image: bool = False
    image_data: Optional[Any] = None
    original_data: Dict = field(default_factory=dict)  # オリジナルデータを保持
    
    def is_llm_solvable(self) -> bool:
        """LLMのみで解答可能かチェック"""
        return not self.has_image


@dataclass 
class SolveTask:
    """解答タスク"""
    question: HLEQuestion
    prompt: str = ""
    response: str = ""
    answer: Any = None
    confidence: float = 0.0
    attempt_count: int = 0
    status: str = "pending"  # pending, success, failed, abandoned
    error_message: str = ""
    generation_time: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class HLEDataManager:
    """HLEデータのParquetファイル管理"""
    
    def __init__(self, data_dir: pathlib.Path):
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.original_jsonl = self.data_dir / "hle_original.jsonl"
        self.questions: List[HLEQuestion] = []
    
    def load_from_parquet(self, parquet_path: pathlib.Path) -> bool:
        """Parquetファイルから問題を読み込み"""
        if not parquet_path.exists():
            print(f"[error] Parquet file not found: {parquet_path}")
            return False
        
        print(f"[info] Loading questions from {parquet_path}")
        
        try:
            # Parquetファイルを読み込み
            df = pd.read_parquet(parquet_path)
            print(f"[info] Loaded {len(df)} rows from parquet")
            
            # カラム情報を表示
            print(f"[info] Columns: {', '.join(df.columns.tolist())}")
            
            # オリジナルデータをJSONLに保存（バイナリデータを適切に処理）
            print(f"[info] Saving original data to {self.original_jsonl}")
            with open(self.original_jsonl, 'w', encoding='utf-8') as f:
                for idx, row in df.iterrows():
                    # DataFrameの行を辞書に変換
                    row_dict = {}
                    for col, val in row.items():
                        if pd.isna(val):
                            row_dict[col] = None
                        elif isinstance(val, bytes):
                            # バイナリデータは base64 エンコード or スキップ
                            import base64
                            try:
                                # 小さいバイナリデータはbase64エンコード
                                if len(val) < 1000000:  # 1MB未満
                                    row_dict[col] = {
                                        "_type": "bytes",
                                        "data": base64.b64encode(val).decode('utf-8')
                                    }
                                else:
                                    row_dict[col] = {"_type": "bytes", "size": len(val)}
                            except:
                                row_dict[col] = {"_type": "bytes", "error": "encoding_failed"}
                        elif isinstance(val, (list, dict)):
                            # リストや辞書はそのまま
                            row_dict[col] = val
                        else:
                            # その他は文字列に変換
                            try:
                                row_dict[col] = val
                            except:
                                row_dict[col] = str(val)
                    
                    f.write(json.dumps(row_dict, ensure_ascii=False) + '\n')
            
            # 問題をHLEQuestionオブジェクトに変換
            self.questions = []
            for idx, row in df.iterrows():
                # 問題データを解析
                question_data = self._parse_question_row(row)
                if question_data:
                    self.questions.append(question_data)
            
            print(f"[info] Processed {len(self.questions)} questions")
            
            # LLMで解答可能な問題数を表示
            llm_solvable = sum(1 for q in self.questions if q.is_llm_solvable())
            print(f"[info] LLM-solvable questions: {llm_solvable}/{len(self.questions)}")
            
            return True
            
        except Exception as e:
            print(f"[error] Failed to load parquet file: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _parse_question_row(self, row) -> Optional[HLEQuestion]:
        """DataFrameの行をHLEQuestionに変換"""
        try:
            # 必須フィールドを確認
            question_text = None
            question_id = None
            subject = "Unknown"
            
            # よくあるフィールド名のバリエーションを確認
            question_fields = ['question', 'text', 'prompt', 'problem', 'content', 'question_text']
            for field in question_fields:
                if field in row and pd.notna(row[field]):
                    value = row[field]
                    # バイト型の場合はデコード
                    if isinstance(value, bytes):
                        try:
                            question_text = value.decode('utf-8')
                        except:
                            continue
                    else:
                        question_text = str(value)
                    break
            
            # IDフィールドを探す
            id_fields = ['id', 'question_id', 'problem_id', 'index', 'ID', 'Id']
            for field in id_fields:
                if field in row and pd.notna(row[field]):
                    question_id = str(row[field])
                    break
            
            if not question_id:
                question_id = f"q_{row.name}"  # インデックスを使用
            
            # 科目フィールドを探す
            subject_fields = ['subject', 'category', 'topic', 'field', 'discipline', 'Subject']
            for field in subject_fields:
                if field in row and pd.notna(row[field]):
                    subject = str(row[field])
                    break
            
            if not question_text:
                return None
            
            # 選択肢を探す
            choices = None
            choice_fields = ['choices', 'options', 'answers', 'alternatives', 'choice_A', 'A']
            
            # 個別の選択肢フィールド（A, B, C, D）をチェック
            individual_choices = []
            for letter in ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']:
                if letter in row and pd.notna(row[letter]):
                    choice_value = row[letter]
                    if isinstance(choice_value, bytes):
                        try:
                            choice_value = choice_value.decode('utf-8')
                        except:
                            choice_value = str(choice_value)
                    individual_choices.append(str(choice_value))
            
            if individual_choices:
                choices = individual_choices
            else:
                # まとめられた選択肢フィールドをチェック
                for field in choice_fields:
                    if field in row and pd.notna(row[field]):
                        choice_data = row[field]
                        if isinstance(choice_data, list):
                            choices = choice_data
                        elif isinstance(choice_data, str):
                            # JSON文字列の可能性
                            try:
                                parsed = json.loads(choice_data)
                                if isinstance(parsed, list):
                                    choices = parsed
                            except:
                                # カンマ区切りの可能性
                                if ',' in choice_data:
                                    choices = [c.strip() for c in choice_data.split(',')]
                        break
            
            # 画像の有無を確認
            has_image = False
            image_data = None
            image_fields = ['image', 'figure', 'diagram', 'visual', 'img', 'picture']
            for field in image_fields:
                if field in row and pd.notna(row[field]):
                    value = row[field]
                    if isinstance(value, bytes) and len(value) > 100:  # 実質的な画像データ
                        has_image = True
                        image_data = f"[Binary image data, {len(value)} bytes]"
                        break
                    elif isinstance(value, str) and len(value) > 100:  # base64など
                        has_image = True
                        image_data = "[Image data]"
                        break
            
            # 問題タイプを判定
            question_type = "short_answer"
            if choices:
                question_type = "multiple_choice"
            elif 'type' in row and pd.notna(row['type']):
                question_type = str(row['type'])
            elif 'question_type' in row and pd.notna(row['question_type']):
                question_type = str(row['question_type'])
            
            # オリジナルデータを保持（バイナリデータを除外）
            original_data = {}
            for col, val in row.items():
                if pd.isna(val):
                    original_data[col] = None
                elif isinstance(val, bytes):
                    original_data[col] = f"[Binary data, {len(val)} bytes]"
                else:
                    original_data[col] = val
            
            return HLEQuestion(
                question_id=question_id,
                subject=subject,
                question=question_text,
                choices=choices,
                question_type=question_type,
                has_image=has_image,
                image_data=image_data,
                original_data=original_data
            )
            
        except Exception as e:
            print(f"[warning] Failed to parse row {row.name}: {e}")
            return None
    
    def get_llm_solvable_questions(self, limit: Optional[int] = None) -> List[HLEQuestion]:
        """LLMで解答可能な問題のみを取得"""
        llm_questions = [q for q in self.questions if q.is_llm_solvable()]
        
        if limit:
            llm_questions = llm_questions[:limit]
        
        return llm_questions


class HLESolver:
    """HLE問題解答システム"""
    
    def __init__(
        self,
        llm,
        tokenizer,
        batch_size: int = 20,
        max_tokens: int = 2048,
        temperature: float = 0.7,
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
        self.pending_tasks: List[SolveTask] = []
        self.completed_tasks: List[SolveTask] = []
        self.failed_tasks: List[SolveTask] = []
        
        # 統計
        self.stats = {
            "total_questions": 0,
            "total_attempted": 0,
            "total_succeeded": 0,
            "total_failed": 0,
            "total_batches": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "start_time": datetime.now().isoformat()
        }
        
        self.should_stop = False
        signal.signal(signal.SIGTERM, self.handle_shutdown)
        signal.signal(signal.SIGINT, self.handle_shutdown)
    
    def handle_shutdown(self, signum, frame):
        """グレースフルシャットダウン"""
        print(f"\n[info] Received signal {signum}, finishing current batch...")
        self.should_stop = True
    
    def create_prompt(self, question: HLEQuestion) -> str:
        """問題に対するプロンプトを生成"""
        base_prompt = f"""You are solving a question from Humanity's Last Exam, a challenging academic benchmark.

Subject: {question.subject}
Question ID: {question.question_id}

Question:
{question.question}
"""
        
        if question.choices:
            base_prompt += "\nChoices:\n"
            for i, choice in enumerate(question.choices):
                base_prompt += f"{chr(65+i)}. {choice}\n"
            base_prompt += "\nProvide your answer as a single letter (A, B, C, D, etc.) corresponding to the correct choice."
        else:
            base_prompt += "\nProvide a clear, concise answer to the question."
        
        base_prompt += """

Think step by step and explain your reasoning thoroughly, then provide your final answer.
Also provide your confidence level (0-100%) for this answer.

Format your response as:
Reasoning: [your detailed step-by-step reasoning]
Answer: [your final answer - single letter for multiple choice, or complete answer for open questions]
Confidence: [0-100]%
"""
        
        return base_prompt
    
    def parse_response(self, response: str, question_type: str) -> Tuple[Any, float]:
        """応答から答えと確信度を抽出"""
        answer = None
        confidence = 0.0
        
        lines = response.strip().split('\n')
        
        for line in lines:
            if line.startswith('Answer:'):
                answer_text = line.replace('Answer:', '').strip()
                if question_type == 'multiple_choice':
                    # A, B, C, D形式の答えを抽出
                    for char in answer_text:
                        if char.upper() in 'ABCDEFGHIJ':
                            answer = char.upper()
                            break
                else:
                    answer = answer_text
            
            elif line.startswith('Confidence:'):
                conf_text = line.replace('Confidence:', '').strip()
                # パーセント記号を削除して数値を抽出
                conf_text = conf_text.replace('%', '').strip()
                try:
                    confidence = float(conf_text) / 100.0
                except:
                    confidence = 0.5
        
        # 答えが見つからない場合、応答全体から探す
        if answer is None and question_type == 'multiple_choice':
            # 最後の行付近で単独の文字を探す
            for line in reversed(lines[-5:]):
                line = line.strip()
                if len(line) == 1 and line.upper() in 'ABCDEFGHIJ':
                    answer = line.upper()
                    break
        
        return answer, confidence
    
    def prepare_tasks(self, questions: List[HLEQuestion]):
        """問題をタスクに変換"""
        for question in questions:
            prompt = self.create_prompt(question)
            task = SolveTask(
                question=question,
                prompt=prompt
            )
            self.pending_tasks.append(task)
    
    def get_next_batch(self) -> List[SolveTask]:
        """次のバッチを取得"""
        batch = []
        
        # リトライタスクを優先
        retryable = [t for t in self.failed_tasks if t.attempt_count < self.max_retries]
        while len(batch) < self.batch_size and retryable:
            task = retryable.pop(0)
            self.failed_tasks.remove(task)
            batch.append(task)
        
        # 新規タスク
        while len(batch) < self.batch_size and self.pending_tasks:
            batch.append(self.pending_tasks.pop(0))
        
        return batch
    
    def process_batch(self, batch: List[SolveTask]) -> Dict[str, int]:
        """バッチ処理"""
        from vllm import SamplingParams
        
        if not batch:
            return {"success": 0, "failed": 0}
        
        prompts = [task.prompt for task in batch]
        
        sp = SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stop=["\n\n\n\n", "[END]", "</response>"]
        )
        
        print(f"  Processing {len(batch)} questions...")
        batch_start = time.time()
        
        try:
            results = self.llm.generate(prompts, sp)
            batch_duration = time.time() - batch_start
            
        except Exception as e:
            print(f"  [ERROR] Generation failed: {e}")
            for task in batch:
                task.status = "failed"
                task.error_message = str(e)
                self.failed_tasks.append(task)
            return {"success": 0, "failed": len(batch)}
        
        print(f"  Batch completed in {batch_duration:.1f}s")
        
        counts = {"success": 0, "failed": 0}
        
        for task, result in zip(batch, results):
            task.attempt_count += 1
            self.stats["total_attempted"] += 1
            
            task.response = result.outputs[0].text
            task.generation_time = batch_duration / len(batch)
            
            # トークン数統計
            if hasattr(result.outputs[0], 'token_ids'):
                task.completion_tokens = len(result.outputs[0].token_ids)
            else:
                task.completion_tokens = len(self.tokenizer.encode(task.response))
            
            task.prompt_tokens = len(self.tokenizer.encode(task.prompt))
            
            self.stats["total_prompt_tokens"] += task.prompt_tokens
            self.stats["total_completion_tokens"] += task.completion_tokens
            
            # 応答をパース
            answer, confidence = self.parse_response(task.response, task.question.question_type)
            
            if answer is not None:
                task.answer = answer
                task.confidence = confidence
                task.status = "success"
                self.completed_tasks.append(task)
                self.stats["total_succeeded"] += 1
                counts["success"] += 1
                print(f"    ✓ {task.question.question_id}: Answer={answer}, Confidence={confidence:.0%}")
            else:
                task.status = "failed"
                task.error_message = "Failed to parse answer"
                
                if task.attempt_count >= self.max_retries:
                    self.stats["total_failed"] += 1
                    counts["failed"] += 1
                    print(f"    ✗ {task.question.question_id}: Failed to parse (abandoned)")
                else:
                    self.failed_tasks.append(task)
                    print(f"    ✗ {task.question.question_id}: Failed to parse (will retry)")
        
        return counts
    
    def run(self, questions: List[HLEQuestion], output_path: pathlib.Path):
        """解答を実行"""
        self.stats["total_questions"] = len(questions)
        
        print("="*60)
        print("[HLE SOLVER]")
        print("="*60)
        print(f"Total questions: {len(questions)}")
        print(f"Batch size: {self.batch_size}")
        print(f"Temperature: {self.temperature}")
        print(f"Max retries: {self.max_retries}")
        print("="*60 + "\n")
        
        # タスクを準備
        self.prepare_tasks(questions)
        
        batch_count = 0
        
        # 出力ファイルを開く
        with open(output_path, 'w', encoding='utf-8') as f:
            with tqdm(total=len(questions), desc="Solving questions") as pbar:
                while not self.should_stop and (self.pending_tasks or 
                      any(t.attempt_count < self.max_retries for t in self.failed_tasks)):
                    
                    batch = self.get_next_batch()
                    if not batch:
                        break
                    
                    batch_count += 1
                    self.stats["total_batches"] = batch_count
                    print(f"\n[Batch {batch_count}]")
                    
                    counts = self.process_batch(batch)
                    
                    # 成功したタスクを保存
                    for task in self.completed_tasks[-counts["success"]:]:
                        result = {
                            "question_id": task.question.question_id,
                            "subject": task.question.subject,
                            "question": task.question.question,
                            "question_type": task.question.question_type,
                            "choices": task.question.choices,
                            "answer": task.answer,
                            "confidence": task.confidence,
                            "response": task.response,
                            "reasoning": task.response,  # 完全な推論過程
                            "generation_time": task.generation_time,
                            "prompt_tokens": task.prompt_tokens,
                            "completion_tokens": task.completion_tokens,
                            "timestamp": datetime.now().isoformat(),
                            "original_data": task.question.original_data  # オリジナルデータも保持
                        }
                        f.write(json.dumps(result, ensure_ascii=False) + '\n')
                        f.flush()
                        pbar.update(1)
                    
                    print(f"  Results: {counts['success']} success, {counts['failed']} failed")
                    print(f"  Progress: {self.stats['total_succeeded']}/{len(questions)}")
        
        # 最終統計
        print("\n" + "="*60)
        print("[FINAL STATISTICS]")
        print("="*60)
        print(f"Total succeeded: {self.stats['total_succeeded']}/{len(questions)}")
        print(f"Total failed: {self.stats['total_failed']}")
        print(f"Success rate: {self.stats['total_succeeded']/max(1, len(questions))*100:.1f}%")
        print(f"Total tokens: {self.stats['total_prompt_tokens'] + self.stats['total_completion_tokens']:,}")
        print(f"Output file: {output_path}")


def main():
    ap = argparse.ArgumentParser(description="HLE Solver with vLLM - Parquet Support")
    
    # Model configuration
    ap.add_argument("--model", default="Qwen/Qwen3-235B-A22B-Thinking-2507")
    ap.add_argument("--tp", type=int, default=8, help="Tensor parallelism degree")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    ap.add_argument("--quantization", type=str, default="fp8", choices=["none", "fp8"])
    
    # Solving configuration
    ap.add_argument("--max-questions", type=int, default=None, help="Maximum questions to solve")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-retries", type=int, default=2)
    
    # Data configuration
    ap.add_argument("--parquet-file", type=str, default="test-00000-of-00001.parquet",
                   help="Path to HLE parquet file")
    ap.add_argument("--data-dir", type=str, default="hle_data")
    ap.add_argument("--output-dir", type=str, default="hle_results")
    
    args = ap.parse_args()
    
    # ディレクトリ作成
    data_dir = pathlib.Path(args.data_dir)
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Parquetファイルのパスを確認
    parquet_path = pathlib.Path(args.parquet_file)
    if not parquet_path.exists():
        # 実行ディレクトリから探す
        parquet_path = pathlib.Path.cwd() / args.parquet_file
    
    if not parquet_path.exists():
        print(f"[error] Parquet file not found: {args.parquet_file}")
        print(f"[info] Please ensure the file exists in the current directory or provide full path")
        return
    
    # データマネージャーを初期化
    data_manager = HLEDataManager(data_dir)
    
    # Parquetファイルから問題を読み込み
    if not data_manager.load_from_parquet(parquet_path):
        print("[error] Failed to load questions from parquet")
        return
    
    # LLMで解答可能な問題のみ取得
    questions = data_manager.get_llm_solvable_questions(limit=args.max_questions)
    print(f"[info] Will solve {len(questions)} LLM-solvable questions")
    
    if not questions:
        print("[error] No LLM-solvable questions found")
        return
    
    # vLLM初期化
    from vllm import LLM
    
    gc.collect()
    
    print("[info] Initializing vLLM...")
    print(f"[info] Model: {args.model}")
    print(f"[info] TP: {args.tp}, GPU Memory: {args.gpu_memory_utilization}")
    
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
    
    llm = LLM(**llm_config)
    print("[info] vLLM initialized successfully\n")
    
    # トークナイザーを取得
    tokenizer = llm.get_tokenizer()
    
    # ソルバーを作成
    solver = HLESolver(
        llm=llm,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        max_retries=args.max_retries
    )
    
    # 出力ファイルパス
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"hle_answers_{timestamp}.jsonl"
    
    try:
        solver.run(questions, output_path)
        
        # サマリーを保存
        summary_path = output_dir / f"hle_summary_{timestamp}.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump({
                "model": args.model,
                "parquet_file": str(parquet_path),
                "original_jsonl": str(data_manager.original_jsonl),
                "configuration": {
                    "batch_size": args.batch_size,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "max_tokens": args.max_tokens
                },
                "statistics": solver.stats,
                "timestamp": timestamp
            }, f, indent=2, ensure_ascii=False)
        
        print(f"[info] Summary saved to {summary_path}")
        print(f"[info] Original data saved to {data_manager.original_jsonl}")
        
    except KeyboardInterrupt:
        print("\n[info] Interrupted by user")
    except Exception as e:
        print(f"\n[error] Unexpected error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Pandas/PyArrowのインストール確認
    try:
        import pandas as pd
        import pyarrow.parquet as pq
    except ImportError:
        print("[error] Required libraries not found. Please install:")
        print("  pip install pandas pyarrow")
        sys.exit(1)
    
    main()