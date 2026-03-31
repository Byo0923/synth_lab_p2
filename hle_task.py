#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hle_task.py - タスク管理とデータ永続化
"""

import json
import os
import pathlib
import random
from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass, field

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
    parse_error: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    generation_time: float = 0.0
    timing_source: str = ""

class TaskStateManager:
    """タスクの状態保存と管理"""
    
    @staticmethod
    def save_successful_task(task: GenerationTask, output_path: pathlib.Path):
        """成功したタスクを保存"""
        record = {
            "task_id": task.task_id,
            "input_prompt": task.prompt_data["prompt"],
            "prompt_metadata": task.prompt_data["metadata"],
            "raw_response": task.response_text,
            "parsed_problems": task.parsed_problems,
            "attempt_count": task.attempt_count,
            "status": task.last_status,
            "generation_time": task.generation_time,
            "timing_source": task.timing_source,
            "prompt_tokens": task.prompt_tokens,
            "completion_tokens": task.completion_tokens,
            "total_tokens": task.total_tokens,
            "timestamp": datetime.now().isoformat()
        }
        
        with output_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
    
    @staticmethod
    def save_checkpoint(output_dir: pathlib.Path, batch_num: int, stats: Dict,
                       pending_count: int, retry_count: int, completed_count: int, abandoned_count: int):
        """チェックポイントを保存"""
        checkpoint_path = output_dir / f"checkpoint_batch_{batch_num:04d}.json"
        checkpoint = {
            "batch_number": batch_num,
            "timestamp": datetime.now().isoformat(),
            "stats": stats,
            "queue_status": {
                "pending": pending_count,
                "retry_queue": retry_count,
                "completed": completed_count,
                "abandoned": abandoned_count
            },
            "success_rate": stats["total_succeeded"] / max(1, stats["total_attempted"]) * 100,
            "parse_error_rate": stats["total_parse_errors"] / max(1, stats["total_attempted"]) * 100,
            "avg_prompt_tokens": stats["total_prompt_tokens"] / max(1, stats["total_succeeded"]),
            "avg_completion_tokens": stats["total_completion_tokens"] / max(1, stats["total_succeeded"])
        }
        
        temp_path = checkpoint_path.with_suffix('.tmp')
        with temp_path.open("w", encoding="utf-8") as f:
            json.dump(checkpoint, f, ensure_ascii=False, indent=2)
        temp_path.replace(checkpoint_path)
        
        print(f"  [Checkpoint] Saved to {checkpoint_path.name}")
    
    @staticmethod
    def save_summary(output_dir: pathlib.Path, timestamp: str, stats: Dict, 
                    total_problems: int, batch_size: int, temperature: float,
                    pending_count: int, retry_count: int, completed_count: int, abandoned_count: int):
        """サマリーを保存"""
        summary_path = output_dir / f"summary_{timestamp}.json"
        summary = {
            "last_updated": datetime.now().isoformat(),
            "start_time": stats["start_time"],
            "elapsed_time": str(datetime.now() - datetime.fromisoformat(stats["start_time"])),
            "configuration": {
                "total_problems": total_problems,
                "batch_size": batch_size,
                "temperature": temperature
            },
            "results": stats,
            "queue_status": {
                "pending": pending_count,
                "retry_queue": retry_count,
                "completed": completed_count,
                "abandoned": abandoned_count
            },
            "success_rate": stats["total_succeeded"] / max(1, stats["total_attempted"]) * 100,
            "parse_error_rate": stats["total_parse_errors"] / max(1, stats["total_attempted"]) * 100,
            "problems_per_minute": stats["total_succeeded"] / max(1, (datetime.now() - datetime.fromisoformat(stats["start_time"])).total_seconds() / 60),
            "token_statistics": {
                "total_prompt_tokens": stats["total_prompt_tokens"],
                "total_completion_tokens": stats["total_completion_tokens"],
                "total_tokens": stats["total_tokens"],
                "avg_prompt_tokens": stats["total_prompt_tokens"] / max(1, stats["total_succeeded"]),
                "avg_completion_tokens": stats["total_completion_tokens"] / max(1, stats["total_succeeded"]),
                "avg_total_tokens": stats["total_tokens"] / max(1, stats["total_succeeded"])
            }
        }
        
        temp_path = summary_path.with_suffix('.tmp')
        with temp_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        temp_path.replace(summary_path)
    
    @staticmethod
    def force_sync(output_path: pathlib.Path):
        """ファイルシステムに強制同期"""
        try:
            with output_path.open("a") as f:
                os.fsync(f.fileno())
        except:
            pass