#!/usr/bin/env python3
"""
merge_jsonl.py
JSONLファイルを再帰的に検索してマージするスクリプト
重複するtask_idのデータはスキップされます
"""

import json
import os
import sys
from pathlib import Path
from typing import Set, Dict, Any, List
import argparse


def find_jsonl_files(directory: Path) -> List[Path]:
    """
    指定ディレクトリ内のJSONLファイルを再帰的に検索
    
    Args:
        directory: 検索するディレクトリのパス
    
    Returns:
        JSONLファイルパスのリスト
    """
    jsonl_files = []
    
    # .jsonlと.jsonlines両方の拡張子に対応
    for pattern in ['**/*.jsonl', '**/*.jsonlines']:
        jsonl_files.extend(directory.glob(pattern))
    
    return sorted(jsonl_files)


def process_jsonl_file(
    file_path: Path,
    seen_task_ids: Set[str],
    output_file,
    verbose: bool = False
) -> tuple[int, int, int]:
    """
    個別のJSONLファイルを処理
    
    Args:
        file_path: 処理するJSONLファイルのパス
        seen_task_ids: 既に処理済みのtask_idのセット
        output_file: 出力ファイルのハンドル
        verbose: 詳細出力フラグ
    
    Returns:
        (処理した行数, 追加した行数, スキップした行数)のタプル
    """
    total_lines = 0
    added_lines = 0
    skipped_lines = 0
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:  # 空行はスキップ
                    continue
                
                total_lines += 1
                
                try:
                    data = json.loads(line)
                    
                    # task_idの確認
                    if 'task_id' not in data:
                        print(f"⚠️  警告: {file_path}の{line_num}行目にtask_idがありません。スキップします。")
                        skipped_lines += 1
                        continue
                    
                    task_id = str(data['task_id'])
                    
                    # 重複チェック
                    if task_id in seen_task_ids:
                        print(f"⚠️  重複検出: task_id '{task_id}' は既に処理済みです。")
                        print(f"    ファイル: {file_path} (行: {line_num})")
                        skipped_lines += 1
                        continue
                    
                    # 新規データとして追加
                    seen_task_ids.add(task_id)
                    json.dump(data, output_file, ensure_ascii=False)
                    output_file.write('\n')
                    added_lines += 1
                    
                except json.JSONDecodeError as e:
                    print(f"❌ JSONパースエラー: {file_path}の{line_num}行目")
                    print(f"    エラー詳細: {e}")
                    skipped_lines += 1
                    continue
                    
    except Exception as e:
        print(f"❌ ファイル読み込みエラー: {file_path}")
        print(f"    エラー詳細: {e}")
        
    return total_lines, added_lines, skipped_lines


def merge_jsonl_files(
    input_directory: str,
    output_file_path: str,
    verbose: bool = False
) -> None:
    """
    メイン処理: JSONLファイルをマージ
    
    Args:
        input_directory: 入力ディレクトリのパス
        output_file_path: 出力ファイルのパス
        verbose: 詳細出力フラグ
    """
    input_dir = Path(input_directory)
    
    # 入力ディレクトリの確認
    if not input_dir.exists():
        print(f"❌ エラー: ディレクトリ '{input_directory}' が存在しません。")
        sys.exit(1)
    
    if not input_dir.is_dir():
        print(f"❌ エラー: '{input_directory}' はディレクトリではありません。")
        sys.exit(1)
    
    # JSONLファイルの検索
    print(f"🔍 '{input_directory}' 内のJSONLファイルを検索中...")
    jsonl_files = find_jsonl_files(input_dir)
    
    if not jsonl_files:
        print("⚠️  JSONLファイルが見つかりませんでした。")
        return
    
    print(f"📁 {len(jsonl_files)}個のJSONLファイルが見つかりました。")
    
    # 処理済みtask_idを記録するセット
    seen_task_ids: Set[str] = set()
    
    # 統計情報
    total_files = len(jsonl_files)
    total_lines_all = 0
    total_added_all = 0
    total_skipped_all = 0
    
    # 出力ファイルを開いて処理
    try:
        with open(output_file_path, 'w', encoding='utf-8') as output_file:
            for idx, jsonl_file in enumerate(jsonl_files, 1):
                relative_path = jsonl_file.relative_to(input_dir)
                
                if verbose:
                    print(f"\n[{idx}/{total_files}] 処理中: {relative_path}")
                
                total_lines, added_lines, skipped_lines = process_jsonl_file(
                    jsonl_file, 
                    seen_task_ids, 
                    output_file,
                    verbose
                )
                
                total_lines_all += total_lines
                total_added_all += added_lines
                total_skipped_all += skipped_lines
                
                if verbose and total_lines > 0:
                    print(f"    → 処理: {total_lines}行, 追加: {added_lines}行, スキップ: {skipped_lines}行")
    
    except Exception as e:
        print(f"❌ 出力ファイルの書き込みエラー: {output_file_path}")
        print(f"    エラー詳細: {e}")
        sys.exit(1)
    
    # 最終統計の表示
    print("\n" + "="*50)
    print("✅ マージ完了!")
    print(f"📊 統計情報:")
    print(f"  - 処理したファイル数: {total_files}")
    print(f"  - 処理した総行数: {total_lines_all}")
    print(f"  - 追加したデータ数: {total_added_all}")
    print(f"  - スキップしたデータ数: {total_skipped_all}")
    print(f"  - ユニークなtask_id数: {len(seen_task_ids)}")
    print(f"  - 出力ファイル: {output_file_path}")
    print("="*50)


def main():
    """コマンドライン引数の処理とメイン実行"""
    parser = argparse.ArgumentParser(
        description='JSONLファイルを再帰的に検索してマージ（重複チェック付き）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用例:
  python merge_jsonl.py /path/to/input/dir output.jsonl
  python merge_jsonl.py ./data merged_data.jsonl --verbose
        """
    )
    
    parser.add_argument(
        'input_directory',
        help='JSONLファイルを検索するディレクトリ'
    )
    
    parser.add_argument(
        'output_file',
        help='マージ結果を出力するファイル名'
    )
    
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='詳細な処理情報を表示'
    )
    
    args = parser.parse_args()
    
    # メイン処理の実行
    merge_jsonl_files(
        args.input_directory,
        args.output_file,
        args.verbose
    )


if __name__ == '__main__':
    main()