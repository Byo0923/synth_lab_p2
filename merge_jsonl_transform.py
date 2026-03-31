#!/usr/bin/env python3
"""
merge_and_transform_jsonl.py
JSONLファイルを再帰的に検索してマージし、フラットな構造に変換するスクリプト
重複するdata_id（元task_id）のデータはスキップされます
"""

import json
import os
import sys
from pathlib import Path
from typing import Set, Dict, Any, List, Optional
import argparse


def transform_record(data: Dict[str, Any], min_length: int = 50) -> Optional[Dict[str, Any]]:
    """
    JSONLレコードを新しいフラット構造に変換

    Args:
        data: 元のJSONレコード
        min_length: think/answerの最小文字数（デフォルト: 50文字）

    Returns:
        変換されたレコード、または変換失敗時はNone
    """
    # フィールド名のマッピング
    field_mapping = {
        'math': 'Mathematics',
        'physics': 'Physics',
        'bio_med': 'BiologyAndMedicine',
        'chemistry': 'Chemistry',
        'cs_ai': 'ComputerScienceAndAI'
    }

    try:
        # 必須フィールドの確認
        if 'task_id' not in data:
            return None

        # prompt_metadataの確認
        if 'prompt_metadata' not in data or 'field' not in data['prompt_metadata']:
            return None

        # 新しい構造を作成
        transformed = {
            'data_id': data['task_id'],
            'subject': field_mapping.get(
                data['prompt_metadata']['field'],
                data['prompt_metadata']['field']
            ),
            'specific_field': data['prompt_metadata'].get('specific_field', ''),
            'prompt_tokens': data.get('prompt_tokens', 0),
            'completion_tokens': data.get('completion_tokens', 0),
            'total_tokens': data.get('total_tokens', 0),
            'answer_type': None,
            'question': '',
            'think': '',
            'answer': ''
        }

        # parsed_problemsから必要な情報を抽出
        if data.get('parsed_problems') and len(data['parsed_problems']) > 0:
            problem = data['parsed_problems'][0]
            transformed['question'] = problem.get('Problem', '')
            transformed['think'] = problem.get('Chain of Thought (CoT)', '')
            transformed['answer'] = problem.get('Answer', '')

        # 品質チェック: think/answerの長さを確認
        if len(transformed['think']) < min_length:
            return None  # thinkが短すぎる場合はスキップ

        if len(transformed['answer']) < min_length:
            return None  # answerが短すぎる場合はスキップ

        # questionも空でないことを確認
        if len(transformed['question']) < 10:
            return None  # questionが短すぎる場合はスキップ

        return transformed

    except Exception as e:
        print(f"    変換エラー: {e}")
        return None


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
    seen_data_ids: Set[str],
    output_file,
    excluded_records: List[Dict[str, Any]],
    min_length: int = 50,
    verbose: bool = False
) -> tuple[int, int, int, int]:
    """
    個別のJSONLファイルを処理して変換
    
    Args:
        file_path: 処理するJSONLファイルのパス
        seen_data_ids: 既に処理済みのdata_idのセット
        output_file: 出力ファイルのハンドル
        verbose: 詳細出力フラグ
    
    Returns:
        (処理した行数, 追加した行数, スキップした行数, 変換失敗数)のタプル
    """
    total_lines = 0
    added_lines = 0
    skipped_lines = 0
    transform_failures = 0
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:  # 空行はスキップ
                    continue
                
                total_lines += 1
                
                try:
                    data = json.loads(line)
                    
                    # データを変換
                    transformed_data = transform_record(data, min_length)

                    if transformed_data is None:
                        # 元の生レコードに除外理由を追加して保存
                        excluded_record = data.copy()
                        excluded_record["_exclusion_metadata"] = {
                            "file_path": str(file_path.relative_to(file_path.parents[2])),
                            "line_number": line_num,
                            "reason": "quality_filter",
                            "question_length": len(data.get('parsed_problems', [{}])[0].get('Problem', '')) if data.get('parsed_problems') else 0,
                            "think_length": len(data.get('parsed_problems', [{}])[0].get('Chain of Thought (CoT)', '')) if data.get('parsed_problems') else 0,
                            "answer_length": len(data.get('parsed_problems', [{}])[0].get('Answer', '')) if data.get('parsed_problems') else 0
                        }
                        excluded_records.append(excluded_record)

                        if verbose:
                            print(f"⚠️  品質フィルタで除外: {file_path}の{line_num}行目 (think:{excluded_record['_exclusion_metadata']['think_length']}, answer:{excluded_record['_exclusion_metadata']['answer_length']})")
                        transform_failures += 1
                        continue
                    
                    data_id = str(transformed_data['data_id'])
                    
                    # 重複チェック
                    if data_id in seen_data_ids:
                        # 元の生レコードに重複理由を追加して保存
                        excluded_record = data.copy()
                        excluded_record["_exclusion_metadata"] = {
                            "file_path": str(file_path.relative_to(file_path.parents[2])),
                            "line_number": line_num,
                            "reason": "duplicate",
                            "question_length": len(transformed_data['question']),
                            "think_length": len(transformed_data['think']),
                            "answer_length": len(transformed_data['answer'])
                        }
                        excluded_records.append(excluded_record)

                        if verbose:
                            print(f"⚠️  重複検出: data_id '{data_id}' は既に処理済みです。")
                            print(f"    ファイル: {file_path} (行: {line_num})")
                        skipped_lines += 1
                        continue
                    
                    # 新規データとして追加
                    seen_data_ids.add(data_id)
                    json.dump(transformed_data, output_file, ensure_ascii=False)
                    output_file.write('\n')
                    added_lines += 1
                    
                except json.JSONDecodeError as e:
                    # JSONパースエラーの場合は生データとエラー情報を保存
                    excluded_record = {
                        "raw_line": line,
                        "_exclusion_metadata": {
                            "file_path": str(file_path.relative_to(file_path.parents[2])),
                            "line_number": line_num,
                            "reason": "json_parse_error",
                            "error_detail": str(e)
                        }
                    }
                    excluded_records.append(excluded_record)

                    if verbose:
                        print(f"❌ JSONパースエラー: {file_path}の{line_num}行目")
                        print(f"    エラー詳細: {e}")
                    skipped_lines += 1
                    continue
                    
    except Exception as e:
        print(f"❌ ファイル読み込みエラー: {file_path}")
        print(f"    エラー詳細: {e}")
        
    return total_lines, added_lines, skipped_lines, transform_failures


def save_excluded_records(excluded_records: List[Dict[str, Any]], output_file_path: str) -> str:
    """
    除外されたレコードをJSONLファイルに保存

    Args:
        excluded_records: 除外されたレコードのリスト
        output_file_path: 元の出力ファイルパス

    Returns:
        除外リストファイルのパス
    """
    # 除外ファイル名を生成（元ファイル名 + "_excluded"）
    output_path = Path(output_file_path)
    excluded_file_path = output_path.parent / f"{output_path.stem}_excluded{output_path.suffix}"

    try:
        with open(excluded_file_path, 'w', encoding='utf-8') as f:
            for record in excluded_records:
                json.dump(record, f, ensure_ascii=False)
                f.write('\n')

        print(f"📝 除外リストを保存: {excluded_file_path}")
        print(f"   除外されたレコード数: {len(excluded_records)}")

        # 除外理由別の統計
        reason_counts = {}
        for record in excluded_records:
            reason = record.get('_exclusion_metadata', {}).get('reason', 'unknown')
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

        print("   除外理由別統計:")
        for reason, count in reason_counts.items():
            print(f"     - {reason}: {count}件")

        return str(excluded_file_path)

    except Exception as e:
        print(f"⚠️  除外リストの保存に失敗: {e}")
        return ""


def merge_and_transform_jsonl_files(
    input_directory: str,
    output_file_path: str,
    min_length: int = 50,
    verbose: bool = False
) -> None:
    """
    メイン処理: JSONLファイルをマージして変換
    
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
    
    # 処理済みdata_idを記録するセット
    seen_data_ids: Set[str] = set()

    # 除外されたレコードのリスト
    excluded_records: List[Dict[str, Any]] = []

    # 統計情報
    total_files = len(jsonl_files)
    total_lines_all = 0
    total_added_all = 0
    total_skipped_all = 0
    total_transform_failures_all = 0
    
    # 出力ファイルを開いて処理
    try:
        with open(output_file_path, 'w', encoding='utf-8') as output_file:
            for idx, jsonl_file in enumerate(jsonl_files, 1):
                relative_path = jsonl_file.relative_to(input_dir)
                
                if verbose:
                    print(f"\n[{idx}/{total_files}] 処理中: {relative_path}")
                
                total_lines, added_lines, skipped_lines, transform_failures = process_jsonl_file(
                    jsonl_file,
                    seen_data_ids,
                    output_file,
                    excluded_records,
                    min_length,
                    verbose
                )
                
                total_lines_all += total_lines
                total_added_all += added_lines
                total_skipped_all += skipped_lines
                total_transform_failures_all += transform_failures
                
                if verbose and total_lines > 0:
                    print(f"    → 処理: {total_lines}行, 追加: {added_lines}行, "
                          f"スキップ: {skipped_lines}行, 変換失敗: {transform_failures}行")
    
    except Exception as e:
        print(f"❌ 出力ファイルの書き込みエラー: {output_file_path}")
        print(f"    エラー詳細: {e}")
        sys.exit(1)

    # 除外リストを保存
    if excluded_records:
        save_excluded_records(excluded_records, output_file_path)

    # 最終統計の表示
    print("\n" + "="*50)
    print("✅ マージと変換完了!")
    print(f"📊 統計情報:")
    print(f"  - 処理したファイル数: {total_files}")
    print(f"  - 処理した総行数: {total_lines_all}")
    print(f"  - 追加したデータ数: {total_added_all}")
    print(f"  - スキップしたデータ数: {total_skipped_all}")
    print(f"  - 変換失敗数: {total_transform_failures_all}")
    print(f"  - 除外されたレコード数: {len(excluded_records)}")
    print(f"  - ユニークなdata_id数: {len(seen_data_ids)}")
    print(f"  - 出力ファイル: {output_file_path}")
    print("\n📋 出力フォーマット:")
    print("  以下の10個のキーを持つフラット構造:")
    print("  - data_id, subject, specific_field")
    print("  - prompt_tokens, completion_tokens, total_tokens")
    print("  - answer_type, question, think, answer")
    print("="*50)


def main():
    """コマンドライン引数の処理とメイン実行"""
    parser = argparse.ArgumentParser(
        description='JSONLファイルを再帰的に検索してマージし、フラット構造に変換',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用例:
  python merge_and_transform_jsonl.py /path/to/input/dir output.jsonl
  python merge_and_transform_jsonl.py ./data merged_data.jsonl --verbose
  
出力形式:
  10個のキーを持つフラットなJSONL形式に変換されます:
  - data_id (元: task_id)
  - subject (元: field, 値も変換)
  - specific_field
  - prompt_tokens, completion_tokens, total_tokens
  - answer_type (固定値: null)
  - question (元: parsed_problems→Problem)
  - think (元: parsed_problems→Chain of Thought (CoT))
  - answer (元: parsed_problems→Answer)
        """
    )
    
    parser.add_argument(
        '--input_directory',
        default="/home/Competition2025/P05/shareP05/workspace/synthetic_data/generated_qwen_235b_original_0921",
        help='JSONLファイルを検索するディレクトリ'
    )
    
    parser.add_argument(
        '--output_file',
        default="/home/Competition2025/P05/shareP05/workspace/synthetic_data/generated_qwen_235b_original_0921/merge_jsonl.jsonl",
        help='マージと変換結果を出力するファイル名'
    )
    
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='詳細な処理情報を表示'
    )

    parser.add_argument(
        '--min-length',
        type=int,
        default=50,
        help='think/answerの最小文字数（デフォルト: 50文字）'
    )
    
    args = parser.parse_args()
    
    # メイン処理の実行
    merge_and_transform_jsonl_files(
        args.input_directory,
        args.output_file,
        getattr(args, 'min_length'),
        args.verbose
    )


if __name__ == '__main__':
    main()