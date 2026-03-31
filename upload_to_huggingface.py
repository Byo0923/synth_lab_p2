#!/usr/bin/env python3
"""
upload_to_huggingface.py
JSONLファイルをHugging Face Datasetsにアップロードするスクリプト
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
import argparse
from datasets import Dataset, DatasetDict
from huggingface_hub import login, HfApi
import pandas as pd


def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """
    JSONLファイルを読み込んでリストとして返す
    
    Args:
        file_path: JSONLファイルのパス
    
    Returns:
        JSONレコードのリスト
    """
    records = []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:  # 空行はスキップ
                    continue
                
                try:
                    record = json.loads(line)
                    records.append(record)
                except json.JSONDecodeError as e:
                    print(f"⚠️  JSONパースエラー: 行 {line_num}")
                    print(f"    エラー詳細: {e}")
                    continue
        
        print(f"✅ {len(records)}件のレコードを読み込みました")
        return records
        
    except Exception as e:
        print(f"❌ ファイル読み込みエラー: {file_path}")
        print(f"    エラー詳細: {e}")
        sys.exit(1)


def validate_records(records: List[Dict[str, Any]]) -> bool:
    """
    レコードが必要なキーを持っているか検証
    
    Args:
        records: 検証するレコードのリスト
    
    Returns:
        検証成功時True、失敗時False
    """
    required_keys = {
        'data_id', 'subject', 'specific_field', 
        'prompt_tokens', 'completion_tokens', 'total_tokens',
        'answer_type', 'question', 'think', 'answer'
    }
    
    if not records:
        print("❌ レコードが空です")
        return False
    
    # 最初のレコードでキーをチェック
    sample_record = records[0]
    missing_keys = required_keys - set(sample_record.keys())
    
    if missing_keys:
        print(f"❌ 必須キーが不足しています: {missing_keys}")
        return False
    
    print(f"✅ データ構造の検証完了（{len(required_keys)}個の必須キー確認）")
    return True


def create_dataset(records: List[Dict[str, Any]]) -> Dataset:
    """
    レコードリストからHugging Face Datasetを作成

    Args:
        records: JSONレコードのリスト

    Returns:
        Hugging Face Dataset
    """
    # DataFrameを経由してDatasetを作成（型の一貫性のため）
    df = pd.DataFrame(records)

    # データ型の確認と調整
    print("\n📊 データ統計:")
    print(f"  - レコード数: {len(df)}")
    print(f"  - カラム数: {len(df.columns)}")
    print(f"  - ユニークなsubject: {df['subject'].nunique()}")
    print(f"  - ユニークなspecific_field: {df['specific_field'].nunique()}")

    # データ型のデバッグ出力
    print("\n🔍 データ型チェック:")
    for col in df.columns:
        sample_val = df[col].iloc[0] if len(df) > 0 else None
        print(f"  - {col}: {type(sample_val)} | {str(sample_val)[:50]}...")

    # 文字列に変換が必要なカラムを処理
    text_columns = ['question', 'think', 'answer']
    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].astype(str)

    # Datasetに変換
    dataset = Dataset.from_pandas(df)

    return dataset


def upload_to_huggingface(
    dataset: Dataset,
    repo_id: str,
    token: Optional[str] = None,
    private: bool = False,
    branch: str = "main"
) -> None:
    """
    DatasetをHugging Faceにアップロード
    
    Args:
        dataset: アップロードするDataset
        repo_id: リポジトリID（例: "team-suzuki/seed_data_v1"）
        token: Hugging Faceのアクセストークン
        private: プライベートリポジトリとして作成するか
        branch: アップロード先のブランチ
    """
    try:
        # ログイン（トークンが提供された場合）
        if token:
            login(token=token)
            print("✅ Hugging Faceへのログイン成功")
        
        # DatasetDictとして整形（trainスプリットとして保存）
        dataset_dict = DatasetDict({"train": dataset})
        
        # アップロード
        print(f"\n📤 アップロード開始: {repo_id}")
        print(f"  - ブランチ: {branch}")
        print(f"  - プライベート: {private}")
        
        # branchパラメータをサポートしているかチェック
        try:
            dataset_dict.push_to_hub(
                repo_id,
                private=private,
                revision=branch  # revisionパラメータを試す
            )
        except TypeError:
            # revisionもサポートしていない場合は基本パラメータのみ
            dataset_dict.push_to_hub(
                repo_id,
                private=private
            )
            if branch != "main":
                print(f"⚠️  注意: ブランチ指定 '{branch}' はサポートされていません。mainブランチにアップロードしました。")
        
        print(f"\n✅ アップロード完了!")
        print(f"🔗 URL: https://huggingface.co/datasets/{repo_id}")
        
    except Exception as e:
        print(f"❌ アップロードエラー: {e}")
        sys.exit(1)


def get_dataset_info(repo_id: str, token: Optional[str] = None) -> None:
    """
    既存のデータセット情報を取得して表示
    
    Args:
        repo_id: リポジトリID
        token: Hugging Faceのアクセストークン
    """
    try:
        api = HfApi(token=token)
        info = api.dataset_info(repo_id)
        
        print(f"\n📊 既存データセット情報:")
        print(f"  - リポジトリ: {repo_id}")
        print(f"  - 最終更新: {info.lastModified}")
        print(f"  - サイズ: {info.size if hasattr(info, 'size') else 'N/A'}")
        
    except Exception as e:
        print(f"ℹ️  既存のデータセット情報を取得できませんでした: {e}")


def main():
    """コマンドライン引数の処理とメイン実行"""
    parser = argparse.ArgumentParser(
        description='JSONLファイルをHugging Face Datasetsにアップロード',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用例:
  # 基本的な使用（環境変数HF_TOKENを使用）
  python upload_to_huggingface.py merged_data.jsonl team-suzuki/seed_data_v1
  
  # トークンを指定
  python upload_to_huggingface.py merged_data.jsonl team-suzuki/seed_data_v1 --token YOUR_TOKEN
  
  # プライベートリポジトリとしてアップロード
  python upload_to_huggingface.py merged_data.jsonl team-suzuki/seed_data_v1 --private
  
  # 特定のブランチにアップロード
  python upload_to_huggingface.py merged_data.jsonl team-suzuki/seed_data_v1 --branch dev

環境変数:
  HF_TOKEN: Hugging Faceのアクセストークン（--tokenオプションで上書き可能）
        """
    )
    
    parser.add_argument(
        'input_file',
        help='アップロードするJSONLファイル'
    )
    
    parser.add_argument(
        'repo_id',
        help='Hugging FaceのリポジトリID（例: team-suzuki/seed_data_v1）'
    )
    
    parser.add_argument(
        '--token',
        type=str,
        help='Hugging Faceのアクセストークン（未指定時は環境変数HF_TOKENを使用）'
    )
    
    parser.add_argument(
        '--private',
        action='store_true',
        help='プライベートリポジトリとして作成'
    )
    
    parser.add_argument(
        '--branch',
        type=str,
        default='main',
        help='アップロード先のブランチ（デフォルト: main）'
    )
    
    parser.add_argument(
        '--skip-validation',
        action='store_true',
        help='データ検証をスキップ'
    )
    
    args = parser.parse_args()
    
    # ファイルの存在確認
    if not Path(args.input_file).exists():
        print(f"❌ ファイルが見つかりません: {args.input_file}")
        sys.exit(1)
    
    print(f"📁 入力ファイル: {args.input_file}")
    print(f"🎯 アップロード先: {args.repo_id}")
    
    # トークンの取得（コマンドライン引数 > 環境変数）
    token = args.token or os.environ.get('HF_TOKEN')
    
    if not token:
        print("\n⚠️  警告: トークンが指定されていません。")
        print("  公開リポジトリへの書き込み権限がない場合はエラーになります。")
        response = input("続行しますか? (y/n): ")
        if response.lower() != 'y':
            print("中止しました。")
            sys.exit(0)
    
    # 既存のデータセット情報を取得
    get_dataset_info(args.repo_id, token)
    
    # JSONLファイルを読み込み
    print(f"\n📖 JSONLファイルを読み込み中...")
    records = load_jsonl(args.input_file)
    
    # データ検証
    if not args.skip_validation:
        print(f"\n🔍 データ検証中...")
        if not validate_records(records):
            print("❌ データ検証に失敗しました。")
            print("  --skip-validationオプションで検証をスキップできます。")
            sys.exit(1)
    
    # Datasetを作成
    print(f"\n🔨 Datasetを作成中...")
    dataset = create_dataset(records)
    
    # アップロード
    upload_to_huggingface(
        dataset,
        args.repo_id,
        token=token,
        private=args.private,
        branch=args.branch
    )


if __name__ == '__main__':
    import os
    main()