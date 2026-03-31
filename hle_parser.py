#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hle_parser.py - レスポンスパーサーとプロンプト強化機能
"""

import json
import re
from typing import Dict, List, Tuple, Optional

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
            # 不完全な配列の修復試行
            if not text.endswith(']'):
                last_brace = text.rfind('}')
                if last_brace > 0:
                    text = text[:last_brace+1] + ']'
            
            parsed = json.loads(text)
            if isinstance(parsed, list) and len(parsed) > 0:
                valid_problems = []
                required_keys = ["Problem", "Chain of Thought (CoT)", "Answer"]
                
                for i, item in enumerate(parsed):
                    if isinstance(item, dict):
                        missing_keys = [k for k in required_keys if k not in item]
                        
                        if not missing_keys:
                            # 最小限の検証
                            if len(str(item.get("Problem", ""))) > 10:
                                valid_problems.append(item)
                        else:
                            # デバッグ情報
                            if i == 0:  # 最初のアイテムのみ詳細表示
                                return None, f"Item {i} missing keys: {missing_keys}"
                
                if valid_problems:
                    return valid_problems, ""
                else:
                    return None, f"No valid problems found in {len(parsed)} items"
            else:
                return None, f"Not a valid list or empty list"
    except json.JSONDecodeError as e:
        error_msg = f"JSON array decode error at position {e.pos}: {e.msg}"
    except Exception as e:
        error_msg = f"Parse error: {str(e)[:100]}"
    
    # 2. 単一のJSONオブジェクト
    try:
        # 最初の完全なJSONオブジェクトを抽出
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
            
            required_keys = ["Problem", "Chain of Thought (CoT)", "Answer"]
            missing_keys = [k for k in required_keys if k not in parsed]
            
            if not missing_keys:
                # 最小限の検証
                if len(str(parsed.get("Problem", ""))) > 10:
                    return [parsed], ""
                else:
                    return None, "Problem text too short"
            else:
                return None, f"Single object missing keys: {missing_keys}"
    except json.JSONDecodeError as e:
        pass
    except Exception:
        pass
    
    # 3. 最終的な失敗
    # エラーメッセージに有用な情報を含める
    preview = text[:200] + "..." if len(text) > 200 else text
    return None, error_msg if 'error_msg' in locals() else f"Could not parse. Preview: {preview}"

def enhance_prompt_for_retry(original_prompt: str, attempt_number: int, parse_error: str = "") -> str:
    """
    リトライ時にプロンプトを強化
    """
    # エラーメッセージを短縮（長すぎるとプロンプトが肥大化）
    short_error = parse_error[:200] if len(parse_error) > 200 else parse_error
    
    if attempt_number == 1:
        enhancement = f"""
CRITICAL: Your previous response could not be parsed correctly.
Error: {short_error}

You MUST return ONLY a valid JSON array, starting with [ and ending with ].
DO NOT include any explanatory text, markdown formatting, or code blocks.
DO NOT use ``` or any other formatting.

Required structure for EACH problem:
{{
  "Problem": "clear problem statement (must be substantial)",
  "Chain of Thought (CoT)": "detailed step-by-step reasoning (500+ words)",
  "Answer": "final answer with clear conclusion"
}}

IMPORTANT:
- Start your response with [
- End your response with ]
- Include all three required keys
- Make sure the Problem field has actual content

Now, generate the problem again following this EXACT format:
"""
    else:
        # 2回目以降のリトライ：より厳密な指示
        enhancement = f"""
FINAL ATTEMPT - STRICT JSON REQUIRED:
Previous error: {short_error}

Return ONLY this EXACT structure with NO other text:
[
  {{
    "Problem": "Your complete problem statement here",
    "Chain of Thought (CoT)": "Your detailed reasoning here (must be 500+ words)",
    "Answer": "Your final answer here"
  }}
]

CRITICAL RULES:
1. First character must be [
2. Last character must be ]
3. NO text before or after the JSON
4. All three keys MUST be present
5. Values must be non-empty strings

START YOUR RESPONSE WITH [ AND END WITH ]
"""
    
    # 元のプロンプトの最後の指示部分を置き換え
    if "Format your response" in original_prompt:
        parts = original_prompt.split("Format your response")
        return parts[0] + enhancement
    else:
        return original_prompt + "\n\n" + enhancement

def validate_parsed_problem(problem: Dict) -> bool:
    """
    パースされた問題の詳細検証
    """
    required_keys = ["Problem", "Chain of Thought (CoT)", "Answer"]
    
    # キーの存在確認
    for key in required_keys:
        if key not in problem:
            return False
        
        # 値が文字列で、かつ空でないことを確認
        value = problem[key]
        if not isinstance(value, str) or len(value.strip()) < 10:
            return False
    
    # CoTの長さチェック（最低100単語）
    cot = problem["Chain of Thought (CoT)"]
    word_count = len(cot.split())
    if word_count < 100:
        return False
    
    return True

def extract_json_from_markdown(text: str) -> Optional[str]:
    """
    マークダウンコードブロックからJSONを抽出（フォールバック用）
    """
    # ```json ... ``` パターンを探す
    pattern = r'```(?:json)?\s*(\[.*?\]|\{.*?\})\s*```'
    match = re.search(pattern, text, re.DOTALL)
    
    if match:
        return match.group(1)
    
    return None