#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import torch
import deepspeed
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, logging as hf_logging

# (0) 環境変数設定
os.environ["TRANSFORMERS_NO_VISION"] = "1"
os.environ["TRANSFORMERS_TRUST_REMOTE_CODE"] = "true"
# (必要に応じて CUDA_HOME を設定)
# os.environ["CUDA_HOME"] = "/usr/local/cuda"

# ログレベル抑制
hf_logging.set_verbosity_error()

# (1) モデルとトークナイザ
MODEL_DIR = "/home/Competition2025/P07/shareP07/share_model/quantized_prover_v2_4bit"
config    = AutoConfig.from_pretrained(MODEL_DIR, trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
# まずは CPU に読み込む
model     = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    config=config,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map={"": "cpu"},
)

# (2) DeepSpeed ZeRO-Inference 初期化
mp_size = torch.cuda.device_count()
ds_engine = deepspeed.init_inference(
    model,
    dtype=torch.float16,
    replace_with_kernel_inject=True,
    tensor_parallel={"tp_size": 8}  # ← これで MPI を使わず単一GPU推論
)

# (3) 推論関数
def generate(prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    output_ids = ds_engine.generate(
        **inputs,
        max_new_tokens=1024,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1,
    )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)

# (4) メイン実行
if __name__ == "__main__":
    prompt = (
        "あなたは冷静沈着な数学博士です。"
        "群論について高度な問題を一つ出題し、その解答を示してください。"
    )
    print(generate(prompt))
