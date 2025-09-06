# convert_to_awq.sh
#!/usr/bin/env bash
set -eu

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MALLOC_ARENA_MAX=2
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export TQDM_DISABLE=1

# safetensors の mmap を避ける（念のため環境変数でも）
export SAFETENSORS_DISABLE_MMAP=1
export SAFETENSORS_FAST_OPEN=0

# Triton を使わない（インポート時の巨大メモリ消費・エラー回避）
export AWQ_STUB_TRITON=1

python convert_to_awq.py \
  --model /home/Competition2025/P07/shareP07/K_Nishizawa/deepseek-prover-671b_awq/bf16_deepseek-prover-v3-671b \
  --out   /home/Competition2025/P07/shareP07/K_Nishizawa/deepseek-prover-671b_awq/out_awq4 \
  --calib /home/Competition2025/P07/shareP07/K_Nishizawa/deepseek-prover-671b_awq/calib_texts.txt \
  --samples 1028 --max-chars 1200000 \
  --w-bits 4 --group-size 128 --zero-point 1
