#!/bin/bash
#SBATCH --job-name=NoResv_OCR_NK
#SBATCH --partition=P08317
#SBATCH --nodelist=osk-gpu57
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=8
#SBATCH --mem=1024G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.log

set -euo pipefail

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "▶︎ Job started at $(date)"
echo "▶︎ Host: $(hostname)"
echo "▶︎ CWD : $(pwd)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# === Conda環境のアクティベート（固定パス）===
# base: /home/appli/miniconda3/24.7.1-py312
source /home/appli/miniconda3/24.7.1-py312/etc/profile.d/conda.sh
conda activate qwen3_vl_env
echo "✅ Activated qwen3_vl_env"

# vLLM/worker設定（必要なら）
# スクリプト側は VLLM_USE_V1 をデフォルト "1" に寄せているので、ここでは固定しない
export VLLM_WORKER_MULTIPROC_METHOD=spawn
echo "export VLLM_WORKER_MULTIPROC_METHOD=spawn"

python inference_few_shot_sanford_table.py \
  --model Qwen/Qwen3-VL-235B-A22B-Instruct-FP8 \
  --contents-json /home/katsuhiko.nishizawa/ocr_qwen3_vl/sanford_guide_to_antimicrobial_therapy_2025_55th_japanese_edition/contents_list.json \
  --images-dir /home/katsuhiko.nishizawa/ocr_qwen3_vl/sanford_guide_to_antimicrobial_therapy_2025_55th_japanese_edition/images_rotated \
  --output-dir /home/katsuhiko.nishizawa/ocr_qwen3_vl/sanford_guide_to_antimicrobial_therapy_2025_55th_japanese_edition/ocr_outputs_temp2 \
  --start-from 0 \
  --page-offset 2 \
  --tensor-parallel-size 8 \
  --max-model-len 65536 \
  --stop-token-ids 151643 \
  --enable-expert-parallel \
  --log-path /home/katsuhiko.nishizawa/ocr_qwen3_vl/logs/run_sanford_fp8.log \
  --vram-log-jsonl /home/katsuhiko.nishizawa/ocr_qwen3_vl/logs/vram_sanford_fp8.jsonl

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "▶︎ Finished at $(date)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
