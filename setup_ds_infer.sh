#!/bin/bash
# setup_deepseek.sh

# === エラーハンドリング ===
set -e

# === モジュール初期化とロード ===
module purge

module load miniconda/24.7.1-py312
module load cuda/12.4
module load cudnn/9.6.0
module load nccl/2.20.5

module load cuda/11.8



# === 状態確認 ===
echo "✅ Environment setup complete"
echo "Conda env: $(conda info --envs | grep '*' | awk '{print $1}')"
echo "Loaded modules:"
module list

conda activate ds_infer

