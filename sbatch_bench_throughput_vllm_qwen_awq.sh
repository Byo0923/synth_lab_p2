#!/bin/bash

#SBATCH --job-name=bench_throughput_vllm_qwen_awq           # ジョブ名
#SBATCH --partition=P05                                     # パーティション
#SBATCH --nodelist=osk-gpu64                                # 指定ノード
#SBATCH --nodes=1                                           # ノード数
#SBATCH --ntasks=1                                          # MPI 等で使うタスク数（単一プロセスなら1）
#SBATCH --cpus-per-task=128                                  # 各タスクあたりの CPU スレッド数
#SBATCH --gpus-per-node=8                                   # ノードあたりの GPU 数 (#SBATCH --gres=gpu:1 と同義)
#SBATCH --mem=1024G                                          # ノード全体のメモリ（必要に応じて調整）
#SBATCH --time=24:00:00                                     # 最大実行時間
#SBATCH --output=%x_%j.log                                  # 出力ログ（%x=ジョブ名, %j=ジョブID）

# === モジュール初期化とロード ===
module purge

# module load miniconda/24.7.1-py312
module load cuda/12.4
module load cudnn/9.6.0
module load nccl/2.20.5

# === 状態確認 ===
echo "✅ Environment setup complete"
echo "Conda env: $(conda info --envs | grep '*' | awk '{print $1}')"
echo "Loaded modules:"
module list

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Conda 環境のアクティベート
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# conda activate を使う前にフックを読み込む
# 1) which conda で場所を掴み、そこから etc/profile.d/conda.sh を source
CONDA_BIN=$(which conda)
if [ -z "$CONDA_BIN" ]; then
  echo "❌ conda コマンドが見つかりません. モジュールのロードを確認してください."
  exit 1
fi
CONDA_BASE=$(dirname $(dirname "$CONDA_BIN"))
source "$CONDA_BASE/etc/profile.d/conda.sh"
echo "✅ Sourced conda.sh from $CONDA_BASE"

conda activate vllm-r1
echo "✅ Sourced activate vllm-r1"


export CUDA_HOME=/home/appli/cuda/12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export BITSANDBYTES_CUDA_HOME="$CUDA_HOME"
export BITSANDBYTES_CUDA_VERSION=124
export HF_HUB_ENABLE_HF_TRANSFER=1
export VLLM_CPU_OFFLOAD=0
export CUDA_LAUNCH_BLOCKING=1


# === 実行コマンド ===
echo "▶︎ Starting inference script at $(date)"
python bench_throughput_vllm_qwen_awq.py \
  --tp 4 \
  --pp 2 \
  --log-file bench_mem.csv \
  --log-interval 2 \
  --max-len 16384 \
  --util 0.95 \
  --num-prompts 64 \
  --max-gen 512
echo "▶︎ Finished at $(date)"
