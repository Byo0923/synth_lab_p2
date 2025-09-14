#!/bin/bash
#SBATCH --job-name=hle_gen_awq                              # ジョブ名（短縮）
#SBATCH --partition=P05                                     # パーティション
#SBATCH --nodelist=osk-gpu60                                # 指定ノード（変数展開されない）
#SBATCH --nodes=1                                           # ノード数
#SBATCH --ntasks=1                                          # MPI 等で使うタスク数
#SBATCH --cpus-per-task=128                                 # 各タスクあたりの CPU スレッド数
#SBATCH --gpus-per-node=8                                   # ノードあたりの GPU 数
#SBATCH --mem=1024G                                         # ノード全体のメモリ
#SBATCH --time=24:00:00                                     # 最大実行時間
#SBATCH --output=hle_gen_%j_node%a.log                     # 出力ログ

# === SBATCHディレクティブは変数展開されないため、実行時チェック ===
echo "🔍 Job Information:"
echo "   Job ID: $SLURM_JOB_ID"
echo "   Target Node: ${NODE_NAME}"
echo "   Actual Node: $SLURMD_NODENAME"

# ノードチェック
if [ "$SLURMD_NODENAME" != "${NODE_NAME}" ]; then
    echo "⚠️  Warning: Running on different node than requested"
    echo "   Requested: ${NODE_NAME}"
    echo "   Actual: $SLURMD_NODENAME"
fi

# === モジュール初期化とロード ===
module purge
module load cuda/12.4
module load cudnn/9.6.0
module load nccl/2.20.5

echo "✅ Environment setup complete"
echo "Loaded modules:"
module list

# === Conda環境のアクティベート ===
CONDA_BIN=$(which conda)
if [ -z "$CONDA_BIN" ]; then
  echo "❌ conda コマンドが見つかりません"
  exit 1
fi
CONDA_BASE=$(dirname $(dirname "$CONDA_BIN"))
source "$CONDA_BASE/etc/profile.d/conda.sh"
echo "✅ Sourced conda.sh from $CONDA_BASE"

conda activate vllm-r1
echo "✅ Activated vllm-r1"

# === 環境変数設定 ===
export CUDA_HOME=/home/appli/cuda/12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export CUDA_LAUNCH_BLOCKING=1

# メモリエラー対策
export TRANSFORMERS_NO_ACCELERATE=1
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:512,garbage_collection_threshold:0.8"

# === 実行コマンド ===
echo "▶︎ Starting HLE generator on node ${NODE_NAME} at $(date)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ノード番号をプレフィックスに含める
python hle_generator_vllm.py \
    --model "QuantTrio/Qwen3-235B-A22B-Thinking-2507-AWQ" \
    --quantization none \
    --num-problems 100 \
    --output-dir "outputs/node${NODE_NUM}" \
    --batch-size  2\
    --temperature 0.5 \
    --timeout-minutes 15 \
    --max-retries 2

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "▶︎ Finished at $(date)"