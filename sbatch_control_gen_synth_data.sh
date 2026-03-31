#!/usr/bin/env bash
#SBATCH --job-name=job_manager_hle                    # ジョブ名
#SBATCH --partition=P05                               # パーティション
#SBATCH --nodelist=osk-gpu59                          # CPUノードで実行（管理のみ）
#SBATCH --nodes=1                                     # ノード数
#SBATCH --ntasks=1                                    # 単一プロセス
#SBATCH --cpus-per-task=2                             # 管理タスク用CPU
#SBATCH --gpus-per-node=0                             # GPU不要（管理のみ）
#SBATCH --mem=4G                                      # メモリ
#SBATCH --time=72:00:00                               # 最大実行時間
#SBATCH --output=job_manager_%j.log                   # 出力ログ

echo "=================================================================================="
echo "HLE Job Manager Started"
echo "Time: $(date)"
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "=================================================================================="

set -uo pipefail
trap 'cleanup' EXIT

#─── ユーザー設定 ───────────────────────────────────────────
PARTITION="P05"
USER_TARGET="kan.hatakeyama"

# タイミング設定
SLEEP_INTERVAL=5                    # メインループの間隔（5秒）
USER_CANCEL_INTERVAL=5              # USER_TARGETジョブキャンセル間隔（5秒）
NODE_CHECK_INTERVAL=300             # ノード処理間隔（5分 = 300秒）
STATUS_DISPLAY_INTERVAL=900         # ステータス表示間隔（15分 = 900秒）

SCANCEL_SH="/home/Competition2025/P05/shareP05/scripts/scancel.sh"

# 監視対象ノードリスト
NODE_RANGE=(58 59 60 61 62 63 64 65)

# フラグディレクトリ
FLAG_BASE_DIR="/home/Competition2025/P05/shareP05/workspace/share_gen_synth-data_flag"

# 各ノード用の設定
declare -A NODE_FLAGS
declare -A NODE_SCRIPTS
declare -A NODE_JOBS

# ノードごとの設定初期化
for node in "${NODE_RANGE[@]}"; do
    NODE_FLAGS[$node]="${FLAG_BASE_DIR}/node_${node}"
    NODE_SCRIPTS[$node]="/home/Competition2025/P05/shareP05/workspace/knishizawa/synth_lab_p2/run_hle_gpu${node}.sh"
    NODE_JOBS[$node]=""
done

# ログディレクトリ
LOG_DIR="/home/Competition2025/P05/shareP05/workspace/knishizawa/synth_lab_p2/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/manager_$(date '+%Y%m%d_%H%M%S').log"

# HLE生成スクリプト
HLE_GENERATOR_SCRIPT="/home/Competition2025/P05/shareP05/workspace/knishizawa/synth_lab_p2/hle_generator_vllm.py"

# 追加モジュール（新規追加）
HLE_PARSER_MODULE="/home/Competition2025/P05/shareP05/workspace/knishizawa/synth_lab_p2/hle_parser.py"
HLE_TASK_MODULE="/home/Competition2025/P05/shareP05/workspace/knishizawa/synth_lab_p2/hle_task.py"
PROMPT_GENERATOR_MODULE="/home/Competition2025/P05/shareP05/workspace/knishizawa/synth_lab_p2/prompt_generator.py"

# Python環境の設定
CONDA_ENV_NAME="vllm-r1"

# タイマー変数
LAST_USER_CANCEL=0
LAST_NODE_CHECK=0
LAST_STATUS_DISPLAY=0
#──────────────────────────────────────────────────────────

# ログ関数
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

# クリーンアップ関数
cleanup() {
    log "Job manager stopping..."
    echo "Active jobs at shutdown:" | tee -a "$LOG_FILE"
    for node in "${NODE_RANGE[@]}"; do
        if [[ -n "${NODE_JOBS[$node]}" ]]; then
            echo "  Node $node: Job ${NODE_JOBS[$node]}" | tee -a "$LOG_FILE"
        fi
    done
    echo "Job manager terminated at $(date)" | tee -a "$LOG_FILE"
}

# フラグファイルの確認（読み込みのみ）
check_flags() {
    local missing_flags=0
    
    for node in "${NODE_RANGE[@]}"; do
        if [[ ! -f "${NODE_FLAGS[$node]}" ]]; then
            log "Warning: Flag file not found for node $node at ${NODE_FLAGS[$node]}"
            ((missing_flags++))
        else
            local flag=$(<"${NODE_FLAGS[$node]}")
            if [[ "$flag" == "1" ]]; then
                log "Node $node: enabled (flag=1)"
            elif [[ "$flag" == "0" ]]; then
                log "Node $node: disabled (flag=0)"
            else
                log "Node $node: unknown flag value: $flag"
            fi
        fi
    done
    
    if [[ $missing_flags -gt 0 ]]; then
        log "Warning: $missing_flags flag file(s) not found. These nodes will be treated as disabled."
    fi
}

# SBATCHスクリプトを生成
create_sbatch_script() {
    local node=$1
    local script_path="${NODE_SCRIPTS[$node]}"
    
    # 変数を展開しながらスクリプトを生成
    cat > "$script_path" << EOF
#!/bin/bash
#SBATCH --job-name=auto_gen_gpu${node}
#SBATCH --partition=${PARTITION}
#SBATCH --nodelist=osk-gpu${node}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=8
#SBATCH --mem=1024G
#SBATCH --time=24:00:00
#SBATCH --output=${LOG_DIR}/hle_gpu${node}_%j.log

echo "=================================================================================="
echo "HLE Generation Job on GPU${node}"
echo "Job ID: \$SLURM_JOB_ID"
echo "Start Time: \$(date)"
echo "=================================================================================="

# エラーハンドリング
set -eo pipefail

# モジュールロード
echo "Loading modules..."
module purge
module load cuda/12.4
module load cudnn/9.6.0
module load nccl/2.20.5

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 環境変数の設定（最適化版）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
export CUDA_HOME=/home/appli/cuda/12.4
export PATH=\$CUDA_HOME/bin:\$PATH
export LD_LIBRARY_PATH=\$CUDA_HOME/lib64:\$LD_LIBRARY_PATH

# vLLM最適化設定
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_V1=0
export VLLM_WORKER_MULTIPROC_METHOD=fork
export VLLM_CPU_OFFLOAD_GB=0
export VLLM_CPU_KVCACHE_SPACE=0

# PyTorch/CUDA最適化
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:512,garbage_collection_threshold:0.8"
export CUDA_LAUNCH_BLOCKING=1
export PYTORCH_DISABLE_DYNAMO=1
export CUDA_MODULE_LOADING=LAZY
export PYTORCH_NO_CUDA_MEMORY_CACHING=1

# トランスフォーマー最適化
export TRANSFORMERS_NO_ACCELERATE=1
export TRANSFORMERS_NO_TORCHVISION=1
export TRANSFORMERS_NO_TF=1
export TRANSFORMERS_NO_FLAX=1
export ACCELERATE_DISABLE_RICH=1

# システム最適化
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MALLOC_ARENA_MAX=2

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Conda 環境のアクティベート
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
echo "Setting up Conda environment..."

# conda activate を使う前にフックを読み込む
CONDA_BIN=\$(which conda)
if [ -z "\$CONDA_BIN" ]; then
  echo "❌ conda コマンドが見つかりません. モジュールのロードを確認してください."
  exit 1
fi
CONDA_BASE=\$(dirname \$(dirname "\$CONDA_BIN"))
echo "Found conda at: \$CONDA_BIN"
echo "Conda base: \$CONDA_BASE"

source "\$CONDA_BASE/etc/profile.d/conda.sh"

# Conda環境をアクティベート
echo "Activating conda environment: ${CONDA_ENV_NAME}"
conda activate ${CONDA_ENV_NAME}

# アクティベート確認
if [[ "\$CONDA_DEFAULT_ENV" != "${CONDA_ENV_NAME}" ]]; then
    echo "Error: Failed to activate conda environment ${CONDA_ENV_NAME}"
    echo "Current environment: \$CONDA_DEFAULT_ENV"
    echo "Available environments:"
    conda env list
    exit 1
fi

echo "✅ Successfully activated conda environment: \$CONDA_DEFAULT_ENV"
echo "Conda prefix: \$CONDA_PREFIX"

# GPU確認
echo "Checking GPU availability..."
nvidia-smi --list-gpus || {
    echo "Error: No GPUs found"
    exit 1
}

# Python環境の確認
echo "Python environment check:"
echo "Python path: \$(which python)"
echo "Python version: \$(python --version)"
echo "Conda environment: \$CONDA_DEFAULT_ENV"

# 必要なパッケージの確認
echo "Checking required packages..."
python -c "import transformers; print(f'✅ transformers version: {transformers.__version__}')" || {
    echo "❌ Error: transformers not found in environment"
    exit 1
}
python -c "import torch; print(f'✅ torch version: {torch.__version__}')" || {
    echo "❌ Error: torch not found in environment"
    exit 1
}
python -c "import vllm; print(f'✅ vllm version: {vllm.__version__}')" || {
    echo "❌ Error: vllm not found in environment"
    exit 1
}

# 出力ディレクトリの作成
OUTPUT_DIR="/home/Competition2025/P05/shareP05/workspace/synthetic_data/generated_qwen_235b_original/gpu${node}"
mkdir -p "\$OUTPUT_DIR"

# 必要なモジュールの存在確認
echo "Checking required Python modules..."
if [[ ! -f "${PROMPT_GENERATOR_MODULE}" ]]; then
    echo "⚠️  Warning: prompt_generator.py not found at ${PROMPT_GENERATOR_MODULE}"
    echo "The HLE generator script may fail if it depends on this module"
fi

if [[ ! -f "${HLE_PARSER_MODULE}" ]]; then
    echo "⚠️  Warning: hle_parser.py not found at ${HLE_PARSER_MODULE}"
    echo "The HLE generator script may fail if it depends on this module"
fi

if [[ ! -f "${HLE_TASK_MODULE}" ]]; then
    echo "⚠️  Warning: hle_task.py not found at ${HLE_TASK_MODULE}"
    echo "The HLE generator script may fail if it depends on this module"
fi

# 作業ディレクトリに移動（モジュールのインポートのため）
cd /home/Competition2025/P05/shareP05/workspace/knishizawa/synth_lab_p2

# 実行
echo "==================================================================================="
echo "Starting HLE generator..."
echo "Script: ${HLE_GENERATOR_SCRIPT}"
echo "Output directory: \$OUTPUT_DIR"
echo "Working directory: \$(pwd)"
echo "==================================================================================="

# Pythonスクリプトの実行（エラーハンドリング付き）
if [[ -f "${HLE_GENERATOR_SCRIPT}" ]]; then
    # Conda環境のPythonを使用
    python "${HLE_GENERATOR_SCRIPT}" \\
        --model "Qwen/Qwen3-235B-A22B-Thinking-2507" \\
        --tp 8 \\
        --max-model-len 262144 \\
        --gpu-memory-utilization 0.90 \\
        --quantization fp8 \\
        --kv-cache-dtype fp8 \\
        --output-dir "\$OUTPUT_DIR" \\
        --num-problems 1000 \\
        --batch-size 4 \\
        --max-tokens 65536 \\
        --temperature 0.5 \\
        --top-p 0.95 \\
        --max-retries 2 \\
        2>&1 | tee "\${OUTPUT_DIR}/generation_log_\$(date +%Y%m%d_%H%M%S).txt"
    
    EXIT_CODE=\${PIPESTATUS[0]}
else
    echo "❌ Error: HLE generator script not found at ${HLE_GENERATOR_SCRIPT}"
    EXIT_CODE=1
fi

echo "=================================================================================="
echo "Job completed with exit code: \$EXIT_CODE"
echo "End Time: \$(date)"
echo "=================================================================================="

# 成功時に簡単な統計を表示
if [[ \$EXIT_CODE -eq 0 ]]; then
    echo "✅ Job completed successfully!"
    echo "Checking output files..."
    if [[ -d "\$OUTPUT_DIR" ]]; then
        echo "Generated files:"
        ls -lh "\$OUTPUT_DIR"/*.jsonl 2>/dev/null || echo "No JSONL files found"
        
        # 生成された問題数をカウント
        TOTAL_PROBLEMS=\$(cat "\$OUTPUT_DIR"/*.jsonl 2>/dev/null | wc -l || echo 0)
        echo "Total problems generated: \$TOTAL_PROBLEMS"
        
        # サマリーファイルの確認
        if ls "\$OUTPUT_DIR"/summary_*.json 1> /dev/null 2>&1; then
            echo "Summary files:"
            ls -lh "\$OUTPUT_DIR"/summary_*.json
        fi
    fi
else
    echo "❌ Job failed with exit code: \$EXIT_CODE"
fi

exit \$EXIT_CODE
EOF
    
    chmod +x "$script_path"
    log "Created SBATCH script for node $node at $script_path"
}

# ノード状態チェック
check_node_status() {
    local node=$1
    
    # フラグチェック（ファイルが存在しない場合はdisabledとして扱う）
    if [[ ! -f "${NODE_FLAGS[$node]}" ]]; then
        echo "disabled"
        return
    fi
    
    # フラグファイルの内容を読み込み
    local flag=$(<"${NODE_FLAGS[$node]}")
    if [[ "$flag" == "0" ]]; then
        echo "disabled"
        return
    fi
    
    # ノードのジョブ状況
    local jobs_on_node=$(squeue -h -w "osk-gpu${node}" -o "%A" 2>/dev/null | wc -l)
    if [[ $jobs_on_node -gt 0 ]]; then
        echo "busy"
    else
        echo "available"
    fi
}

# USER_TARGETのジョブをキャンセル（ログなし）
cancel_user_jobs() {
    mapfile -t target_jobs < <(squeue -h -p "$PARTITION" -u "$USER_TARGET" -o "%A" 2>/dev/null)
    if (( ${#target_jobs[@]} > 0 )); then
        for jid in "${target_jobs[@]}"; do
            if [[ -x "$SCANCEL_SH" ]]; then
                "$SCANCEL_SH" "$jid" 2>/dev/null
            else
                scancel "$jid" 2>/dev/null
            fi
        done
    fi
}

# # ノード処理
# process_nodes() {
#     local active_count=0
#     local status_changed=false
    
#     for node in "${NODE_RANGE[@]}"; do
#         status=$(check_node_status "$node")
        
#         case "$status" in
#             "disabled")
#                 if [[ -n "${NODE_JOBS[$node]}" ]]; then
#                     log "Node $node disabled, cancelling job ${NODE_JOBS[$node]}"
#                     scancel "${NODE_JOBS[$node]}" 2>/dev/null
#                     NODE_JOBS[$node]=""
#                     status_changed=true
#                 fi
#                 ;;
                
#             "available")
#                 # 既存ジョブの確認
#                 if [[ -n "${NODE_JOBS[$node]}" ]]; then
#                     job_status=$(squeue -h -j "${NODE_JOBS[$node]}" -o "%T" 2>/dev/null)
#                     if [[ -n "$job_status" ]]; then
#                         ((active_count++))
#                         continue  # まだ実行中
#                     else
#                         log "Job ${NODE_JOBS[$node]} on node $node completed"
#                         NODE_JOBS[$node]=""
#                         status_changed=true
#                     fi
#                 fi
                
#                 # 新規投入
#                 if [[ -z "${NODE_JOBS[$node]}" ]]; then
#                     create_sbatch_script "$node"
#                     output=$(sbatch "${NODE_SCRIPTS[$node]}" 2>&1)
#                     if [[ $? -eq 0 ]]; then
#                         job_id=$(echo "$output" | awk '{print $4}')
#                         if [[ "$job_id" =~ ^[0-9]+$ ]]; then
#                             NODE_JOBS[$node]="$job_id"
#                             log "Submitted job $job_id to node $node"
#                             status_changed=true
#                             ((active_count++))
#                         fi
#                     else
#                         log "Failed to submit to node $node: $output"
#                     fi
#                 fi
#                 ;;
                
#             "busy")
#                 if [[ -n "${NODE_JOBS[$node]}" ]]; then
#                     job_status=$(squeue -h -j "${NODE_JOBS[$node]}" -o "%T" 2>/dev/null)
#                     if [[ -z "$job_status" ]]; then
#                         NODE_JOBS[$node]=""
#                         status_changed=true
#                     else
#                         ((active_count++))
#                     fi
#                 fi
#                 ;;
#         esac
#     done
    
#     return $active_count
# }

# ステータス表示
display_status() {
    echo "──────────────────────────────" | tee -a "$LOG_FILE"
    echo "Status at $(date '+%Y-%m-%d %H:%M:%S'):" | tee -a "$LOG_FILE"
    
    local active_count=0
    for node in "${NODE_RANGE[@]}"; do
        status=$(check_node_status "$node")
        job_info=""
        if [[ -n "${NODE_JOBS[$node]}" ]]; then
            job_info=" (Job: ${NODE_JOBS[$node]})"
            ((active_count++))
        fi
        printf "  GPU%-3s: %-10s%s\n" "$node" "$status" "$job_info" | tee -a "$LOG_FILE"
    done
    
    echo "  Active jobs: $active_count/${#NODE_RANGE[@]}" | tee -a "$LOG_FILE"
    echo "──────────────────────────────" | tee -a "$LOG_FILE"
}

# 環境チェック
log "Checking environment..."

# フラグディレクトリの確認（作成はしない）
if [[ ! -d "$FLAG_BASE_DIR" ]]; then
    log "ERROR: Flag directory not found at $FLAG_BASE_DIR"
    log "Please ensure the flag directory exists and contains flag files"
    exit 1
fi

if [[ ! -f "$HLE_GENERATOR_SCRIPT" ]]; then
    log "WARNING: HLE generator script not found at $HLE_GENERATOR_SCRIPT"
    log "Please ensure the script exists before jobs are submitted"
fi

# モジュールの確認
if [[ ! -f "$PROMPT_GENERATOR_MODULE" ]]; then
    log "WARNING: prompt_generator.py not found"
fi
if [[ ! -f "$HLE_PARSER_MODULE" ]]; then
    log "WARNING: hle_parser.py not found"
fi
if [[ ! -f "$HLE_TASK_MODULE" ]]; then
    log "WARNING: hle_task.py not found"
fi

# メイン処理
log "Starting job manager for nodes: ${NODE_RANGE[*]}"
log "Configuration:"
log "  Flag directory: ${FLAG_BASE_DIR}"
log "  Log directory: ${LOG_DIR}"
log "  HLE generator: ${HLE_GENERATOR_SCRIPT}"
log "  Conda environment: ${CONDA_ENV_NAME}"
log "  User cancel interval: ${USER_CANCEL_INTERVAL}s"
log "  Node check interval: ${NODE_CHECK_INTERVAL}s"
log "  Status display interval: ${STATUS_DISPLAY_INTERVAL}s"

# フラグファイルの確認（読み込みのみ）
log "Checking flag files..."
check_flags

# 初回実行
cancel_user_jobs
process_nodes
display_status

# メインループ
while true; do
    CURRENT_TIME=$SECONDS
    
    # 1. USER_TARGETのジョブキャンセル（5秒ごと、ログなし）
    if (( CURRENT_TIME - LAST_USER_CANCEL >= USER_CANCEL_INTERVAL )); then
        cancel_user_jobs
        LAST_USER_CANCEL=$CURRENT_TIME
    fi
    
    # 2. ノード処理（5分ごと）
    if (( CURRENT_TIME - LAST_NODE_CHECK >= NODE_CHECK_INTERVAL )); then
        process_nodes
        LAST_NODE_CHECK=$CURRENT_TIME
    fi
    
    # 3. ステータス表示（15分ごと）
    if (( CURRENT_TIME - LAST_STATUS_DISPLAY >= STATUS_DISPLAY_INTERVAL )); then
        display_status
        LAST_STATUS_DISPLAY=$CURRENT_TIME
    fi
    
    sleep $SLEEP_INTERVAL
done