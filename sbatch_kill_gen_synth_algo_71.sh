#!/usr/bin/env bash
#SBATCH --job-name=Con_gen_synth_DS-P_V2-671B_N71     # ジョブ名
#SBATCH --partition=P07                               # パーティション
#SBATCH --nodelist=osk-gpu71                          # 指定ノード
#SBATCH --nodes=1                                     # ノード数
#SBATCH --ntasks=1                                    # 単一プロセスなら1
#SBATCH --cpus-per-task=2                             # 各タスクあたりの CPU スレッド数
#SBATCH --gpus-per-node=0                             # Slurm 管理上は --gres=gpu:1 と同義
#SBATCH --mem=4G                                      # ノード全体のメモリ
#SBATCH --time=72:00:00                               # 最大実行時間
#SBATCH --output=%x_%j.log                            # 出力ログ

echo " Start "

set -euo pipefail
trap 'echo " Finish "' EXIT

#─── ユーザー設定 ───────────────────────────────────────────
PARTITION="P07"
USER_TARGET="kan.hatakeyama"
SLEEP_INTERVAL=60
SCANCEL_SH="/home/Competition2025/P07/shareP07/scripts/scancel.sh"
SBATCH_SCRIPT="/home/Competition2025/P07/shareP07/K_Nishizawa/synth_lab/sbatch_gen_synth_data_qwen3_32b_from_DeepMath_71_4.sh"
RUN_FLAG="/home/Competition2025/P07/shareP07/share_gen_synth-data_flag/node_71"
#──────────────────────────────────────────────────────────

launched_job=""

while true; do
  # ── 1) USER_TARGET の全ジョブをキャンセル ───────────────────────
  mapfile -t all_jobs < <(squeue -h -p "$PARTITION" -u "$USER_TARGET" -o "%A")
  if (( ${#all_jobs[@]} )); then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Cancelling all jobs for $USER_TARGET: ${all_jobs[*]}"
    for jid in "${all_jobs[@]}"; do
      echo " → cancelling $jid"
      "$SCANCEL_SH" "$jid"
      sleep 15
    done
  fi

  sleep "$SLEEP_INTERVAL"
done
