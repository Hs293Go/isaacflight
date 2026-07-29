#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
PYTHON="${REPO_ROOT}/.venv/bin/python"
OUTPUT_ROOT="${REPO_ROOT}/train_out"
SEEDS=(17 29 43)

cd "${SCRIPT_DIR}"
for seed in "${SEEDS[@]}"; do
    run_dir="${OUTPUT_ROOT}/geometric_residual_ppo_safe_50s_seed${seed}"
    echo "[$(date --iso-8601=seconds)] training seed ${seed}"
    env -u PYTHONPATH MPLCONFIGDIR=/tmp/matplotlib "${PYTHON}" -u \
        -m geometric_ppo.train \
        --output "${run_dir}" \
        --timesteps 600000 \
        --n-envs 4 \
        --seed "${seed}" \
        --trajectory circle \
        --uncertainty 0.10 \
        --episode-seconds 50 \
        --linear-residual-limit 0.5 \
        --angular-residual-limit 0.5 \
        --action-filter-tau 0.10 \
        --reward-mode baseline_relative \
        --randomize-phase \
        --action-weight 0.05 \
        --action-rate-weight 0.10 \
        --gamma 0.9995 \
        --n-steps 2048 \
        --device cpu

    echo "[$(date --iso-8601=seconds)] evaluating seed ${seed}"
    env -u PYTHONPATH MPLCONFIGDIR=/tmp/matplotlib "${PYTHON}" -u \
        -m geometric_ppo.evaluate \
        "${run_dir}/final_model.zip" \
        --episodes 50 \
        --seed 1000 \
        --trajectory circle \
        --uncertainty 0.10 \
        --episode-seconds 50 \
        --linear-residual-limit 0.5 \
        --angular-residual-limit 0.5 \
        --action-filter-tau 0.10 \
        --randomize-phase \
        --output "${run_dir}/evaluation_50s_50episodes.json"

    env -u PYTHONPATH MPLCONFIGDIR=/tmp/matplotlib "${PYTHON}" -u \
        -m geometric_ppo.plot_results \
        --model "${run_dir}/final_model.zip" \
        --evaluation "${run_dir}/evaluation_50s_50episodes.json" \
        --tensorboard "${run_dir}/tensorboard" \
        --output "${run_dir}/plots" \
        --seed 1000 \
        --episode-seconds 50 \
        --trajectory circle \
        --uncertainty 0.10 \
        --linear-residual-limit 0.5 \
        --angular-residual-limit 0.5 \
        --action-filter-tau 0.10 \
        --randomize-phase
done

env -u PYTHONPATH MPLCONFIGDIR=/tmp/matplotlib "${PYTHON}" -u \
    -m geometric_ppo.summarize_results \
    "${OUTPUT_ROOT}"/geometric_residual_ppo_safe_50s_seed*/evaluation_50s_50episodes.json \
    --output "${OUTPUT_ROOT}/geometric_residual_ppo_safe_50s_summary.md"
echo "[$(date --iso-8601=seconds)] overnight experiment complete"
