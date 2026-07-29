#!/usr/bin/env bash
set -euo pipefail

# Follow-up to run_overnight.sh: all three safe-50s seeds FAILED with attitude
# error 158-660% worse than the geometric baseline (see
# train_out/geometric_residual_ppo_safe_50s_summary.md) even though position
# improved or was roughly flat. This reruns the same protocol with the
# linear/angular residual split in env.py's RewardWeights: attitude weight
# raised 1.0 -> 4.0, angular action/action-rate costs raised 4x over linear,
# and the angular residual authority cut 0.5 -> 0.15 rad/s^2. See
# TESTING_PLAN.md's "Attitude-weighted redesign" section for the fixed
# acceptance criteria (same as before).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
PYTHON="${REPO_ROOT}/.venv/bin/python"
OUTPUT_ROOT="${REPO_ROOT}/train_out"
SEEDS=(17 29 43)

cd "${SCRIPT_DIR}"
for seed in "${SEEDS[@]}"; do
    run_dir="${OUTPUT_ROOT}/geometric_residual_ppo_attitude_fix_seed${seed}"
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
        --angular-residual-limit 0.15 \
        --action-filter-tau 0.10 \
        --reward-mode baseline_relative \
        --randomize-phase \
        --attitude-weight 4.0 \
        --action-weight-linear 0.05 \
        --action-weight-angular 0.20 \
        --action-rate-weight-linear 0.10 \
        --action-rate-weight-angular 0.40 \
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
        --angular-residual-limit 0.15 \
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
        --angular-residual-limit 0.15 \
        --action-filter-tau 0.10 \
        --randomize-phase
done

env -u PYTHONPATH MPLCONFIGDIR=/tmp/matplotlib "${PYTHON}" -u \
    -m geometric_ppo.summarize_results \
    "${OUTPUT_ROOT}"/geometric_residual_ppo_attitude_fix_seed*/evaluation_50s_50episodes.json \
    --output "${OUTPUT_ROOT}/geometric_residual_ppo_attitude_fix_summary.md"
echo "[$(date --iso-8601=seconds)] attitude-fix experiment complete"
