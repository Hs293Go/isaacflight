#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
PYTHON="${REPO_ROOT}/.venv/bin/python"
OUTPUT_ROOT="${REPO_ROOT}/train_out"
SEEDS=(17 29 43)

cd "${SCRIPT_DIR}"
for seed in "${SEEDS[@]}"; do
    run_dir="${OUTPUT_ROOT}/dj_ude_gated_ppo_validation_seed${seed}"
    echo "[$(date --iso-8601=seconds)] training causal-UDE seed ${seed}"
    env -u PYTHONPATH MPLCONFIGDIR=/tmp/matplotlib "${PYTHON}" -u \
        -m geometric_ppo.train_disturbance \
        --disturbance-source ude \
        --output "${run_dir}" \
        --timesteps 600000 \
        --n-envs 8 \
        --seed "${seed}" \
        --episode-seconds 50 \
        --uncertainty 0.10 \
        --disturbance-limit 0.2 \
        --measurement-noise-std 0.02 \
        --dropout-probability 0.02 \
        --filter-tau 0.15 \
        --rate-limit 1.0 \
        --max-compensation-fraction 0.5 \
        --ramp-seconds 1.0 \
        --ude-gain 0.5 \
        --sensor-delay-seconds 0.04 \
        --payload-velocity-noise-std 0.01 \
        --angular-rate-noise-std 0.005 \
        --cable-rate-noise-std 0.005 \
        --length-rate-noise-std 0.005 \
        --n-steps 2048 \
        --device cuda:0

    echo "[$(date --iso-8601=seconds)] evaluating causal-UDE seed ${seed}"
    env -u PYTHONPATH MPLCONFIGDIR=/tmp/matplotlib "${PYTHON}" -u \
        -m geometric_ppo.evaluate_disturbance \
        "${run_dir}/final_model.zip" \
        --disturbance-source ude \
        --episodes 50 \
        --seed 1000 \
        --episode-seconds 50 \
        --uncertainty 0.10 \
        --disturbance-limit 0.2 \
        --measurement-noise-std 0.02 \
        --dropout-probability 0.02 \
        --filter-tau 0.15 \
        --rate-limit 1.0 \
        --max-compensation-fraction 0.5 \
        --ramp-seconds 1.0 \
        --ude-gain 0.5 \
        --sensor-delay-seconds 0.04 \
        --payload-velocity-noise-std 0.01 \
        --angular-rate-noise-std 0.005 \
        --cable-rate-noise-std 0.005 \
        --length-rate-noise-std 0.005 \
        --output "${run_dir}/evaluation_50s_50episodes.json"
done

env -u PYTHONPATH "${PYTHON}" -u \
    -m geometric_ppo.summarize_disturbance \
    "${OUTPUT_ROOT}"/dj_ude_gated_ppo_validation_seed*/evaluation_50s_50episodes.json \
    --output "${OUTPUT_ROOT}/dj_ude_gated_ppo_validation_summary.md"
echo "[$(date --iso-8601=seconds)] causal-UDE d_j validation complete"
