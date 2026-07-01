#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="/ws/Mappo_sim/venv_light_mappo"
if [ -f "${VENV}/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "${VENV}/bin/activate"
fi
cd "${ROOT_DIR}"
export WING_CONFIG_PATH="${ROOT_DIR}/configs/wing_three_agv_real_aligned.yaml"
export WING_SCENARIO="straight_transport"
python train/train.py \
  --algorithm_name mappo \
  --env_name wing_three_agv \
  --scenario_name wing_three_agv_real_aligned \
  --experiment_name wing_three_agv_smoke \
  --num_agents 3 \
  --num_env_steps 2000 \
  --episode_length 200 \
  --n_rollout_threads 1 \
  --n_eval_rollout_threads 1 \
  --seed 0 \
  --hidden_size 64 \
  --layer_N 1 \
  --ppo_epoch 2 \
  --num_mini_batch 1 \
  --log_interval 1 \
  --save_interval 1 \
  --cuda
