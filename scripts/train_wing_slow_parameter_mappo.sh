#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="/ws/Mappo_sim/venv_light_mappo"
CONFIG="${ROOT_DIR}/artifacts/gain_sweep_slow_param_20260626_181120/configs/slow_parameter_training_config.yaml"
SCENARIO="straight_transport"
STEPS="20000"
SEEDS="0,1,2"
EVAL_EPISODES="20"
RUN_ID="slow_parameter_mappo_straight_20k"
ARTIFACTS_DIR="${ROOT_DIR}/artifacts/gain_sweep_slow_param_20260626_181120/training"
EPISODE_LENGTH="160"
ROLLOUT_THREADS="1"
SATURATION_STOP="0.10"

usage() {
  cat <<'USAGE'
Usage: scripts/train_wing_slow_parameter_mappo.sh [options]
  --config PATH          Slow parameter training config
  --steps N              Env steps per seed, default 20000
  --seeds CSV            Seeds, default 0,1,2
  --scenario NAME        Training/eval scenario, default straight_transport
  --eval-episodes N      Eval episodes, default 20
  --run-id ID            Experiment suffix
  --artifacts-dir DIR    Output dir
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --scenario) SCENARIO="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --eval-episodes) EVAL_EPISODES="$2"; shift 2 ;;
    --run-id) RUN_ID="$2"; shift 2 ;;
    --artifacts-dir) ARTIFACTS_DIR="$2"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -f "${VENV}/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${VENV}/bin/activate"
fi
cd "${ROOT_DIR}"
mkdir -p "${ARTIFACTS_DIR}"
exec > >(tee -a "${ARTIFACTS_DIR}/orchestrator.log") 2>&1

export WING_CONFIG_PATH="${CONFIG}"
export WING_SCENARIO="${SCENARIO}"

echo "[slow-parameter] root=${ROOT_DIR}"
echo "[slow-parameter] config=${CONFIG}"
echo "[slow-parameter] artifacts=${ARTIFACTS_DIR}"
echo "[slow-parameter] scenario=${SCENARIO} steps=${STEPS} seeds=${SEEDS} run_id=${RUN_ID}"
python --version | tee "${ARTIFACTS_DIR}/python_version.txt"
pip --version | tee "${ARTIFACTS_DIR}/pip_version.txt"
git rev-parse HEAD > "${ARTIFACTS_DIR}/git_commit.txt" || true
git branch --show-current > "${ARTIFACTS_DIR}/git_branch.txt" || true
git status --short > "${ARTIFACTS_DIR}/git_status.txt" || true
python train/train.py --help > "${ARTIFACTS_DIR}/train_help.txt" 2>&1 || true
python - <<'VERSIONPY' > "${ARTIFACTS_DIR}/package_versions.txt"
import importlib
for name in ['torch', 'numpy', 'gym', 'yaml', 'tensorboardX']:
    try:
        mod = importlib.import_module(name)
        print(f'{name}={getattr(mod, "__version__", "unknown")}')
    except Exception as exc:
        print(f'{name}=IMPORT_ERROR:{exc}')
VERSIONPY

summary_csv="${ARTIFACTS_DIR}/training_summary.csv"
echo "seed,train_status,straight_eval_status,stress_eval_status,env_steps,experiment_name,run_dir,model_dir,checkpoint_actor,checkpoint_critic,straight_saturation,notes" > "${summary_csv}"
IFS=',' read -r -a SEED_ARRAY <<< "${SEEDS}"

for seed_raw in "${SEED_ARRAY[@]}"; do
  seed="$(echo "${seed_raw}" | xargs)"
  [[ -z "${seed}" ]] && continue
  exp="wing_straight_${RUN_ID}_${STEPS}_seed${seed}"
  train_dir="${ARTIFACTS_DIR}/train_seed_${seed}"
  eval_dir="${ARTIFACTS_DIR}/eval_seed_${seed}"
  mkdir -p "${train_dir}" "${eval_dir}"
  echo "[slow-parameter] === seed ${seed} experiment ${exp} ==="

  cmd=(python train/train.py
    --algorithm_name mappo
    --env_name wing_three_agv
    --scenario_name wing_three_agv_parameter_slow
    --experiment_name "${exp}"
    --num_agents 3
    --num_env_steps "${STEPS}"
    --episode_length "${EPISODE_LENGTH}"
    --n_rollout_threads "${ROLLOUT_THREADS}"
    --n_eval_rollout_threads 1
    --seed "${seed}"
    --hidden_size 64
    --layer_N 1
    --ppo_epoch 5
    --num_mini_batch 1
    --log_interval 5
    --save_interval 25
  )
  printf '%q ' "${cmd[@]}" > "${train_dir}/exact_train_command.sh"; printf '\n' >> "${train_dir}/exact_train_command.sh"; chmod +x "${train_dir}/exact_train_command.sh"
  train_status="failed"; notes=""; straight_saturation="nan"
  if "${cmd[@]}" > "${train_dir}/train_stdout_stderr.log" 2>&1; then train_status="success"; else notes="train_command_failed"; fi

  exp_dir="${ROOT_DIR}/results/wing_three_agv/wing_three_agv_parameter_slow/mappo/${exp}"
  run_dir=""
  if [[ -d "${exp_dir}" ]]; then run_dir="$(find "${exp_dir}" -maxdepth 1 -type d -name 'run*' | sort -V | tail -n 1)"; fi
  model_dir="${run_dir}/models"; actor="${model_dir}/actor.pt"; critic="${model_dir}/critic.pt"
  straight_eval_status="skipped"; stress_eval_status="skipped"
  if [[ "${train_status}" == "success" && -f "${actor}" && -f "${critic}" ]]; then
    eval_cmd=(python scripts/eval_wing_policy.py --config "${CONFIG}" --model_dir "${model_dir}" --scenario straight_transport --episodes "${EVAL_EPISODES}" --seed "${seed}" --deterministic --output-dir "${eval_dir}/straight_transport")
    printf '%q ' "${eval_cmd[@]}" > "${eval_dir}/exact_eval_straight_command.sh"; printf '\n' >> "${eval_dir}/exact_eval_straight_command.sh"; chmod +x "${eval_dir}/exact_eval_straight_command.sh"
    if "${eval_cmd[@]}" > "${eval_dir}/eval_straight_stdout_stderr.log" 2>&1; then straight_eval_status="success"; else straight_eval_status="failed"; notes="${notes};straight_eval_failed"; fi
    if [[ -f "${eval_dir}/straight_transport/eval_summary.json" ]]; then
      straight_saturation="$(python - <<PYJSON
import json
print(json.load(open('${eval_dir}/straight_transport/eval_summary.json')).get('parameter_saturation_ratio', 'nan'))
PYJSON
)"
    fi
    mkdir -p "${eval_dir}/stress"; stress_eval_status="success"
    for stress in force_imbalance_stress_mild force_imbalance_stress_medium; do
      stress_cmd=(python scripts/eval_wing_policy.py --config "${CONFIG}" --model_dir "${model_dir}" --scenario "${stress}" --episodes "${EVAL_EPISODES}" --seed "${seed}" --deterministic --output-dir "${eval_dir}/stress/${stress}")
      if ! "${stress_cmd[@]}" > "${eval_dir}/stress/${stress}_stdout_stderr.log" 2>&1; then stress_eval_status="failed"; notes="${notes};${stress}_eval_failed"; fi
    done
  else
    notes="${notes};missing_checkpoint"
  fi
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "${seed}" "${train_status}" "${straight_eval_status}" "${stress_eval_status}" "${STEPS}" "${exp}" "${run_dir}" "${model_dir}" "${actor}" "${critic}" "${straight_saturation}" "${notes}" >> "${summary_csv}"
  if [[ "${seed}" == "0" ]]; then
    python - <<PYCHECK
import math, sys
sat = float('${straight_saturation}') if '${straight_saturation}' != 'nan' else 1.0
sys.exit(0 if sat <= float('${SATURATION_STOP}') and '${train_status}' == 'success' else 1)
PYCHECK
    if [[ $? -ne 0 ]]; then
      echo "[slow-parameter] seed0 failed saturation/crash gate; stopping remaining seeds"
      break
    fi
  fi
done

echo "[slow-parameter] wrote ${ARTIFACTS_DIR}"
