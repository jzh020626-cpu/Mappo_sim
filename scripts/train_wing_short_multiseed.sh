#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="/ws/Mappo_sim/venv_light_mappo"
SCENARIO="straight_transport"
STEPS="20000"
SEEDS="0,1,2"
EVAL_EPISODES="20"
ARTIFACTS_DIR=""
EPISODE_LENGTH="160"
ROLLOUT_THREADS="1"

usage() {
  cat <<'USAGE'
Usage: scripts/train_wing_short_multiseed.sh [options]

Options:
  --scenario NAME       Scenario to train, default straight_transport
  --steps N             Env steps per seed, default 20000
  --seeds CSV           Comma-separated seeds, default 0,1,2
  --eval-episodes N     Deterministic eval episodes per seed, default 20
  --artifacts-dir DIR   Output artifact dir, default artifacts/wing_short_mappo_<timestamp>
  --episode-length N    Rollout episode length, default 160 for straight_transport
  --help                Show this help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scenario) SCENARIO="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --eval-episodes) EVAL_EPISODES="$2"; shift 2 ;;
    --artifacts-dir) ARTIFACTS_DIR="$2"; shift 2 ;;
    --episode-length) EPISODE_LENGTH="$2"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -f "${VENV}/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${VENV}/bin/activate"
fi
cd "${ROOT_DIR}"

if [[ -z "${ARTIFACTS_DIR}" ]]; then
  TS="$(date +%Y%m%d_%H%M%S)"
  ARTIFACTS_DIR="${ROOT_DIR}/artifacts/wing_short_mappo_${TS}"
fi
mkdir -p "${ARTIFACTS_DIR}"

exec > >(tee -a "${ARTIFACTS_DIR}/orchestrator.log") 2>&1

echo "[short-mappo] root=${ROOT_DIR}"
echo "[short-mappo] artifacts=${ARTIFACTS_DIR}"
echo "[short-mappo] scenario=${SCENARIO} steps=${STEPS} seeds=${SEEDS} eval_episodes=${EVAL_EPISODES} episode_length=${EPISODE_LENGTH}"

export WING_CONFIG_PATH="${ROOT_DIR}/configs/wing_three_agv_real_aligned.yaml"
export WING_SCENARIO="${SCENARIO}"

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
echo "seed,train_status,eval_status,env_steps,experiment_name,run_dir,model_dir,checkpoint_actor,checkpoint_critic,notes" > "${summary_csv}"
IFS=',' read -r -a SEED_ARRAY <<< "${SEEDS}"

step_label="${STEPS}"
if [[ "${STEPS}" =~ ^[0-9]+$ ]] && (( STEPS % 1000 == 0 )); then
  step_label="$((STEPS / 1000))k"
fi

for seed_raw in "${SEED_ARRAY[@]}"; do
  seed="$(echo "${seed_raw}" | xargs)"
  [[ -z "${seed}" ]] && continue
  exp="wing_straight_deadband_${step_label}_seed${seed}"
  train_dir="${ARTIFACTS_DIR}/train_seed_${seed}"
  eval_dir="${ARTIFACTS_DIR}/eval_seed_${seed}"
  mkdir -p "${train_dir}" "${eval_dir}"
  echo "[short-mappo] === seed ${seed} experiment ${exp} ==="

  cmd=(python train/train.py
    --algorithm_name mappo
    --env_name wing_three_agv
    --scenario_name wing_three_agv_real_aligned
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
  printf '%q ' "${cmd[@]}" > "${train_dir}/exact_train_command.sh"
  printf '\n' >> "${train_dir}/exact_train_command.sh"
  chmod +x "${train_dir}/exact_train_command.sh"

  train_status="failed"
  notes=""
  if "${cmd[@]}" > "${train_dir}/train_stdout_stderr.log" 2>&1; then
    train_status="success"
  else
    notes="train_command_failed"
  fi

  exp_dir="${ROOT_DIR}/results/wing_three_agv/wing_three_agv_real_aligned/mappo/${exp}"
  run_dir=""
  if [[ -d "${exp_dir}" ]]; then
    run_dir="$(find "${exp_dir}" -maxdepth 1 -type d -name 'run*' | sort -V | tail -n 1)"
  fi
  model_dir="${run_dir}/models"
  actor="${model_dir}/actor.pt"
  critic="${model_dir}/critic.pt"

  printf 'experiment_name=%s\nrun_dir=%s\nmodel_dir=%s\nactor=%s\ncritic=%s\ntrain_status=%s\n' \
    "${exp}" "${run_dir}" "${model_dir}" "${actor}" "${critic}" "${train_status}" > "${train_dir}/train_metadata.txt"

  eval_status="skipped"
  if [[ "${train_status}" == "success" && -f "${actor}" && -f "${critic}" ]]; then
    eval_cmd=(python scripts/eval_wing_policy.py
      --model_dir "${model_dir}"
      --scenario "${SCENARIO}"
      --episodes "${EVAL_EPISODES}"
      --seed "${seed}"
      --deterministic
      --output-dir "${eval_dir}"
    )
    printf '%q ' "${eval_cmd[@]}" > "${eval_dir}/exact_eval_command.sh"
    printf '\n' >> "${eval_dir}/exact_eval_command.sh"
    chmod +x "${eval_dir}/exact_eval_command.sh"
    if "${eval_cmd[@]}" > "${eval_dir}/eval_stdout_stderr.log" 2>&1; then
      eval_status="success"
    else
      eval_status="failed"
      notes="${notes};eval_command_failed"
    fi
  else
    notes="${notes};missing_checkpoint"
  fi

  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "${seed}" "${train_status}" "${eval_status}" "${STEPS}" "${exp}" "${run_dir}" "${model_dir}" "${actor}" "${critic}" "${notes}" >> "${summary_csv}"
done

echo "[short-mappo] wrote ${ARTIFACTS_DIR}"
