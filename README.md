# Mappo_sim

面向航空大部件三 AGV 搬运的任务级 MAPPO / 基线控制仿真代码。

本仓库当前对应 **Track B: Force-Aware Payload-Centric Wing Transport**，用于验证三台 AGV 在翼体载荷几何约束下的协同运输、对接、滑台补偿、支撑力代理和残差/规则控制策略。代码是纯 Python 仿真与离线评估，不包含 ROS2、Gazebo 或真实机器人控制发布入口。

## 研究对象

```text
wing path / support geometry
-> chassis tracking / actuator feasibility
-> slide state / support force proxy
-> force imbalance / overload / terminal quality
-> residual or authority decision
-> safe transport, docking quality, force smoothness
```

这不是 freshness / AoI / 5G 负载代理主线，也不是低层真实底盘控制仓库。不要用该仓库发布 `/cmd_vel`、`/tracerN/cmd_vel` 或任何真实机器人控制 topic。

## 代码范围

本分支只上传关键实验代码，不上传历史结果：

- `configs/wing_three_agv_real_aligned.yaml`: 三 AGV 翼体搬运配置。
- `envs/custom_env/wing_transport_env.py`: 任务级三 AGV 翼体搬运环境。
- `envs/custom_env/wing_*.py`: 几何、力代理、滑台、安全约束、奖励、场景与规则策略模块。
- `envs/custom_env/baselines/*.py`: 规则、leader-follower、virtual-structure 等基线组件。
- `scripts/run_wing_rule_sanity.py`: 不依赖 checkpoint 的 smoke test。
- `scripts/train_wing_short_multiseed.sh`: 短训多 seed MAPPO 入口。
- `scripts/eval_wing_policy.py`: 单模型评估入口。
- `scripts/run_support_frame_main_benchmark.py`: 支撑框架主基准入口。

`artifacts/`、`results/`、checkpoint、日志和论文结果表不进入 Git。

## 环境准备

推荐 Python 3.10。

```bash
cd /path/to/Mappo_sim
python3.10 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

服务器上当前可用环境示例：

```bash
cd /ws/Mappo_sim/light_mappo
source /ws/Mappo_sim/venv_light_mappo/bin/activate
```

## 快速 smoke test

规则策略仿真，不需要训练 checkpoint：

```bash
python scripts/run_wing_rule_sanity.py \
  --episodes 5 \
  --scenario straight_transport \
  --config configs/wing_three_agv_real_aligned.yaml \
  --artifacts-dir artifacts/wing_rule_sanity_$(date +%Y%m%d_%H%M%S)
```

服务器验证过的最小检查：`straight_transport` 2/2 episodes success。

## MAPPO 短训实验

```bash
bash scripts/train_wing_short_multiseed.sh \
  --scenario straight_transport \
  --steps 20000 \
  --seeds 0,1,2 \
  --eval-episodes 20 \
  --episode-length 160 \
  --artifacts-dir artifacts/wing_short_mappo_$(date +%Y%m%d_%H%M%S)
```

脚本会记录训练命令、评估命令、`training_summary.csv`、Python/package 版本、Git commit/branch/status。

## 单模型评估

```bash
python scripts/eval_wing_policy.py \
  --model_dir results/wing_three_agv/wing_three_agv_real_aligned/mappo/<experiment>/run1/models \
  --scenario straight_transport \
  --episodes 20 \
  --seed 0 \
  --deterministic \
  --output-dir artifacts/eval_wing_policy_$(date +%Y%m%d_%H%M%S)
```

## 支撑框架主基准

```bash
python scripts/run_support_frame_main_benchmark.py --help
python scripts/eval_support_frame_main_benchmark.py --help
```

主基准依赖多个上游 artifact 目录，例如残差目标、回归模型、候选场景和协议目录；这些结果不随代码仓库上传。

## 已知验证状态

- 远程本地 commit: `af7fd94 Add wing transport simulation experiments`。
- 关键代码清单: 57 个文件。
- 不上传结果目录: 远程 `artifacts/` 约 20 GB，已排除。
- ROS2 / hardware gate: No-Go。

## 发布说明

若本分支包含 `mappo_sim_key_experiment_code_af7fd94.tar.gz` 或其 base64 分片，可用仓库内恢复脚本展开关键实验代码。展开后再运行上面的 smoke test。