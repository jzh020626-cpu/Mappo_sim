# Mappo_sim

面向航空大部件三 AGV 搬运的任务级 MAPPO / 基线控制仿真仓库。

本仓库基于 `light_mappo` 扩展，当前研究主线是 **Track B: Force-Aware Payload-Centric Wing Transport**。代码用于验证三台 AGV 在翼体载荷几何约束下的协同运输、对接、滑台补偿、支撑力代理和残差/规则控制策略。它是纯 Python 仿真与离线评估代码，不包含 ROS2、Gazebo 或真实机器人控制发布入口。

## 研究对象

代码围绕下面的因果链组织：

```text
wing path / support geometry
-> chassis tracking / actuator feasibility
-> slide state / support force proxy
-> force imbalance / overload / terminal quality
-> residual or authority decision
-> safe transport, docking quality, force smoothness
```

这不是 freshness / AoI / 5G 负载代理主线，也不是低层真实底盘控制仓库。任何真实机器人、ROS2 topic 或 `/cmd_vel` 发布都不在当前代码范围内。

## 目录说明

```text
Mappo_sim/
├── algorithms/                    # light_mappo 的 MAPPO 训练器、actor-critic、buffer
├── configs/
│   └── wing_three_agv_real_aligned.yaml
├── envs/custom_env/
│   ├── wing_transport_env.py       # 三 AGV 翼体搬运任务环境
│   ├── wing_geometry.py            # 载荷中心、支撑点、编队误差等几何计算
│   ├── wing_force_proxy.py         # 支撑力/力不平衡代理指标
│   ├── wing_slide_model.py         # 滑台状态与安全约束模型
│   ├── wing_comm_cache.py          # 仿真中的延迟/丢包缓存模型
│   ├── wing_rule_policy.py         # 规则基线控制器
│   └── baselines/                  # ISCC/规则/残差相关基线组件
├── scripts/
│   ├── run_wing_rule_sanity.py     # 规则策略 smoke test
│   ├── train_wing_short_multiseed.sh
│   ├── eval_wing_policy.py
│   ├── run_support_frame_main_benchmark.py
│   └── eval_support_frame_main_benchmark.py
├── tests/                          # 单元/回归测试
├── docs/                           # 已有实验设计、审计与诊断记录
└── README.md
```

`artifacts/` 和 `results/` 默认不提交到 Git。当前服务器上已有 `artifacts/` 约 20 GB，包含历史训练、审计和论文表格生成结果；这些结果应使用 Git LFS、对象存储或单独数据仓库管理。

## 环境准备

推荐 Python 3.10。服务器当前可用环境为：

```bash
cd /ws/Mappo_sim/light_mappo
source /ws/Mappo_sim/venv_light_mappo/bin/activate
python --version
pip install -r requirements.txt
```

主要依赖见 `requirements.txt`：`torch`, `numpy`, `gym`, `gymnasium`, `tensorboardX`, `matplotlib`, `imageio`。

如果是新机器：

```bash
cd /path/to/Mappo_sim
python3.10 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

## 快速 smoke test

规则策略仿真，不需要训练 checkpoint：

```bash
cd /ws/Mappo_sim/light_mappo
source /ws/Mappo_sim/venv_light_mappo/bin/activate

python scripts/run_wing_rule_sanity.py \
  --episodes 5 \
  --scenario straight_transport \
  --config configs/wing_three_agv_real_aligned.yaml \
  --artifacts-dir artifacts/wing_rule_sanity_$(date +%Y%m%d_%H%M%S)
```

输出目录会包含 CSV / JSON / TXT 结果。`artifacts/` 被 `.gitignore` 忽略，避免把大体量实验输出误提交。

## MAPPO 短训实验

CPU 可运行的短训入口：

```bash
cd /ws/Mappo_sim/light_mappo
source /ws/Mappo_sim/venv_light_mappo/bin/activate

bash scripts/train_wing_short_multiseed.sh \
  --scenario straight_transport \
  --steps 20000 \
  --seeds 0,1,2 \
  --eval-episodes 20 \
  --episode-length 160 \
  --artifacts-dir artifacts/wing_short_mappo_$(date +%Y%m%d_%H%M%S)
```

脚本会记录：

- 每个 seed 的训练命令和评估命令；
- `training_summary.csv`；
- Python / pip / package 版本；
- 当前 Git commit、branch 和 status。

## 单模型评估

训练完成后，用保存的 `actor.pt` / `critic.pt` 目录评估：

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

主基准脚本用于对比规则策略、残差策略、参数策略和支撑框架策略：

```bash
python scripts/run_support_frame_main_benchmark.py --help
python scripts/eval_support_frame_main_benchmark.py --help
```

这些脚本依赖多个上游 artifact 目录，例如残差目标、回归模型、候选场景和协议目录。服务器历史结果中，已生成的核心结果在：

```text
artifacts/revised_core_benchmark_and_stress_table_20260630_124032/
artifacts/paper_ready_result_tables_corrected_support_consistency_20260630_125526/
```

其中核心 benchmark 的已核验摘要为：

```text
core gate: Conditional Go
primary mean success: 0.9971428571428571
primary min success: 0.9928571428571429
method-specific failure count: 0
stress-table shared yaw-boundary failures: present
ROS2 / hardware gate: No-Go
```

## 测试

当前远程虚拟环境未安装 `pytest`。安装后可运行：

```bash
pip install pytest
python -m pytest tests
```

如果只想做轻量导入/运行检查，优先运行 `scripts/run_wing_rule_sanity.py`。

## 发布与复现约定

- 代码、配置、测试和小型文档进入 Git。
- `artifacts/`、`results/`、checkpoint、日志和视频不进入普通 Git。
- 新实验输出放到带时间戳的 `artifacts/<name>_<YYYYmmdd_HHMMSS>/`。
- 每个正式实验目录应保留 `exact_commands.txt` 或等价命令记录。
- 禁止把该仓库当成真实机器人控制仓库使用；不发布 `/cmd_vel` 或任何等价真实控制 topic。

## 上游说明

底层 MAPPO 框架来自 `light_mappo`，原始 README 内容已由本项目 README 替换。保留原始训练框架目录结构，以便继续使用 `train/train.py`、`algorithms/`、`runner/` 等组件。
