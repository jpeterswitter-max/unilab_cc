# UniLab CC

**从第一性原理重构的机器人强化学习基础设施。**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)
[![tests](https://img.shields.io/badge/tests-31%20passed-brightgreen)](tests/)

> **本项目是对 [UniLab](https://github.com/unilabsim/UniLab) 的架构级重构，基于第一性原理重新设计核心抽象层。
> 机器人资产（XML/MJCF）来源于原项目，在此表示感谢。**

## 核心理念

> **代码不应该"知道"机器人有几条腿。代码应该从描述文件中读取腿的数量，然后对任意数量的腿正确工作。**

UniLab CC 证明：**新增一个四足机器人只需要 50 行 YAML，零 Python 代码**。

| 原版 UniLab | UniLab CC |
|-------------|-----------|
| 新增机器人需 ~800 行 Python | 新增机器人需 ~50 行 YAML |
| 后端接口 40+ 方法（20+ 是软合约） | 后端接口 **4 个方法** |
| 6 个训练脚本 × ~400 行 | **1 个** train.py × ~200 行 |
| 奖励函数是机器人特定的命令式代码 | **声明式 DSL**：纯数学原语，跨机器人通用 |

## 架构

```
conf/robot/go2.yaml          ← 机器人 = 数据（非代码）
conf/task/go2_walk_flat.yaml ← 任务 = 数据（非代码）
        ↓
src/unilab_cc/envs/quadruped.py   ← 1 个通用环境处理所有四足
src/unilab_cc/backends/           ← 4 方法后端接口 + SensorSpec
src/unilab_cc/reward/             ← 声明式奖励 DSL
        ↓
scripts/train.py                  ← 1 个训练入口
```

### 最小化后端接口

```python
class SimBackend(Protocol):       # 只有 4 个抽象方法
    def step(ctrl, n_substeps) -> dict | None
    def set_state(indices, qpos, qvel, randomization) -> None
    def read_sensors(spec: SensorSpec) -> dict[str, Array]
    def get_play_capabilities() -> PlayCapabilities
```

`SensorSpec` 让环境**一次性声明**需要什么传感器，后端批量计算——替代了旧版 ~40 个细粒度 getter 方法。

### 声明式奖励 DSL

```yaml
reward:
  - type: exponential_tracking    # 纯数学原语
    input: base_linvel             # 命名传感器引用
    target: command
    sigma: 0.25
    weight: 1.0
```

同一个奖励配置对 Go1、Go2、任何四足都有效——因为 `base_linvel` 在所有具有 IMU 的机器人上都存在。

## 快速开始

### 安装

```bash
git clone <repo-url>
cd unilab_cc
uv sync --extra dev
```

### 训练

```bash
# Go2 平地行走
uv run python scripts/train.py --robot go2 --task go2_walk_flat

# Go1 平地行走（零代码！只需 YAML）
uv run python scripts/train.py --robot go1 --task go1_walk_flat

# 自定义参数
uv run python scripts/train.py \
  --robot go2 \
  --task go2_walk_flat \
  --num-envs 512 \
  --total-steps 5000
```

### 运行测试

```bash
uv run pytest tests/ -v
# 31 passed
```

## 新增机器人（零 Python 代码）

1. 复制机器人资产：`cp -r robots/go2 robots/my_robot`
2. 创建 `conf/robot/my_robot.yaml`（定义关节、传感器、步态）
3. 创建 `conf/task/my_robot_walk.yaml`（定义奖励、观测）
4. 训练：`uv run python scripts/train.py --robot my_robot --task my_robot_walk`

**不需要写任何 Python 代码。**

## 可用的奖励原语

| 原语 | 描述 |
|------|------|
| `exponential_tracking` | 指数跟踪奖励：exp(-‖obs - target‖²/σ) |
| `l2_penalty` | L2 惩罚 |
| `l1_penalty` | L1 惩罚 |
| `threshold_penalty` | 阈值越界惩罚 |
| `alive` | 存活奖励 |
| `action_rate` | 动作平滑惩罚 |
| `torque_penalty` | 力矩惩罚 |
| `gait_contact` | 步态接触奖励 |
| `swing_height` | 摆动高度奖励 |
| `foot_drag` | 拖脚惩罚 |
| `upright` | 直立奖励 |

## 项目结构

```
unilab_cc/
├── src/unilab_cc/
│   ├── backends/          # SimBackend + MuJoCoBackend
│   ├── envs/              # BaseEnv + QuadrupedLocomotionEnv
│   ├── reward/            # 声明式奖励 DSL
│   └── training/          # 训练 Pipeline + RSL-RL 适配器
├── conf/
│   ├── robot/             # 机器人定义 (YAML)
│   └── task/              # 任务定义 (YAML)
├── scripts/
│   └── train.py           # 统一训练入口
├── robots/                # 机器人资产 (XML/MJCF)
└── tests/                 # 31 个测试
```

## 许可

Apache 2.0 — 详见 [LICENSE](LICENSE)

## 致谢

本项目是对 **[UniLab](https://github.com/unilabsim/UniLab)**（Universal Lab for Robot Learning）的第一性原理重构。感谢原项目团队提供的机器人模型资产、训练参考实现和工程实践积累。
