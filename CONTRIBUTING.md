# Contributing to UniLab CC

## 开发环境

```bash
git clone <repo-url>
cd unilab_cc
uv sync --extra dev
```

## 运行测试

```bash
uv run pytest tests/ -v
```

## 新增机器人（零代码模式）

1. 复制资产：`cp -r robots/go2 robots/<robot_name>`
2. 创建 `conf/robot/<robot_name>.yaml`
3. 创建 `conf/task/<task_name>.yaml`
4. 验证：`uv run python scripts/train.py --robot <robot_name> --task <task_name>`

## 新增奖励原语

在 `src/unilab_cc/reward/functions.py` 中添加函数：

```python
def my_reward(ctx: RewardContext, *, param1: float = 1.0) -> np.ndarray:
    """描述你的奖励函数。返回 shape (N,) 的数组。"""
    val = ctx.get("sensor_name")
    return np.square(val) * param1

# 注册到原语表
REWARD_PRIMITIVES["my_reward"] = my_reward
```

然后在 task YAML 中使用：

```yaml
reward:
  - type: my_reward
    param1: 2.0
    weight: 1.0
```

## 新增后端

实现 `src/unilab_cc/backends/base.py` 中的 4 个抽象方法：

```python
class MyBackend(SimBackend):
    def step(self, ctrl, n_substeps): ...
    def set_state(self, indices, qpos, qvel, randomization): ...
    def read_sensors(self, spec: SensorSpec): ...
    def get_play_capabilities(self): ...
```

## 代码风格

- `ruff format` 和 `ruff check` 自动格式化
- 所有公开函数需要 docstring
- 新功能必须有对应测试

## 提交规范

- `feat:` 新功能
- `fix:` 修复问题
- `docs:` 文档
- `test:` 测试
- `refactor:` 重构
