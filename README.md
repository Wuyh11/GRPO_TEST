# GRPO 训练项目（GSM8K）

本项目用于在数学数据集（GSM8K）上进行 GRPO 训练与消融实验，支持：

- On-policy / Off-policy
- 组内标准差归一化开关（`use_std_normalization`）
- 本地训练日志记录（`jsonl/csv`）与自动绘图
- 可选 WandB 记录

---

## 1. 项目结构与文件作用

### 根目录

- [main.py](main.py)
	- 项目主入口。
	- 通过命令行参数解析 `SingleRunConfig`，一次只启动一个实验。

- [pyproject.toml](pyproject.toml)
	- Python 项目依赖与打包配置。

- [README.md](README.md)
	- 项目说明与运行文档（当前文件）。

### 训练与算法代码（grpo/）

- [grpo/train_grpo.py](grpo/train_grpo.py)
	- 核心训练循环（采样、奖励计算、策略更新、checkpoint 保存）。
	- `GRPOConfig` 定义全部训练参数。
	- 当前默认启用本地日志：
		- 训练配置保存为 `config.json`
		- 指标保存为 `metrics.jsonl`、`metrics.csv`
		- 训练结束自动绘图 `training_metrics.png`

- [grpo/train_entry.py](grpo/train_entry.py)
	- 单实验启动器（建议使用）。
	- 用 `variant` 选择实验类型：
		- `on_policy_std`
		- `on_policy_no_std`
		- `off_policy_std`
		- `off_policy_no_std`
	- 把单实验配置映射到 `GRPOConfig` 并调用 `train_grpo.main()`。

- [grpo/grpo_helper.py](grpo/grpo_helper.py)
	- 底层训练工具函数：
		- policy gradient loss / grpo clip loss
		- 微批训练步
		- vLLM 初始化与权重同步
		- log-prob 计算、tokenize 与 mask 等

- [grpo/reward_utils.py](grpo/reward_utils.py)
	- 组内奖励标准化函数 `compute_group_normalized_rewards()`。
	- 支持“仅减均值”与“减均值+除标准差”两种模式。

- [grpo/drgrpo_grader.py](grpo/drgrpo_grader.py)
	- 数学答案评测与奖励函数（`r1_zero_reward_fn` / `question_only_reward_fn`）。

- [grpo/experiment_utils.py](grpo/experiment_utils.py)
	- 实验辅助函数（如 Off-policy 时 epoch 数解析）。

- [grpo/plot_metrics.py](grpo/plot_metrics.py)
	- 从本地 `metrics.csv` 重新绘图。

### 数据与测试

- [data/gsm8k/train.jsonl](data/gsm8k/train.jsonl)
	- 训练集。

- [data/gsm8k/test.jsonl](data/gsm8k/test.jsonl)
	- 测试/评估集。

- [tests/test_ablation_modes.py](tests/test_ablation_modes.py)
	- 消融相关单元测试：
		- 组内标准差归一化开关
		- Off-policy epoch 解析

---

## 2. 环境准备

> 推荐 Python 3.11。

### 方式 A：使用 uv（推荐）

```bash
uv sync
source .venv/bin/activate
```

### 方式 B：使用 pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

---

## 3. 完整运行流程（本地记录 + 自动出图）

以下命令默认在项目根目录执行。

### Step 1) 激活环境

```bash
source .venv/bin/activate
```

### Step 2) 可选：先跑单元测试

```bash
pytest -q tests/test_ablation_modes.py
```

### Step 3) 启动训练（示例：Off-policy + 不做组内标准差归一化）

```bash
python -m grpo.train_entry \
	--variant off_policy_no_std \
	--policy-device cuda:0 \
	--vllm-device cuda:1 \
	--local-log-dir runs \
	--use-wandb False
```

训练完成后会生成目录：

```text
runs/<exp_name_时间戳>/
	├── config.json
	├── metrics.jsonl
	├── metrics.csv
	└── training_metrics.png
```

### Step 4) 重新绘图（可选）

```bash
python -m grpo.plot_metrics --metrics-csv runs/<你的run目录>/metrics.csv
```

输出文件默认为：`runs/<你的run目录>/training_metrics_replot.png`

---

## 4. 常用训练命令

### 4.1 四种消融配置

```bash
# On-policy + 标准差归一化
python -m grpo.train_entry --variant on_policy_std

# On-policy + 不做标准差归一化
python -m grpo.train_entry --variant on_policy_no_std

# Off-policy + 标准差归一化
python -m grpo.train_entry --variant off_policy_std

# Off-policy + 不做标准差归一化
python -m grpo.train_entry --variant off_policy_no_std
```

### 4.2 2×4090 常用启动参数（推荐模板）

```bash
python -m grpo.train_entry \
	--variant off_policy_std \
	--policy-device cuda:0 \
	--vllm-device cuda:1 \
	--rollout-batch-size 64 \
	--group-size 8 \
	--train-batch-size 64 \
	--gradient-accumulation-steps 64 \
	--off-policy-epochs-per-rollout-batch 2 \
	--n-grpo-steps 200 \
	--local-log-dir runs
```

---

## 5. 可选：启用 WandB

默认 `use_wandb=False`。

### 开启方式

```bash
wandb login
python -m grpo.train_entry --variant off_policy_no_std --use-wandb True
```

---

## 6. 常见问题

### Q1: VS Code 提示“无法解析导入 torch/tyro/vllm”

通常是解释器未指向项目虚拟环境。请在 VS Code 中选择 `.venv/bin/python`。

### Q2: 两张卡是否合理？

当前设计是 `cuda:0` 训练、`cuda:1` 采样（vLLM），这是 GRPO 常见配置，不是浪费。

### Q3: 想先快速试跑

建议减小：

- `--rollout-batch-size 32`
- `--group-size 4`
- `--n-grpo-steps 20`

---

## 7. 一键最小可运行命令

```bash
source .venv/bin/activate && \
python -m grpo.train_entry --variant off_policy_no_std --policy-device cuda:0 --vllm-device cuda:1 --local-log-dir runs
```

