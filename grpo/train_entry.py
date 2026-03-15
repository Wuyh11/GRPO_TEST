"""单实验训练入口（一次只跑一个配置）。

使用方式（示例）：
- 只跑 On-policy + 组内标准差归一化：
  python -m grpo.train_entry --variant on_policy_std
- 只跑 Off-policy + 不使用组内标准差归一化：
  python -m grpo.train_entry --variant off_policy_no_std
- 本地记录并自动绘图（默认开启）：
    python -m grpo.train_entry --variant off_policy_no_std --local-log-dir runs

说明：
- 该入口会根据 `variant` 自动设置 `use_off_policy`、`use_std_normalization`、
  以及 Off-policy 对应的 `epochs_per_rollout_batch`。
- 每次只启动一个实验，便于你“一个一个训练”。
- 训练逻辑仍然调用 `grpo.train_grpo.main()`，算法实现不变；这里只是配置组织层。
- 训练结束后会在 run 目录保存 `metrics.jsonl`、`metrics.csv`、`training_metrics.png`。
"""

from dataclasses import dataclass
from typing import Literal

import tyro

from grpo.train_grpo import GRPOConfig, main


# 四个可选消融配置：Off-policy × Std-Norm
TrainVariant = Literal[
    "on_policy_std",
    "on_policy_no_std",
    "off_policy_std",
    "off_policy_no_std",
]


@dataclass
class SingleRunConfig:
    # -----------------------------
    # 1) 选择本次要训练的“单个”实验配置
    # -----------------------------
    # 默认改为 off_policy_std，以尽量贴合 train_grpo.py 的原始默认配置
    variant: TrainVariant = "off_policy_std"

    # -----------------------------
    # 2) 常用可覆盖参数（其余使用 GRPOConfig 默认值）
    # -----------------------------
    exp_name_prefix: str = "grpo_math_exp"
    n_grpo_steps: int = 400
    learning_rate: float = 5e-6

    model_name_or_path: str = "models/Qwen2.5-Math-1.5B"
    train_data_path: str = "data/gsm8k/train.jsonl"

    # 设备与显存设置
    policy_device: str = "cuda:0"
    vllm_device: str = "cuda:1"
    gpu_memory_utilization: float = 0.65
    vllm_enforce_eager: bool = True
    vllm_max_num_seqs: int = 64

    # 采样/训练 batch 相关
    rollout_batch_size: int = 128
    group_size: int = 8
    train_batch_size: int = 128
    gradient_accumulation_steps: int = 64

    # Off-policy 时每个 rollout 做多少轮更新（On-policy 会强制为 1）
    off_policy_epochs_per_rollout_batch: int = 3

    # 其他可选设置
    prompt_type: Literal["r1_zero", "question_only"] = "r1_zero"
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"] = "grpo_clip"
    sampling_temperature: float = 0.9
    sampling_max_tokens: int = 1024
    sampling_min_tokens: int = 4
    cliprange: float = 0.2
    advantage_eps: float = 1e-6
    max_grad_norm: float = 0.5
    weight_decay: float = 0.0
    max_model_len: int = 2048
    seed: int = 42
    save_every_steps: int = 200

    # 本地日志设置
    use_wandb: bool = False
    local_log_dir: str = "runs"
    save_local_metrics: bool = True
    plot_local_metrics: bool = True


def build_2x4090_like_train_grpo_config() -> SingleRunConfig:
    """返回一份“尽量贴近 train_grpo.py 默认值”的 2x4090 配置。

    适用场景：
    - 两张 4090，策略模型放 `cuda:0`
    - vLLM 采样放 `cuda:1`
    - Off-policy + 组内标准差归一化（与 train_grpo.py 默认一致）
    """
    return SingleRunConfig(
        variant="off_policy_std",
        exp_name_prefix="grpo_math_exp",
        n_grpo_steps=400,
        learning_rate=5e-6,
        model_name_or_path="models/Qwen2.5-Math-1.5B",
        train_data_path="data/gsm8k/train.jsonl",
        policy_device="cuda:0",
        vllm_device="cuda:1",
        gpu_memory_utilization=0.65,
        vllm_enforce_eager=True,
        vllm_max_num_seqs=64,
        rollout_batch_size=128,
        group_size=8,
        train_batch_size=128,
        gradient_accumulation_steps=64,
        off_policy_epochs_per_rollout_batch=3,
        prompt_type="r1_zero",
        loss_type="grpo_clip",
        sampling_temperature=0.9,
        sampling_max_tokens=1024,
        sampling_min_tokens=4,
        cliprange=0.2,
        advantage_eps=1e-6,
        max_grad_norm=0.5,
        weight_decay=0.0,
        max_model_len=2048,
        seed=42,
        save_every_steps=200,
        use_wandb=False,
        local_log_dir="runs",
        save_local_metrics=True,
        plot_local_metrics=True,
    )


def _resolve_variant(variant: TrainVariant, off_policy_epochs: int) -> tuple[bool, bool, int, str]:
    """将 `variant` 解析为具体训练开关。

    返回：
        (use_off_policy, use_std_normalization, epochs_per_rollout_batch, variant_suffix)
    """
    if variant == "on_policy_std":
        return False, True, 1, "on_policy_std"
    if variant == "on_policy_no_std":
        return False, False, 1, "on_policy_no_std"
    if variant == "off_policy_std":
        return True, True, off_policy_epochs, "off_policy_std"
    if variant == "off_policy_no_std":
        return True, False, off_policy_epochs, "off_policy_no_std"
    raise ValueError(f"不支持的 variant: {variant}")


def build_single_run_grpo_config(cfg: SingleRunConfig) -> GRPOConfig:
    """根据单实验配置构造 `GRPOConfig`。

    该函数只做“配置拼装”，不启动训练，方便你后续扩展或调试。
    """
    use_off_policy, use_std_norm, epochs_per_rollout, variant_suffix = _resolve_variant(
        cfg.variant,
        cfg.off_policy_epochs_per_rollout_batch,
    )

    exp_name = f"{cfg.exp_name_prefix}_{variant_suffix}"

    return GRPOConfig(
        exp_name=exp_name,
        seed=cfg.seed,
        model_name_or_path=cfg.model_name_or_path,
        train_data_path=cfg.train_data_path,
        n_grpo_steps=cfg.n_grpo_steps,
        learning_rate=cfg.learning_rate,
        rollout_batch_size=cfg.rollout_batch_size,
        group_size=cfg.group_size,
        train_batch_size=cfg.train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        epochs_per_rollout_batch=epochs_per_rollout,
        use_off_policy=use_off_policy,
        use_std_normalization=use_std_norm,
        prompt_type=cfg.prompt_type,
        loss_type=cfg.loss_type,
        sampling_temperature=cfg.sampling_temperature,
        sampling_max_tokens=cfg.sampling_max_tokens,
        sampling_min_tokens=cfg.sampling_min_tokens,
        cliprange=cfg.cliprange,
        advantage_eps=cfg.advantage_eps,
        policy_device=cfg.policy_device,
        vllm_device=cfg.vllm_device,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        vllm_enforce_eager=cfg.vllm_enforce_eager,
        vllm_max_num_seqs=cfg.vllm_max_num_seqs,
        max_model_len=cfg.max_model_len,
        max_grad_norm=cfg.max_grad_norm,
        weight_decay=cfg.weight_decay,
        save_every_steps=cfg.save_every_steps,
        use_wandb=cfg.use_wandb,
        local_log_dir=cfg.local_log_dir,
        save_local_metrics=cfg.save_local_metrics,
        plot_local_metrics=cfg.plot_local_metrics,
    )


def train_single_variant(cfg: SingleRunConfig) -> None:
    """一次只训练一个变体配置的入口函数。"""
    grpo_cfg = build_single_run_grpo_config(cfg)
    print(
        "\n[Single Run] 启动训练："
        f"variant={cfg.variant}, "
        f"use_off_policy={grpo_cfg.use_off_policy}, "
        f"use_std_normalization={grpo_cfg.use_std_normalization}, "
        f"epochs_per_rollout_batch={grpo_cfg.epochs_per_rollout_batch}, "
        f"exp_name={grpo_cfg.exp_name}\n"
    )
    main(grpo_cfg)


if __name__ == "__main__":
    # 通过命令行传入参数，然后只启动一个实验。
    # 示例：python -m grpo.train_entry --variant off_policy_std --n-grpo-steps 100
    cli_cfg = tyro.cli(SingleRunConfig)
    train_single_variant(cli_cfg)
