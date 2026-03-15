import os
import json
import random
import csv
from datetime import datetime
from pathlib import Path
from dataclasses import asdict, dataclass
from typing import Literal

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from vllm import SamplingParams
import wandb
import tyro
from tqdm import tqdm
import matplotlib.pyplot as plt

# --- 导入自定义模块 ---
from grpo.grpo_helper import (
    grpo_microbatch_train_step,
    init_vllm,
    load_policy_into_vllm_instance,
    get_response_log_probs,
    tokenize_prompt_and_output
)

# 导入你提供的 drgrpo_grader
from grpo.drgrpo_grader import r1_zero_reward_fn, question_only_reward_fn
from grpo.experiment_utils import resolve_epochs_per_rollout_batch
from grpo.reward_utils import compute_group_normalized_rewards

@dataclass
class GRPOConfig:
    # --- 实验基本设置 ---
    exp_name: str = "grpo_math_exp"
    seed: int = 42
    
    # --- 路径设置 ---
    # 默认路径指向 Together 集群位置，本地运行请修改
    model_name_or_path: str = "models/Qwen2.5-Math-1.5B"
    train_data_path: str = "data/gsm8k/train.jsonl" # 假设你已下载并转换好数据
    
    # --- GRPO 核心参数 (PDF Section 7.2 & 8) ---
    n_grpo_steps: int = 400
    learning_rate: float = 5e-6     # [Problem: grpo_learning_rate]
    rollout_batch_size: int = 128    # 减小采样总数
    group_size: int = 8
    
    # 训练批次与 Off-policy 设置 [Problem: grpo_off_policy]
    train_batch_size: int = 128      # 减小总训练 Batch
    gradient_accumulation_steps: int = 64 # 64 / 1 = 64 步累积
    old_logprob_batch_size: int = 2  # 预计算 old_log_probs 时的微批大小，防止 OOM
    epochs_per_rollout_batch: int = 3  # 当 use_off_policy=True 时生效
    use_off_policy: bool = True
    
    # --- 采样参数 ---
    sampling_temperature: float = 0.9
    sampling_max_tokens: int = 1024
    sampling_min_tokens: int = 4
    
    # --- 算法变体与消融 ---
    # [Problem: grpo_baselines]
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"] = "grpo_clip"
    cliprange: float = 0.2
    advantage_eps: float = 1e-6
    
    # [Problem: grpo_group_standard_deviation]
    use_std_normalization: bool = True
    
    # [Problem: grpo_prompt_ablation]
    prompt_type: Literal["r1_zero", "question_only"] = "r1_zero"
    
    # --- 系统设置 ---
    # policy_device: str = "cuda:0"
    # vllm_device: str = "cuda:1" # 建议双卡运行: Policy 在 GPU0, vLLM 在 GPU1
    policy_device: str = "cuda:0"
    vllm_device: str = "cuda:1"
    gpu_memory_utilization: float = 0.65
    vllm_enforce_eager: bool = True
    vllm_max_num_seqs: int = 64
    max_model_len: int = 2048
    max_grad_norm: float = 0.5
    weight_decay: float = 0.0
    save_every_steps: int = 200

    # --- 日志设置（本地优先） ---
    use_wandb: bool = False
    local_log_dir: str = "runs"
    save_local_metrics: bool = True
    plot_local_metrics: bool = True

def validate_config(cfg: GRPOConfig, train_size: int) -> None:
    if cfg.rollout_batch_size % cfg.group_size != 0:
        raise ValueError("rollout_batch_size 必须能被 group_size 整除。")
    if cfg.train_batch_size % cfg.gradient_accumulation_steps != 0:
        raise ValueError("train_batch_size 必须能被 gradient_accumulation_steps 整除。")
    if cfg.train_batch_size < cfg.gradient_accumulation_steps:
        raise ValueError("train_batch_size 不能小于 gradient_accumulation_steps。")
    if cfg.old_logprob_batch_size < 1:
        raise ValueError("old_logprob_batch_size 必须 >= 1。")
    n_prompts = cfg.rollout_batch_size // cfg.group_size
    if train_size < n_prompts:
        raise ValueError("训练集样本数不足，无法在一个 rollout step 中无放回采样足够 prompts。")
    if cfg.use_off_policy and cfg.epochs_per_rollout_batch < 2:
        raise ValueError("use_off_policy=True 时，epochs_per_rollout_batch 必须 >= 2。")
    if cfg.policy_device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("配置了 CUDA 设备，但当前 PyTorch 未检测到可用 GPU。")
        if cfg.vllm_device.startswith("cuda"):
            max_index = torch.cuda.device_count() - 1
            for device_name in (cfg.policy_device, cfg.vllm_device):
                device_index = 0 if ":" not in device_name else int(device_name.split(":")[-1])
                if device_index > max_index:
                    raise RuntimeError(f"设备 {device_name} 不存在；当前仅检测到 {torch.cuda.device_count()} 张 GPU。")


def load_jsonl(path):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return data


def _prepare_local_run_dir(cfg: GRPOConfig) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg.local_log_dir) / f"{cfg.exp_name}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _save_config_json(cfg: GRPOConfig, run_dir: Path) -> None:
    cfg_path = run_dir / "config.json"
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)


def _save_metrics_jsonl(metrics: list[dict], run_dir: Path) -> Path:
    jsonl_path = run_dir / "metrics.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in metrics:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return jsonl_path


def _save_metrics_csv(metrics: list[dict], run_dir: Path) -> Path | None:
    if not metrics:
        return None
    csv_path = run_dir / "metrics.csv"
    fieldnames = list(metrics[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics)
    return csv_path


def _plot_metrics(metrics: list[dict], run_dir: Path) -> Path | None:
    if not metrics:
        return None

    x = [m["optimizer_step"] for m in metrics]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    axes = axes.flatten()

    plot_items = [
        ("train/loss", "Loss"),
        ("train/reward_mean", "Reward Mean"),
        ("train/reward_std", "Reward Std"),
        ("train/entropy", "Entropy"),
        ("train/grad_norm", "Grad Norm"),
        ("train/clip_frac", "Clip Fraction"),
    ]

    for ax, (key, title) in zip(axes, plot_items):
        y = [m.get(key, 0.0) for m in metrics]
        ax.plot(x, y)
        ax.set_title(title)
        ax.set_xlabel("optimizer_step")
        ax.grid(True, alpha=0.3)

    fig.suptitle("GRPO Training Metrics")
    fig.tight_layout()
    plot_path = run_dir / "training_metrics.png"
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    return plot_path

def main(cfg: GRPOConfig):
    # 1. 初始化环境
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    # 初始化本地日志目录
    run_dir = _prepare_local_run_dir(cfg)
    _save_config_json(cfg, run_dir)
    print(f"Local run dir: {run_dir}")

    # 可选初始化 WandB
    if cfg.use_wandb:
        wandb.init(project="cs336-assignment5-grpo", name=cfg.exp_name, config=asdict(cfg))

    print(f"Config: {cfg}")

    if not os.path.exists(cfg.train_data_path):
        raise FileNotFoundError(f"训练数据不存在: {cfg.train_data_path}")

    # 先读数据，便于做配置校验
    print(f"Loading training data from {cfg.train_data_path}...")
    raw_train_data = load_jsonl(cfg.train_data_path)
    validate_config(cfg, len(raw_train_data))
    effective_epochs_per_rollout = resolve_epochs_per_rollout_batch(
        cfg.use_off_policy,
        cfg.epochs_per_rollout_batch,
    )
    if cfg.policy_device == cfg.vllm_device:
        print("Warning: policy 与 vLLM 使用同一张卡，可能无法稳定复现双卡流水线和显存占用表现。")
    print(
        f"Training mode: {'Off-policy' if cfg.use_off_policy else 'On-policy'} | "
        f"epochs_per_rollout_batch={effective_epochs_per_rollout} | "
        f"use_std_normalization={cfg.use_std_normalization}"
    )

    # 2. 加载 Policy 模型
    print(f"Loading Policy Model on {cfg.policy_device}...")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    policy = AutoModelForCausalLM.from_pretrained(
        cfg.model_name_or_path,
        torch_dtype=torch.bfloat16,
    ).to(cfg.policy_device)
    policy.config.use_cache = False
    
    # 启用梯度检查点以节省显存 (可选)
    # 这能节省大量显存，是用计算换显存的关键
    print("Enabling Gradient Checkpointing to save VRAM...")
    policy.gradient_checkpointing_enable()
    policy.train()

    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    # 3. 初始化 vLLM (Reference / Rollout Engine)
    print(f"Initializing vLLM on {cfg.vllm_device}...")
    llm = init_vllm(
        model_id=cfg.model_name_or_path,
        device=cfg.vllm_device,
        seed=cfg.seed,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        max_model_len=cfg.max_model_len,
        enforce_eager=cfg.vllm_enforce_eager,
        max_num_seqs=cfg.vllm_max_num_seqs,
    )
    
    # 5. 根据配置选择 Prompt 模板和 Reward Function
    # PDF Section 8: prompt_ablation
    if cfg.prompt_type == "r1_zero":
        reward_fn = r1_zero_reward_fn
        stop_tokens = ["</answer>"]
        # r1_zero 数据集通常已经包含格式化好的 prompt 字段
    else:
        reward_fn = question_only_reward_fn
        stop_tokens = [] # question_only 可能没有特定停止词，或者依靠 max_tokens
        
    step = 0
    optimizer_step = 0
    local_metrics: list[dict] = []
    pbar = tqdm(total=cfg.n_grpo_steps, desc="GRPO Training")

    while step < cfg.n_grpo_steps:
        # ==========================================
        # Phase 1: Rollout (采样)
        # ==========================================
        
        # 1.1 采样问题
        n_prompts = cfg.rollout_batch_size // cfg.group_size
        batch_samples = random.sample(raw_train_data, n_prompts)
        
        prompts = []
        ground_truths = []
        
        for item in batch_samples:
            # 数据集字段兼容处理
            q = item.get("question") or item.get("problem")
            gt = item.get("answer") or item.get("solution")
            if q is None or gt is None:
                raise KeyError("训练样本缺少 `question/problem` 或 `answer/solution` 字段。")
            
            # 构造 Prompt
            if cfg.prompt_type == "r1_zero":
                # 优先使用预处理好的 prompt，如果没有则现场构造
                pmt = item.get("prompt")
                if not pmt:
                     pmt = (
                        "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. "
                        "The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. "
                        "The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, "
                        "respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n"
                        f"User: {q}\n"
                        "Assistant: <think>"
                    )
            else:
                # question_only 模式
                pmt = q
                
            prompts.append(pmt)
            ground_truths.append(gt)

        # 1.2 同步 Policy 权重到 vLLM
        policy.eval()
        load_policy_into_vllm_instance(policy, llm)
        
        # 1.3 vLLM 生成
        sampling_params = SamplingParams(
            n=cfg.group_size,
            temperature=cfg.sampling_temperature,
            max_tokens=cfg.sampling_max_tokens,
            min_tokens=cfg.sampling_min_tokens,
            stop=stop_tokens,
            include_stop_str_in_output=True # 必须包含停止词以便解析
        )
        
        # 使用 use_tqdm=False 避免进度条刷屏
        outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
        
        # 1.4 整理生成结果
        flat_prompts = []
        flat_responses = []
        flat_ground_truths = []
        
        for i, output in enumerate(outputs):
            for gen in output.outputs:
                flat_prompts.append(output.prompt)
                flat_responses.append(gen.text)
                flat_ground_truths.append(ground_truths[i])
        
        # ==========================================
        # Phase 2: Reward Calculation (奖励计算)
        # ==========================================
        normalized_rewards, raw_rewards, metrics = compute_group_normalized_rewards(
            reward_fn=reward_fn,
            rollout_responses=flat_responses,
            repeated_ground_truths=flat_ground_truths,
            group_size=cfg.group_size,
            advantage_eps=cfg.advantage_eps,
            normalize_by_std=cfg.use_std_normalization
        )
        
        # ==========================================
        # Phase 3: Prepare for Update (数据准备)
        # ==========================================
        
        # 3.1 Tokenize 整个批次
        tokenized_batch = tokenize_prompt_and_output(
            flat_prompts, flat_responses, tokenizer, max_length=cfg.max_model_len
        )
        
        input_ids = tokenized_batch["input_ids"]
        response_masks = tokenized_batch["response_mask"]
        attention_masks = (input_ids != tokenizer.pad_token_id).long()
        advantages = normalized_rewards.to(torch.float32)
        raw_rewards = raw_rewards.to(torch.float32)
        
        # 3.2 (Off-policy) 预计算旧 Log Probs
        # 只有在 loss_type 为 grpo_clip 时才需要
        old_log_probs = None
        if cfg.loss_type == "grpo_clip":
            with torch.inference_mode():
                # 计算 rollout 生成时的 log_probs 作为基准（分块以防 OOM）
                old_log_probs_chunks = []
                total = input_ids.size(0)
                bs = cfg.old_logprob_batch_size
                for start in range(0, total, bs):
                    end = min(start + bs, total)
                    res = get_response_log_probs(
                        policy,
                        input_ids[start:end].to(cfg.policy_device),
                        input_ids[start:end].to(cfg.policy_device),
                        attention_mask=attention_masks[start:end].to(cfg.policy_device),
                    )
                    old_log_probs_chunks.append(res["log_probs"].detach().cpu())
                old_log_probs = torch.cat(old_log_probs_chunks, dim=0)

        # ==========================================
        # Phase 4: Training Loop (更新)
        # ==========================================
        policy.train()
        
        # 将数据打包成 List[Dict] 以便 DataLoader 使用
        batch_dataset_list = []
        for i in range(len(input_ids)):
            item = {
                "input_ids": input_ids[i],
                "attn_mask": attention_masks[i],
                "mask": response_masks[i],
                "adv": advantages[i],
                "raw_reward": raw_rewards[i],
            }
            if old_log_probs is not None:
                item["old_log_probs"] = old_log_probs[i]
            batch_dataset_list.append(item)
            
        # 微批次大小
        micro_bs = cfg.train_batch_size // cfg.gradient_accumulation_steps
        
        # 自定义 collate_fn 处理 padding (因为不同 batch 可能需要在内部再次 pad)
        def collate_fn(batch):
            from torch.nn.utils.rnn import pad_sequence
            input_ids_b = pad_sequence([b['input_ids'] for b in batch], batch_first=True, padding_value=tokenizer.pad_token_id)
            attn_mask_b = pad_sequence([b['attn_mask'] for b in batch], batch_first=True, padding_value=0)
            masks_b = pad_sequence([b['mask'] for b in batch], batch_first=True, padding_value=0)
            advs_b = torch.stack([b['adv'] for b in batch])
            raw_rewards_b = torch.stack([b['raw_reward'] for b in batch])
            old_lp_b = None
            if 'old_log_probs' in batch[0]:
                old_lp_b = pad_sequence([b['old_log_probs'] for b in batch], batch_first=True, padding_value=0)
            return input_ids_b, attn_mask_b, masks_b, advs_b, raw_rewards_b, old_lp_b

        train_loader = DataLoader(
            batch_dataset_list, 
            batch_size=micro_bs, 
            shuffle=True, 
            collate_fn=collate_fn,
            pin_memory=cfg.policy_device.startswith("cuda"),
        )

        num_micro_batches = len(train_loader)
        remainder_micro_batches = num_micro_batches % cfg.gradient_accumulation_steps
        # 循环 Epochs (On-policy 为 1，Off-policy > 1)
        for epoch in range(effective_epochs_per_rollout):
            optimizer.zero_grad(set_to_none=True)
            
            for m_i, (b_ids, b_attn_mask, b_mask, b_adv, b_raw_rewards, b_old_lp) in enumerate(train_loader):
                effective_accumulation_steps = cfg.gradient_accumulation_steps
                if remainder_micro_batches and m_i >= num_micro_batches - remainder_micro_batches:
                    effective_accumulation_steps = remainder_micro_batches

                # 移动数据到 Policy 设备
                b_ids = b_ids.to(cfg.policy_device, non_blocking=True)
                b_attn_mask = b_attn_mask.to(cfg.policy_device, non_blocking=True)
                b_mask = b_mask.to(cfg.policy_device, non_blocking=True)
                b_adv = b_adv.to(cfg.policy_device, non_blocking=True)
                b_raw_rewards = b_raw_rewards.to(cfg.policy_device, non_blocking=True)
                if b_old_lp is not None:
                    b_old_lp = b_old_lp.to(cfg.policy_device, non_blocking=True)
                
                # Forward 计算当前策略 Log Probs
                curr_res = get_response_log_probs(
                    policy, b_ids, b_ids, attention_mask=b_attn_mask, return_token_entropy=True
                )
                
                # 计算 Loss (调用 helper)
                # 注意 b_adv 需要 unsqueeze 成 (B, 1)
                loss, meta = grpo_microbatch_train_step(
                    policy_log_probs=curr_res["log_probs"],
                    response_mask=b_mask,
                    gradient_accumulation_steps=effective_accumulation_steps,
                    loss_type=cfg.loss_type,
                    raw_rewards=b_raw_rewards.unsqueeze(1),
                    advantages=b_adv.unsqueeze(1),
                    old_log_probs=b_old_lp,
                    cliprange=cfg.cliprange
                )

                response_entropy = (
                    (curr_res["token_entropy"] * b_mask).sum() / b_mask.sum().clamp_min(1)
                ).item()
                
                # 梯度累积与更新
                should_step = (
                    (m_i + 1) % cfg.gradient_accumulation_steps == 0
                    or (m_i + 1) == num_micro_batches
                )
                if should_step:
                    # 全局梯度裁剪 (PDF 建议 1.0)
                    grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=cfg.max_grad_norm)
                    
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_step += 1
                    
                    # 记录日志
                    clip_frac = meta.get("clipped", 0.0)
                    
                    log_row = {
                        "train/loss": loss.item() * effective_accumulation_steps,
                        "train/reward_mean": metrics["mean_reward"],
                        "train/reward_std": metrics["std_reward"],
                        "train/reward_min": metrics["min_reward"],
                        "train/reward_max": metrics["max_reward"],
                        "train/entropy": response_entropy,
                        "train/grad_norm": grad_norm.item(),
                        "train/clip_frac": clip_frac,
                        "train/epoch": epoch,
                        "rollout_step": step,
                        "optimizer_step": optimizer_step,
                    }

                    if cfg.use_wandb:
                        wandb.log(log_row)
                    if cfg.save_local_metrics:
                        local_metrics.append(log_row)
        
        step += 1
        pbar.update(1)
        pbar.set_postfix(reward=f"{metrics['mean_reward']:.3f}")
        
        # 定期保存 Checkpoint
        if step % cfg.save_every_steps == 0:
            save_path = f"checkpoints/{cfg.exp_name}_step_{step}"
            print(f"Saving checkpoint to {save_path}...")
            os.makedirs(save_path, exist_ok=True)
            policy.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)

    print("Training Finished!")
    # 本地保存训练数据并绘图
    if cfg.save_local_metrics:
        jsonl_path = _save_metrics_jsonl(local_metrics, run_dir)
        csv_path = _save_metrics_csv(local_metrics, run_dir)
        print(f"Saved local metrics jsonl: {jsonl_path}")
        if csv_path is not None:
            print(f"Saved local metrics csv: {csv_path}")
        if cfg.plot_local_metrics:
            plot_path = _plot_metrics(local_metrics, run_dir)
            if plot_path is not None:
                print(f"Saved local training plot: {plot_path}")

    if cfg.use_wandb:
        wandb.finish()

if __name__ == "__main__":
    cfg = tyro.cli(GRPOConfig)
    main(cfg)