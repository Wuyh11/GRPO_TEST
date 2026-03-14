def resolve_epochs_per_rollout_batch(use_off_policy: bool, epochs_per_rollout_batch: int) -> int:
    """根据是否使用 Off-policy 返回真实训练 epoch 数。"""
    return epochs_per_rollout_batch if use_off_policy else 1
