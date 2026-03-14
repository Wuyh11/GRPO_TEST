import torch


def compute_group_normalized_rewards(
    reward_fn,
    rollout_responses,
    repeated_ground_truths,
    group_size,
    advantage_eps,
    normalize_by_std,
):
    """计算每个响应的组归一化奖励。"""
    if len(rollout_responses) != len(repeated_ground_truths):
        raise ValueError("rollout_responses 与 repeated_ground_truths 的长度必须一致。")
    if len(rollout_responses) % group_size != 0:
        raise ValueError("rollout_responses 的长度必须是 group_size 的整数倍。")

    raw_rewards = []
    for i in range(0, len(rollout_responses), group_size):
        group_responses = rollout_responses[i:i + group_size]
        group_truths = repeated_ground_truths[i:i + group_size]

        rewards = []
        for response, truth in zip(group_responses, group_truths):
            reward = reward_fn(response, truth)
            rewards.append(reward["reward"])
        raw_rewards.extend(rewards)

    raw_rewards = torch.tensor(raw_rewards, dtype=torch.float32)

    num_groups = len(rollout_responses) // group_size
    normalized_rewards = []
    for i in range(num_groups):
        start_idx = i * group_size
        end_idx = (i + 1) * group_size
        group_raw_rewards = raw_rewards[start_idx:end_idx]

        group_mean = group_raw_rewards.mean()
        group_std = group_raw_rewards.std(unbiased=False)

        if normalize_by_std:
            normalized_group = (group_raw_rewards - group_mean) / (group_std + advantage_eps)
        else:
            normalized_group = group_raw_rewards - group_mean

        normalized_rewards.append(normalized_group)

    normalized_rewards = torch.cat(normalized_rewards, dim=0)

    metadata = {
        "mean_reward": raw_rewards.mean().item(),
        "std_reward": raw_rewards.std().item(),
        "min_reward": raw_rewards.min().item(),
        "max_reward": raw_rewards.max().item(),
    }

    return normalized_rewards, raw_rewards, metadata
