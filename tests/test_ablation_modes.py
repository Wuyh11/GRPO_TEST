import torch

from grpo.experiment_utils import resolve_epochs_per_rollout_batch
from grpo.reward_utils import compute_group_normalized_rewards


def _binary_reward(response: str, truth: str):
    return {"reward": float(response == truth)}


def test_group_normalization_with_std():
    responses = ["ok", "bad", "ok", "bad"]
    truths = ["ok", "ok", "ok", "ok"]

    normalized, raw, meta = compute_group_normalized_rewards(
        reward_fn=_binary_reward,
        rollout_responses=responses,
        repeated_ground_truths=truths,
        group_size=2,
        advantage_eps=1e-6,
        normalize_by_std=True,
    )

    assert torch.allclose(raw, torch.tensor([1.0, 0.0, 1.0, 0.0]))
    assert torch.allclose(normalized, torch.tensor([1.0, -1.0, 1.0, -1.0]), atol=1e-4)
    assert meta["mean_reward"] == 0.5


def test_group_normalization_without_std():
    responses = ["ok", "bad", "ok", "bad"]
    truths = ["ok", "ok", "ok", "ok"]

    normalized, raw, _ = compute_group_normalized_rewards(
        reward_fn=_binary_reward,
        rollout_responses=responses,
        repeated_ground_truths=truths,
        group_size=2,
        advantage_eps=1e-6,
        normalize_by_std=False,
    )

    assert torch.allclose(raw, torch.tensor([1.0, 0.0, 1.0, 0.0]))
    assert torch.allclose(normalized, torch.tensor([0.5, -0.5, 0.5, -0.5]), atol=1e-6)


def test_off_policy_epoch_resolution():
    assert resolve_epochs_per_rollout_batch(False, 4) == 1
    assert resolve_epochs_per_rollout_batch(True, 4) == 4
