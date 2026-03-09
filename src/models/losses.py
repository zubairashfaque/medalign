"""Custom loss functions for MedAlign training."""

import torch
from torch.nn import functional


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Direct Preference Optimization (DPO) loss.

    Args:
        policy_chosen_logps: Log probs of chosen responses under policy model.
        policy_rejected_logps: Log probs of rejected responses under policy model.
        reference_chosen_logps: Log probs of chosen responses under reference model.
        reference_rejected_logps: Log probs of rejected responses under reference model.
        beta: Temperature parameter controlling deviation from reference model.

    Returns:
        Tuple of (loss, chosen_rewards, rejected_rewards).
    """
    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps)

    loss = -functional.logsigmoid(chosen_rewards - rejected_rewards).mean()

    return loss, chosen_rewards.detach(), rejected_rewards.detach()
