"""Per-sample Gaussian budgets of a training step."""
import torch
from torch import Tensor


@torch.no_grad()
def sample_training_budgets(
    batch_size: int,
    min_budget: int,
    max_budget: int,
    max_step_budget: int,
    beta_alpha: float,
    beta_beta: float,
) -> Tensor:
    """Draw every sample's budget from Beta(alpha, beta) over [min, max] -> [batch].

    The sum over the batch is bounded by ``max_step_budget`` and by the sum of
    the range's midpoints; a larger sum is scaled down to fit. For a single
    sample the second bound is itself drawn from [min, midpoint], so that its
    large budgets do not all collapse onto the midpoint.
    """
    midpoint = (min_budget + max_budget) // 2
    if batch_size == 1:
        step_budget = int(torch.randint(min_budget, midpoint + 1, size=()))
    else:
        step_budget = midpoint * batch_size
    step_budget = min(step_budget, max_step_budget)
    extra_ceiling = step_budget - batch_size * min_budget
    if extra_ceiling < 0:
        raise ValueError(
            f"a step budget of {step_budget} cannot give {batch_size} samples "
            f"at least {min_budget} Gaussians each"
        )

    extra_range = max_budget - min_budget
    fractions = torch.distributions.Beta(
        torch.tensor(beta_alpha), torch.tensor(beta_beta)
    ).sample((batch_size,))
    extras = torch.floor(fractions * (extra_range + 1)).clamp(max=extra_range)
    if extras.sum() > extra_ceiling:
        extras = torch.floor(extras * (extra_ceiling / extras.sum()))
    return min_budget + extras.long()
