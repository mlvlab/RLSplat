"""The policy head: one allocation logit per anchor token, FiLM-conditioned on
the Gaussian budget."""
import torch
from torch import Tensor, nn

# B/N is floored here, so that log2(B/N) stays finite for very small budgets.
MIN_GAUSSIANS_PER_ANCHOR = 1.0 / 64.0


def make_policy_head(dim: int, hidden_dim: int) -> nn.Sequential:
    """Anchor token -> logit. The zero-initialized output layer makes the
    initial policy uniform."""
    head = nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, 1),
    )
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


def make_policy_budget_film(dim: int, hidden_dim: int) -> nn.Sequential:
    """log2(B/N) -> FiLM parameters (gamma, eta), zero-initialized."""
    film = nn.Sequential(
        nn.Linear(1, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, 2 * dim),
    )
    nn.init.zeros_(film[-1].weight)
    nn.init.zeros_(film[-1].bias)
    return film


def compute_policy_logits(
    policy_head: nn.Sequential,
    budget_film: nn.Sequential,
    anchor_tokens: Tensor,
    budgets: Tensor,
) -> Tensor:
    """anchor_tokens [batch, N, d], budgets [batch] -> logits l [batch, N]."""
    gaussians_per_anchor = budgets.float() / anchor_tokens.shape[1]
    u = torch.log2(gaussians_per_anchor.clamp_min(MIN_GAUSSIANS_PER_ANCHOR))
    gamma, eta = budget_film(u[:, None]).unsqueeze(1).chunk(2, dim=-1)

    hidden = policy_head[0](anchor_tokens)
    hidden = hidden * (1.0 + torch.tanh(gamma)) + eta
    logits = policy_head[1:](hidden).squeeze(-1)
    # Keep softmax and multinomial valid even if the head diverges.
    return torch.nan_to_num(logits, nan=0.0).clamp(-50.0, 50.0)
