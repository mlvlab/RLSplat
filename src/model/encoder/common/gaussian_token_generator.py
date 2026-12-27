"""Gaussian token spawning (TokenGen)."""
import torch
from torch import Tensor, nn

from .feed_forward import FeedForward


class GaussianTokenGenerator(nn.Module):
    """Spawn k_n Gaussian tokens from each anchor token.

    Slot r of an anchor with k slots has the relative position
    rho = (r + 1/2) / k, encoded with an integrated positional encoding
    PE(rho, k). The slot then modulates its anchor token a:
    (s, h) = MLP(PE(rho, k)), t = a * (1 + tanh s) + h, output t + FFN(t).
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        hidden_dim = min(dim, 256)
        self.num_slot_frequencies = 4
        self.register_buffer(
            "slot_frequencies",
            2.0 ** torch.arange(self.num_slot_frequencies),
            persistent=False,
        )
        slot_in_dim = 1 + 2 * self.num_slot_frequencies
        self.slot_pe_mlp = nn.Sequential(
            nn.Linear(slot_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * dim),
        )
        nn.init.normal_(self.slot_pe_mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.slot_pe_mlp[-1].bias)
        with torch.no_grad():
            # Zero scale rows give a gain of 1. The shift rows keep a small random
            # init, or all Gaussians of an anchor would start identical.
            self.slot_pe_mlp[-1].weight[:dim].zero_()
        self.ff = FeedForward(dim, dim * 2)

    def _slot_positional_encoding(self, slot_idx: Tensor, count: Tensor) -> Tensor:
        """PE(rho, k) -> [G, 1 + 2 * num_slot_frequencies]."""
        count = count.float()
        rho = (slot_idx.float() + 0.5) / count
        angles = 2.0 * torch.pi * rho.unsqueeze(-1) * self.slot_frequencies
        # Integrated positional encoding (Mip-NeRF, Barron et al. 2021): a slot owns
        # a bin of width 1/k, so encode the expected Fourier features over the bin
        # (variance (1/k)^2 / 12). This damps the frequencies a small k would alias.
        bin_std = (1.0 / count).unsqueeze(-1) / 12.0**0.5
        attenuation = torch.exp(
            -2.0 * (torch.pi * self.slot_frequencies * bin_std) ** 2
        )
        return torch.cat(
            (
                rho.unsqueeze(-1) * 2.0 - 1.0,
                angles.sin() * attenuation,
                angles.cos() * attenuation,
            ),
            dim=-1,
        )

    def forward(
        self, anchor_tokens: Tensor, gaussian_counts: Tensor
    ) -> tuple[Tensor, Tensor]:
        """anchor_tokens [batch, N, d], gaussian_counts [batch, N] long
        -> (Gaussian tokens [G, d], anchor_flat_idx [G]), packed over the batch and
        ordered by (sample, anchor, slot)."""
        counts = gaussian_counts.reshape(-1)
        anchor_flat_idx = torch.repeat_interleave(counts)
        first_slot = counts.cumsum(0) - counts
        slot_idx = torch.arange(anchor_flat_idx.shape[0], device=counts.device)
        slot_idx = slot_idx - first_slot[anchor_flat_idx]

        encoding = self._slot_positional_encoding(slot_idx, counts[anchor_flat_idx])
        scale, shift = self.slot_pe_mlp(encoding).chunk(2, dim=-1)
        anchors = anchor_tokens.flatten(0, 1)[anchor_flat_idx]
        tokens = anchors * (1.0 + torch.tanh(scale)) + shift
        return tokens + self.ff(tokens), anchor_flat_idx
