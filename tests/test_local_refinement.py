import unittest
from unittest.mock import patch

import torch

from src.model.encoder.common import local_refinement
from src.model.encoder.common.gaussian_token_generator import GaussianTokenGenerator
from src.model.encoder.common.local_refinement import (
    LocalRefinement,
    compute_anchor_centroids,
    compute_neighbor_match_rate,
    search_neighbor_anchors,
    search_neighbor_gaussians,
)


class HierarchicalNeighborSearchTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.counts = torch.randint(0, 5, (2, 12))
        self.anchor_flat_idx = torch.repeat_interleave(self.counts.flatten())
        self.centers = torch.randn(len(self.anchor_flat_idx), 3)
        self.centroids = compute_anchor_centroids(
            self.centers, self.anchor_flat_idx, self.counts
        )

    def _search(self, anchor_neighbor_count: int, k: int):
        anchors = search_neighbor_anchors(
            self.centroids, self.counts, anchor_neighbor_count
        )
        return anchors, *search_neighbor_gaussians(
            self.centers, self.anchor_flat_idx, self.counts, anchors, k
        )

    def test_centroids(self) -> None:
        for anchor in range(24):
            own = self.centers[self.anchor_flat_idx == anchor]
            expected = own.mean(0) if len(own) else torch.zeros(3)
            torch.testing.assert_close(self.centroids.flatten(0, 1)[anchor], expected)

    def test_own_anchor_is_first_and_empty_anchors_are_avoided(self) -> None:
        anchors, _, _ = self._search(5, 6)
        self.assertTrue(torch.equal(anchors[..., 0], torch.arange(12).expand(2, -1)))
        used = self.counts.gather(1, anchors.flatten(1)).view_as(anchors) > 0
        self.assertTrue(used[..., 1:].all())

    def test_matches_brute_force_within_the_neighbor_anchors(self) -> None:
        k = 6
        anchors, idx, mask = self._search(4, k)
        for g, anchor in enumerate(self.anchor_flat_idx.tolist()):
            allowed = anchors.flatten(0, 1)[anchor] + anchor // 12 * 12
            candidates = torch.isin(self.anchor_flat_idx, allowed).nonzero()[:, 0]
            distances = (self.centers[candidates] - self.centers[g]).norm(dim=-1)
            expected = candidates[distances.argsort()[:k]]
            self.assertEqual(set(idx[g][mask[g]].tolist()), set(expected.tolist()))
            self.assertIn(g, idx[g][mask[g]])
            self.assertTrue((idx[g][~mask[g]] == g).all())

    def test_chunking_does_not_change_the_neighbors(self) -> None:
        _, idx, mask = self._search(4, 6)
        with patch.object(local_refinement, "MAX_CANDIDATE_PAIRS", 40):
            _, chunked_idx, chunked_mask = self._search(4, 6)
        self.assertTrue(torch.equal(idx, chunked_idx))
        self.assertTrue(torch.equal(mask, chunked_mask))

    def test_neighbor_match_rate(self) -> None:
        centers = torch.randn(30, 3)
        exact = torch.cdist(centers, centers).topk(4, largest=False).indices
        mask = torch.ones_like(exact, dtype=torch.bool)
        rate = compute_neighbor_match_rate(centers, exact, mask, chunk_size=7)
        self.assertEqual(rate.item(), 1.0)
        wrong = exact.clone()
        wrong[:15, -1] = torch.cdist(centers, centers).argmax(-1)[:15]
        rate = compute_neighbor_match_rate(centers, wrong, mask)
        self.assertEqual(rate.item(), 0.5)


class LocalCrossAttentionTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.refinement = LocalRefinement(
            16, depth=2, heads=4, anchor_neighbor_count=4, gaussian_neighbor_count=3
        )
        self.tokens = torch.randn(6, 16)
        self.idx = torch.tensor([[i, (i + 1) % 6, i] for i in range(6)])
        self.mask = torch.tensor([[True, True, False]] * 6)

    def test_layers_start_as_the_identity(self) -> None:
        refined = self.refinement(self.tokens, self.idx, self.mask)
        torch.testing.assert_close(refined, self.refinement.gaussian_norm(self.tokens))

    def test_only_unmasked_neighbors_matter(self) -> None:
        layer = self.refinement.local_cross_attentions[0]
        torch.nn.init.normal_(layer.to_gaussian_residual.weight)
        output = layer(self.tokens, self.idx, self.mask)
        masked_changed = self.idx.clone()
        masked_changed[:, 2] = 5
        torch.testing.assert_close(
            layer(self.tokens, masked_changed, self.mask), output
        )
        changed = self.tokens.clone()
        changed[1] = torch.randn(16)
        differs = (layer(changed, self.idx, self.mask) - output).abs().amax(-1) > 1e-6
        self.assertEqual(differs.tolist(), [True, True, False, False, False, False])


class GaussianTokenGeneratorTest(unittest.TestCase):
    def test_spawns_the_allocated_number_of_distinct_tokens(self) -> None:
        torch.manual_seed(0)
        generator = GaussianTokenGenerator(16)
        counts = torch.tensor([[2, 0, 3], [1, 4, 0]])
        tokens, anchor_flat_idx = generator(torch.randn(2, 3, 16), counts)
        self.assertEqual(tokens.shape, (10, 16))
        self.assertEqual(
            anchor_flat_idx.tolist(), [0, 0, 2, 2, 2, 3, 4, 4, 4, 4]
        )
        self.assertEqual(len(tokens.detach().unique(dim=0)), 10)


if __name__ == "__main__":
    unittest.main()
