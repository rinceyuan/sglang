"""Sparse draft proposal q (SGLANG_DRAFT_Q_SPARSE / SGLANG_DRAFT_Q_TRUNC): truncation, the
packed layout, and the compact chain rejection verify's exactness (its committed token is
distributed as the target p whatever q proposed)."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.speculative.eagle_utils import _sparse_chain_rejection
from sglang.srt.speculative.sharded_verify import spec_allows_vocab_shards
from sglang.srt.speculative.spec_utils import (
    _DRAFT_Q_KMAX,
    _truncate_draft_q,
    sparse_draft_q_to_dense,
    sparse_draft_q_to_target,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# The eager body of the torch.compile'd verify (CPU CI has no compile toolchain guarantee).
_chain_rejection = getattr(
    _sparse_chain_rejection, "_torchdynamo_orig_callable", _sparse_chain_rejection
)


class TestTruncateDraftQ(CustomTestCase):
    def test_top_k_and_top_p_keep_the_leading_mass(self):
        probs = torch.tensor(
            [
                [0.4, 0.3, 0.2, 0.1, 0.0],
                [0.1, 0.2, 0.3, 0.4, 0.0],
                [0.25, 0.25, 0.2, 0.2, 0.1],
            ]
        )
        top_ks = torch.tensor([2, 5, 5], dtype=torch.int32)
        top_ps = torch.tensor([1.0, 0.65, 0.3])
        q = _truncate_draft_q(probs, top_ks, top_ps)
        torch.testing.assert_close(q.sum(-1), torch.ones(3))
        torch.testing.assert_close(q[0], torch.tensor([4 / 7, 3 / 7, 0, 0, 0]))
        # top_p 0.65 keeps 0.4 and 0.3 (0.4 < 0.65, 0.7 >= 0.65 stops after).
        torch.testing.assert_close(q[1], torch.tensor([0, 0, 0.3 / 0.7, 0.4 / 0.7, 0]))
        # top_p 0.3 keeps the two 0.25 entries.
        self.assertEqual(int((q[2] > 0).sum()), 2)

    def test_support_is_capped_at_kmax(self):
        probs = torch.softmax(torch.randn(2, 1000), -1)
        q = _truncate_draft_q(probs, torch.tensor([1000, 1]), None)
        self.assertEqual(int((q[0] > 0).sum()), _DRAFT_Q_KMAX)
        self.assertEqual(int((q[1] > 0).sum()), 1)
        self.assertEqual(int(q[1].argmax()), int(probs[1].argmax()))


class TestPackedSparseQ(CustomTestCase):
    def _packed(self, rows=3):
        k = _DRAFT_Q_KMAX
        probs = torch.softmax(torch.randn(rows, 1, k), -1)
        ids = torch.stack([torch.randperm(100)[:k] for _ in range(rows)]).view(
            rows, 1, k
        )
        return torch.cat([probs, ids.float()], -1), probs, ids

    def test_dense_scatters_probs_to_ids(self):
        packed, probs, ids = self._packed()
        dense = sparse_draft_q_to_dense(packed, 100)
        self.assertEqual(dense.shape, (3, 1, 100))
        expected = torch.zeros(3, 1, 100).scatter_(-1, ids, probs)
        torch.testing.assert_close(dense, expected)

    def test_to_target_maps_draft_ids_through_the_hot_vocab(self):
        packed, probs, ids = self._packed()
        hot = torch.randperm(5000)[:100]
        mapped = sparse_draft_q_to_target(packed, hot)
        k = _DRAFT_Q_KMAX
        self.assertTrue(torch.equal(mapped[..., :k], packed[..., :k]))
        self.assertTrue(torch.equal(mapped[..., k:].long(), hot[ids]))
        self.assertIs(sparse_draft_q_to_target(packed, None), packed)


class TestSparseChainRejection(CustomTestCase):
    def _inputs(self, bsz, p, q_ids, q, seed):
        """One draft step (width 2) over a 4-token target support at every position."""
        gen = torch.Generator().manual_seed(seed)
        target_ids = torch.tensor([10, 11, 12, 13]).expand(bsz, 2, 4)
        target_probs = p.expand(bsz, 2, 4)
        draft_ids = q_ids.expand(bsz, 1, q_ids.shape[-1])
        draft_probs = q.expand(bsz, 1, q.shape[-1])
        x = q_ids[torch.multinomial(q, bsz, replacement=True, generator=gen)]
        candidates = torch.stack([torch.full((bsz,), 99), x], 1)
        return (
            candidates,
            target_ids,
            target_probs,
            draft_ids,
            draft_probs,
            torch.rand((bsz, 2), generator=gen),
            torch.rand((bsz,), generator=gen),
        )

    def test_committed_token_follows_the_target_distribution(self):
        p = torch.tensor([0.5, 0.3, 0.15, 0.05])
        # q overlaps p only partly and proposes a token (14) outside p's support.
        q_ids = torch.tensor([11, 12, 14])
        q = torch.tensor([0.2, 0.5, 0.3])
        bsz = 200_000
        out = _chain_rejection(*self._inputs(bsz, p, q_ids, q, seed=0))
        first = out[:, 0]
        freq = torch.stack([(first == t).float().mean() for t in range(10, 14)])
        self.assertTrue(bool(torch.isin(first, torch.tensor([10, 11, 12, 13])).all()))
        sigma = (p * (1 - p) / bsz).sqrt()
        self.assertTrue(bool(((freq - p).abs() < 5 * sigma).all()), (freq, p))

    def test_q_equal_to_p_accepts_every_proposal(self):
        p = torch.tensor([0.4, 0.3, 0.2, 0.1])
        inputs = self._inputs(1000, p, torch.tensor([10, 11, 12, 13]), p, seed=1)
        out = _chain_rejection(*inputs)
        self.assertTrue(torch.equal(out[:, 0], inputs[0][:, 1]))

    def test_rejected_proposal_is_never_resampled(self):
        p = torch.tensor([0.25, 0.25, 0.25, 0.25])
        q_ids = torch.tensor([14])  # outside the target support: p(x) = 0
        inputs = self._inputs(1000, p, q_ids, torch.tensor([1.0]), seed=2)
        out = _chain_rejection(*inputs)
        self.assertFalse(bool((out[:, 0] == 14).any()))


class TestSpecAllowsVocabShards(CustomTestCase):
    def test_sparse_q_lets_all_greedy_batches_shard_under_rejection_sampling(self):
        spec = SimpleNamespace(
            speculative_use_rejection_sampling=True,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
        greedy = SimpleNamespace(all_greedy=True)
        sampled = SimpleNamespace(all_greedy=False)
        with envs.SGLANG_DRAFT_Q_SPARSE.override(False):
            self.assertFalse(spec_allows_vocab_shards(spec, greedy))
        with envs.SGLANG_DRAFT_Q_SPARSE.override(True):
            self.assertTrue(spec_allows_vocab_shards(spec, greedy))
            self.assertFalse(spec_allows_vocab_shards(spec, sampled))
            self.assertFalse(spec_allows_vocab_shards(spec))
        spec.speculative_use_rejection_sampling = False
        self.assertTrue(spec_allows_vocab_shards(spec))


if __name__ == "__main__":
    unittest.main()
