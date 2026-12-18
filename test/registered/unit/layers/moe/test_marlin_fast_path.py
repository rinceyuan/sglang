"""Per-call hand-offs from a Qwen MoE block to fused_marlin_moe: an offer is taken at
most once, only by the call it matches, and never leaks past its scope."""

import unittest

import torch

from sglang.srt.layers.moe import marlin_fast_path as fp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _align(topk_ids, block_size=16, num_experts=128):
    empty = torch.empty(0, dtype=torch.int32)
    return fp.PrecomputedAlign(topk_ids, block_size, num_experts, empty, empty, empty)


class TestPrecomputedAlign(CustomTestCase):
    def test_taken_once_by_the_matching_call(self):
        ids = torch.zeros((2, 8), dtype=torch.int32)
        align = _align(ids)
        with fp.provide_align(align):
            self.assertIsNone(fp.take_align(ids.clone(), 16, 128))  # another tensor
            self.assertIsNone(fp.take_align(ids, 32, 128))
            self.assertIsNone(fp.take_align(ids, 16, 256))
            self.assertIs(fp.take_align(ids, 16, 128), align)
            self.assertIsNone(fp.take_align(ids, 16, 128))

    def test_untaken_offer_does_not_outlive_its_scope(self):
        ids = torch.zeros((2, 8), dtype=torch.int32)
        with fp.provide_align(_align(ids)):
            pass
        self.assertIsNone(fp.take_align(ids, 16, 128))

    def test_nested_offers_restore_the_outer_one(self):
        outer_ids = torch.zeros((2, 8), dtype=torch.int32)
        inner_ids = torch.ones((2, 8), dtype=torch.int32)
        outer = _align(outer_ids)
        with fp.provide_align(outer):
            with fp.provide_align(_align(inner_ids)):
                self.assertIsNone(fp.take_align(outer_ids, 16, 128))
            self.assertIs(fp.take_align(outer_ids, 16, 128), outer)


class TestSharedGateCombine(CustomTestCase):
    def _combine(self, shape=(4, 64), dtype=torch.bfloat16):
        return fp.SharedGateCombine(
            shared_output=torch.zeros(shape, dtype=dtype),
            gate=torch.zeros(shape[0]),
            ready=None,
        )

    def test_taken_once_and_marked_consumed(self):
        combine = self._combine()
        output = torch.empty((4, 64), dtype=torch.bfloat16)
        with fp.provide_combine(combine):
            self.assertIs(fp.take_combine(output), combine)
            self.assertTrue(combine.consumed)
            self.assertIsNone(fp.take_combine(output))

    def test_mismatched_output_leaves_the_offer_unconsumed(self):
        combine = self._combine()
        with fp.provide_combine(combine):
            self.assertIsNone(
                fp.take_combine(torch.empty((4, 32), dtype=torch.bfloat16))
            )
            self.assertIsNone(
                fp.take_combine(torch.empty((4, 64), dtype=torch.float16))
            )
            self.assertFalse(combine.consumed)
        self.assertIsNone(fp.take_combine(torch.empty((4, 64), dtype=torch.bfloat16)))
        self.assertFalse(combine.consumed)


if __name__ == "__main__":
    unittest.main()
