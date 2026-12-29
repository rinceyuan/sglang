import unittest

from sglang.srt.utils.segment_token_cache import (
    SegmentTokenCache,
    install_segment_token_cache,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0, suite="base-a-test-cpu")


class _Tok:
    def __init__(self):
        self.calls = 0

    def tokenize_segment(self, text, *, allow_special=False):
        self.calls += 1
        return [ord(c) + (1000 if allow_special else 0) for c in text]

    def _encode_chat_segments(self, segments):
        out = []
        for text, special in segments:
            out.extend(self.tokenize_segment(text, allow_special=special))
        return out


class TestSegmentTokenCache(unittest.TestCase):
    def test_hits_return_identical_ids_and_skip_encode(self):
        tok = _Tok()
        ref = _Tok()
        self.assertTrue(install_segment_token_cache(tok))
        long_seg = "x" * 9000 + "y"
        segs = [(long_seg, False), ("<s>", True), ("short", False)]
        first = tok._encode_chat_segments(segs)
        calls = tok.calls
        second = tok._encode_chat_segments(segs)
        self.assertEqual(first, ref._encode_chat_segments(segs))
        self.assertEqual(first, second)
        self.assertEqual(
            tok.calls - calls, 2
        )  # only the short segments are encoded again

    def test_allow_special_is_part_of_the_key(self):
        tok = _Tok()
        install_segment_token_cache(tok)
        s = "z" * 9000
        self.assertNotEqual(
            tok.tokenize_segment(s, allow_special=True),
            tok.tokenize_segment(s, allow_special=False),
        )

    def test_returned_list_is_a_copy(self):
        tok = _Tok()
        install_segment_token_cache(tok)
        s = "q" * 9000
        a = tok.tokenize_segment(s)
        a.append(-1)
        self.assertEqual(len(tok.tokenize_segment(s)), 9000)

    def test_eviction_bounds_tokens(self):
        c = SegmentTokenCache(
            lambda t, allow_special=False: list(t), min_chars=1, max_tokens=80
        )
        for i in range(20):
            c(str(i) * 10)
        self.assertLessEqual(c._tokens, 80)


if __name__ == "__main__":
    unittest.main()
