"""Exact per-segment token-id cache for tokenizers that encode chat prompts segment by segment.

Tokenizers such as Qwen4's ``Qwen4Tokenizer`` render a chat prompt into segments and encode each
segment on its own (``_encode_chat_segments`` -> ``tokenize_segment``), so the ids of a segment
depend only on its text and its ``allow_special`` flag. Agentic coding sessions resend the same
long segments every turn (a system prompt holding a repository, earlier tool outputs), and on a
400K-700K token context re-encoding them costs 90-170 ms of TTFT per turn. Caching the ids of long
segments by their exact text returns the identical ids from the same function, so outputs are
unchanged.

Gated by SGLANG_SEGMENT_TOKEN_CACHE; SGLANG_SEGMENT_TOKEN_CACHE_MIN_CHARS sets the shortest cached
segment and SGLANG_PROMPT_SEGMENT_CACHE_MAX_TOKENS bounds the cache.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


class SegmentTokenCache:
    def __init__(self, encode, min_chars: int, max_tokens: int):
        self._encode = encode
        self.min_chars = min_chars
        self.max_tokens = max_tokens
        self._entries: OrderedDict = OrderedDict()
        self._tokens = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def __call__(self, text, *, allow_special: bool = False):
        if not isinstance(text, str) or len(text) < self.min_chars:
            return self._encode(text, allow_special=allow_special)
        key = (allow_special, text)
        with self._lock:
            ids = self._entries.get(key)
            if ids is not None:
                self._entries.move_to_end(key)
                self.hits += 1
                return list(ids)
        ids = self._encode(text, allow_special=allow_special)
        if len(ids) <= self.max_tokens // 8:
            with self._lock:
                if key not in self._entries:
                    self._entries[key] = tuple(ids)
                    self._tokens += len(ids)
                    self.misses += 1
                    while self._tokens > self.max_tokens and self._entries:
                        _, old = self._entries.popitem(last=False)
                        self._tokens -= len(old)
        return ids


def install_segment_token_cache(tokenizer) -> bool:
    """Wrap ``tokenizer.tokenize_segment`` with an exact cache; returns whether it was installed."""
    if tokenizer is None or not envs.SGLANG_SEGMENT_TOKEN_CACHE.get():
        return False
    encode = getattr(tokenizer, "tokenize_segment", None)
    if encode is None or not hasattr(tokenizer, "_encode_chat_segments"):
        return False
    if isinstance(encode, SegmentTokenCache):
        return True
    tokenizer.tokenize_segment = SegmentTokenCache(
        encode,
        min_chars=envs.SGLANG_SEGMENT_TOKEN_CACHE_MIN_CHARS.get(),
        max_tokens=envs.SGLANG_PROMPT_SEGMENT_CACHE_MAX_TOKENS.get(),
    )
    logger.info("segment token cache installed on %s", type(tokenizer).__name__)
    return True
