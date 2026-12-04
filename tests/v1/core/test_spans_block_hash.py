# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Spans: blocks starting with the PLUS token hash independently of their
prefix, so a span's cached KV can be reused at any position (fan-in)."""

import pytest

from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import hash_block_tokens

PLUS = 10


@pytest.fixture
def spans_env(monkeypatch):
    monkeypatch.setenv("VLLM_V1_SPANS_ENABLED", "True")
    monkeypatch.setenv("VLLM_V1_SPANS_TOKEN_PLUS", str(PLUS))
    kv_cache_utils.init_none_hash(sha256)


def test_plus_block_ignores_parent(spans_env):
    span = [PLUS, 1, 2, 3]
    parent_a = hash_block_tokens(sha256, None, [7, 7, 7, 7])
    parent_b = hash_block_tokens(sha256, None, [8, 8, 8, 8])
    assert hash_block_tokens(sha256, parent_a, span) == hash_block_tokens(
        sha256, parent_b, span
    )


def test_non_plus_block_keeps_parent(spans_env):
    block = [5, 1, 2, 3]
    parent_a = hash_block_tokens(sha256, None, [7, 7, 7, 7])
    parent_b = hash_block_tokens(sha256, None, [8, 8, 8, 8])
    assert hash_block_tokens(sha256, parent_a, block) != hash_block_tokens(
        sha256, parent_b, block
    )


def test_spans_disabled_keeps_parent(monkeypatch):
    monkeypatch.setenv("VLLM_V1_SPANS_ENABLED", "False")
    kv_cache_utils.init_none_hash(sha256)
    span = [PLUS, 1, 2, 3]
    parent_a = hash_block_tokens(sha256, None, [7, 7, 7, 7])
    parent_b = hash_block_tokens(sha256, None, [8, 8, 8, 8])
    assert hash_block_tokens(sha256, parent_a, span) != hash_block_tokens(
        sha256, parent_b, span
    )


def test_missing_plus_token_raises(monkeypatch):
    monkeypatch.setenv("VLLM_V1_SPANS_ENABLED", "True")
    monkeypatch.setenv("VLLM_V1_SPANS_TOKEN_PLUS", "-1")
    kv_cache_utils.init_none_hash(sha256)
    with pytest.raises(ValueError, match="span separator token undefined"):
        hash_block_tokens(sha256, None, [1, 2, 3, 4])
