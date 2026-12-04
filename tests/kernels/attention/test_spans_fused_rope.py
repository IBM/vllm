# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Spans: unified attention with RoPE fused onto (unrotated) cached keys must
match unified attention over keys rotated ahead of time."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.ops.triton_unified_attention import (
    MAX_3D_QUERY_LEN,
    unified_attention,
)

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="spans fused RoPE is CUDA-only"
)

DEVICE = "cuda"


def _cos_sin_cache(max_pos: int, rotary_dim: int, base: float = 10000.0):
    inv_freq = 1.0 / (
        base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim)
    )
    t = torch.arange(max_pos, dtype=torch.float)
    freqs = torch.outer(t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1)


def _rotate_neox(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)


def _run(q, k, v, cu_q, kv_lens, block_tables, max_q, max_kv, threshold, cs):
    num_q_heads, head_size = q.shape[1], q.shape[2]
    segments = 16
    rows = max(threshold * (max_q if max_q <= MAX_3D_QUERY_LEN else 1), 1)
    hp = next_power_of_2(head_size)
    out = torch.empty_like(q)
    unified_attention(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu_q,
        seqused_k=kv_lens,
        max_seqlen_q=max_q,
        max_seqlen_k=max_kv,
        softmax_scale=head_size**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=block_tables,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        seq_threshold_3D=threshold,
        num_par_softmax_segments=segments,
        softmax_segm_output=torch.empty(
            (rows, num_q_heads, segments, hp), dtype=torch.float32
        ),
        softmax_segm_max=torch.empty(
            (rows, num_q_heads, segments), dtype=torch.float32
        ),
        softmax_segm_expsum=torch.empty(
            (rows, num_q_heads, segments), dtype=torch.float32
        ),
        cos_sin_cache=cs,
    )
    return out


@pytest.mark.parametrize(
    "seq_lens",
    [
        [(1, 1328), (5, 18), (129, 463)],  # mixed prefill + decode
        [(1, 523), (1, 37), (1, 2011)],  # pure decode
        [(64, 64), (300, 300)],  # pure prefill
    ],
)
@pytest.mark.parametrize("num_heads", [(8, 8), (16, 4)])
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("seq_threshold_3D", [0, 8])
@pytest.mark.parametrize("cs_dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_fused_rope_matches_prerotated_keys(
    seq_lens, num_heads, head_size, seq_threshold_3D, cs_dtype
):
    torch.set_default_device(DEVICE)
    set_random_seed(0)
    dtype = torch.bfloat16
    block_size = 16
    num_q_heads, num_kv_heads = num_heads
    query_lens = [s[0] for s in seq_lens]
    kv_lens_list = [s[1] for s in seq_lens]
    max_q, max_kv = max(query_lens), max(kv_lens_list)
    blocks_per_seq = (max_kv + block_size - 1) // block_size
    num_blocks = len(seq_lens) * blocks_per_seq + 7

    # Unique physical blocks so each cached key has a single sequence position.
    block_tables = (
        torch.randperm(num_blocks - 1)[: len(seq_lens) * blocks_per_seq]
        .view(len(seq_lens), blocks_per_seq)
        .to(torch.int32)
    )

    q = torch.randn(sum(query_lens), num_q_heads, head_size, dtype=dtype)
    k_unrot = torch.randn(num_blocks, block_size, num_kv_heads, head_size, dtype=dtype)
    v = torch.randn_like(k_unrot)
    cu_q = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )
    kv_lens = torch.tensor(kv_lens_list, dtype=torch.int32)

    cs = _cos_sin_cache(max_kv + 64, head_size).to(cs_dtype)
    cs_f32 = cs.float()
    half = head_size // 2

    # Reference: rotate each cached key by its position in its sequence.
    k_rot = k_unrot.clone()
    for s in range(len(seq_lens)):
        for b in range(blocks_per_seq):
            phys = int(block_tables[s, b])
            pos = torch.arange(b * block_size, (b + 1) * block_size)
            cos = cs_f32[pos, :half][:, None, :]
            sin = cs_f32[pos, half:][:, None, :]
            k_rot[phys] = _rotate_neox(k_unrot[phys], cos, sin)

    args = (cu_q, kv_lens, block_tables, max_q, max_kv, seq_threshold_3D)
    ref = _run(q, k_rot, v, *args, cs=None)
    out = _run(q, k_unrot, v, *args, cs=cs)

    torch.testing.assert_close(out, ref, atol=2e-2, rtol=1e-2)


@torch.inference_mode()
def test_without_cos_sin_cache_is_unchanged():
    """cos_sin_cache=None must not rotate anything (default serving path)."""
    torch.set_default_device(DEVICE)
    set_random_seed(0)
    q = torch.randn(4, 8, 128, dtype=torch.bfloat16)
    k = torch.randn(8, 16, 8, 128, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    cu_q = torch.tensor([0, 4], dtype=torch.int32)
    kv_lens = torch.tensor([40], dtype=torch.int32)
    bt = torch.tensor([[3, 1, 6]], dtype=torch.int32)
    a = _run(q, k, v, cu_q, kv_lens, bt, 4, 40, 0, cs=None)
    cs_identity = torch.cat((torch.ones(64, 64), torch.zeros(64, 64)), dim=-1)
    b = _run(q, k, v, cu_q, kv_lens, bt, 4, 40, 0, cs=cs_identity)
    torch.testing.assert_close(a, b, atol=1e-2, rtol=1e-2)
