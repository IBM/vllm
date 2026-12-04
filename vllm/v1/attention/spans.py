# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers for spans (block-attention).

With ``VLLM_V1_SPANS_ENABLED=True``, keys are written to the KV cache
*unrotated* and RoPE is applied to them inside the Triton unified-attention
kernel, using each key's current position in the sequence. This lets cached
span blocks be reused ("repositioned") at a different offset.

The attention kernel needs the rotary ``cos_sin_cache`` of the layer it is
serving. Instead of threading it through every attention-metadata builder, we
bind each attention layer to its sibling rotary embedding once, after model
load, and read the cache from the layer at forward time.
"""

import torch
from torch import nn

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

_ROTARY_ATTR = "_spans_rotary_emb"


def bind_spans_rotary_embeddings(model: nn.Module) -> None:
    """Attach each attention layer to its sibling ``rotary_emb``.

    Expects the common ``self_attn.{attn, rotary_emb}`` layout used by
    decoder models. No-op unless spans are enabled.
    """
    if not envs.VLLM_V1_SPANS_ENABLED:
        return

    # Local imports to avoid import cycles at module load.
    from vllm.model_executor.layers.attention import Attention
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
    from vllm.v1.attention.backend import AttentionType

    num_bound = 0
    for name, module in model.named_modules():
        attn = getattr(module, "attn", None)
        rope = getattr(module, "rotary_emb", None)
        if not isinstance(attn, Attention) or not isinstance(rope, RotaryEmbedding):
            continue
        if attn.attn_type != AttentionType.DECODER:
            raise NotImplementedError(
                f"Spans only supports decoder attention; layer {name!r} has "
                f"attn_type={attn.attn_type}."
            )
        if not rope.is_neox_style or rope.rotary_dim != rope.head_size:
            raise NotImplementedError(
                f"Spans requires neox-style RoPE over the full head dim; layer "
                f"{name!r} has is_neox_style={rope.is_neox_style}, "
                f"rotary_dim={rope.rotary_dim}, head_size={rope.head_size}."
            )
        # Plain attribute (not a submodule) so state_dict / named_modules are
        # unaffected.
        attn.__dict__[_ROTARY_ATTR] = rope
        num_bound += 1

    if num_bound == 0:
        raise RuntimeError(
            "VLLM_V1_SPANS_ENABLED is set but no attention layer with a sibling "
            "rotary_emb was found; this model is not supported by spans."
        )
    logger.info("Spans: bound %d attention layers to their RoPE caches.", num_bound)


def get_spans_cos_sin_cache(layer: nn.Module) -> torch.Tensor | None:
    """The cos/sin cache to fuse into attention for ``layer``, or None."""
    if not envs.VLLM_V1_SPANS_ENABLED:
        return None
    rope = layer.__dict__.get(_ROTARY_ATTR)
    if rope is None:
        raise RuntimeError(
            "Spans is enabled but this attention layer has no bound rotary "
            "embedding; bind_spans_rotary_embeddings() was not called."
        )
    return rope.cos_sin_cache
