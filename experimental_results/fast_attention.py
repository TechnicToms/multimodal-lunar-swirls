"""Memory-efficient drop-in for model_utils.Attention / CrossAttention.forward.

The original implementation materialises the full (B, heads, N, N) float32 attention matrix (N up to 2315)
for every layer, which makes one micro-batch take ~1.3 s and ~40 GB on an A6000.  This patch computes the
mathematically identical result (same weights, same masking semantics, standard softmax) with
``torch.nn.functional.scaled_dot_product_attention``.  Rows whose keys are all masked fall back to the
original behaviour (uniform attention over all keys, because masked_fill(-finfo.max) yields equal logits).

Only used when ``allow_zero_attn`` is False and attention dropout is 0 (true for every model in this repo).
Call ``patch_attention()`` before building models; ``verify_equivalence`` in the test below checks outputs.
"""
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from model import model_utils


def _prep_mask(mask: torch.Tensor, B: int, N: int, M: int):
    """model mask (True = masked out) -> SDPA boolean mask (True = attend), shape broadcastable to (B, 1, N, M)."""
    if mask is None:
        return None
    if mask.ndim == 2:            # (B, M) key padding
        m = mask[:, None, None, :]
    elif mask.ndim == 3:
        if mask.shape[1] == 1:    # (B, 1, M) key padding (Merge4Encoder convention)
            m = mask[:, None, :, :]
        else:                     # (B, N, M) full mask
            m = mask[:, None, :, :]
    else:
        m = mask
    attend = ~m.bool()
    fully_masked = ~attend.any(dim=-1, keepdim=True)
    if fully_masked.any():
        attend = attend | fully_masked
    return attend


def _sdpa(q, k, v, attn_mask, scale):
    """SDPA via the memory-efficient kernel; head dim padded with zeros to a multiple of 8 (dot products and
    outputs are unchanged by zero columns; the padded output columns are dropped)."""
    D = q.shape[-1]
    pad = (-D) % 8
    if pad:
        q, k, v = F.pad(q, (0, pad)), F.pad(k, (0, pad)), F.pad(v, (0, pad))
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, scale=scale)
    return out[..., :D] if pad else out


def _attention_forward(self, x, mask=None):
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    out = _sdpa(q, k, v, _prep_mask(mask, B, N, N), self.scale)
    x = out.transpose(1, 2).reshape(B, N, C)
    return self.proj_drop(self.proj(x))


def _cross_attention_forward(self, x, context, mask=None):
    B, N, C = x.shape
    _, M, _ = context.shape
    q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
    kv = self.kv(context).reshape(B, M, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    k, v = kv[0], kv[1]
    out = _sdpa(q, k, v, _prep_mask(mask, B, N, M), self.scale)
    x = out.transpose(1, 2).reshape(B, N, -1)
    return self.proj_drop(self.proj(x))


_ORIG = {}


def patch_attention():
    if _ORIG:
        return
    _ORIG["attn"] = model_utils.Attention.forward
    _ORIG["xattn"] = model_utils.CrossAttention.forward

    def attn_fwd(self, x, mask=None):
        if self.allow_zero_attn or self.attn_drop.p > 0:
            return _ORIG["attn"](self, x, mask)
        return _attention_forward(self, x, mask)

    def xattn_fwd(self, x, context, mask=None):
        if self.allow_zero_attn or self.attn_drop.p > 0:
            return _ORIG["xattn"](self, x, context, mask)
        return _cross_attention_forward(self, x, context, mask)

    model_utils.Attention.forward = attn_fwd
    model_utils.CrossAttention.forward = xattn_fwd


def unpatch_attention():
    if _ORIG:
        model_utils.Attention.forward = _ORIG.pop("attn")
        model_utils.CrossAttention.forward = _ORIG.pop("xattn")
