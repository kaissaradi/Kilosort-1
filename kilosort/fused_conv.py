"""Bit-identical same-padded 1-D convolution kernel for small filter banks."""
import logging
import os

import torch
from torch.nn.functional import conv1d

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:  # pragma: no cover
    _HAVE_TRITON = False

_CONFIGS = ((1024, 8), (512, 4), (256, 4))
_CHOICE = {}


if _HAVE_TRITON:

    @triton.jit
    def _conv_same_kernel(X_ptr, W_ptr, Out_ptr, NT, sX0, sW0, sO0, sO1,
                          NTAP: tl.constexpr, NO: tl.constexpr,
                          NO_P: tl.constexpr, BLOCK: tl.constexpr):
        c = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        tm = t < NT
        oo = tl.arange(0, NO_P)
        om = oo < NO
        pad = NTAP // 2
        xrow = X_ptr + c * sX0
        acc = tl.zeros((NO_P, BLOCK), tl.float32)
        for k in tl.static_range(NTAP):
            src = t + (k - pad)
            x = tl.load(xrow + src, mask=tm & (src >= 0) & (src < NT), other=0.0)
            w = tl.load(W_ptr + oo * sW0 + k, mask=om, other=0.0)
            acc = acc + w[:, None] * x[None, :]
        tl.store(Out_ptr + c * sO0 + oo[:, None].to(tl.int64) * sO1 + t[None, :],
                 acc, mask=om[:, None] & tm[None, :])


def _stock(X, W):
    return conv1d(X.unsqueeze(1), W.unsqueeze(1), padding=W.shape[1] // 2)


def _run(X, W, cfg):
    block, nw = cfg
    C, NT = X.shape
    NO, NTAP = W.shape
    out = torch.empty((C, NO, NT), dtype=torch.float32, device=X.device)
    _conv_same_kernel[(C, triton.cdiv(NT, block))](
        X, W, out, NT, X.stride(0), W.stride(0), out.stride(0), out.stride(1),
        NTAP=NTAP, NO=NO, NO_P=triton.next_power_of_2(NO), BLOCK=block, num_warps=nw
    )
    return out


def _eligible(X, W):
    if not _HAVE_TRITON or os.environ.get('KILOSORT_NO_FUSED_CONV'):
        return False
    if not (X.is_cuda and W.is_cuda and X.device == W.device):
        return False
    if X.dtype != torch.float32 or W.dtype != torch.float32:
        return False
    if X.dim() != 2 or W.dim() != 2 or X.stride(1) != 1:
        return False
    return W.is_contiguous() and W.shape[1] % 2 == 1 and W.shape[0] <= 64


def conv1d_same(X, W):
    """Bit-identical Triton equivalent of `conv1d(X.unsqueeze(1), W.unsqueeze(1), padding=nt//2)`."""
    if not _eligible(X, W):
        return _stock(X, W)
    sig = (X.device, tuple(X.shape), tuple(W.shape),
           torch.are_deterministic_algorithms_enabled(),
           torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
           torch.backends.cudnn.allow_tf32, torch.backends.cudnn.enabled)
    cfg = _CHOICE.get(sig)
    if cfg is False:
        return _stock(X, W)
    if cfg is not None:
        return _run(X, W, cfg)
    ref = _stock(X, W)
    for c in _CONFIGS:
        try:
            out = _run(X, W, c)
            ok = torch.equal(out.view(torch.int32), ref.view(torch.int32))
        except Exception:
            continue
        if ok:
            _CHOICE[sig] = c
            logger.info(f'fused conv enabled for X {tuple(X.shape)}, W {tuple(W.shape)}: config {c}')
            return ref
    _CHOICE[sig] = False
    return ref
