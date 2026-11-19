"""conv1d(X.unsqueeze(1), W.unsqueeze(1), padding=W.shape[1] // 2) as one Triton kernel.

Both detection stages start each batch with this convolution: X (n_chan, NT)
against a small filter bank W (n_filters, nt) -- the universal templates
(10 x 61) in spikedetect.template_match and the PCs (6 x 61) in
template_matching.matching_projection. cuDNN runs it as implicit_convolve_sgemm
at 8.0-9.0 ms per batch at 519 x 10122 (RTX A2000); it is ~3.2 GFLOP.

BIT-IDENTITY. Each output is sum_k W[o, k] * X[c, t + k - nt//2] with zero
padding outside [0, NT). Modelled against cuDNN on real batches of
20260505A/data019: one FMA chain over the taps in ascending k, starting from
zero, reproduces every output bit for bit (8 batches, both filter banks, all
block sizes tried); reversed order or any split of the taps into partial sums
matches only 17-24% of outputs. The kernel emits that chain.

Not trusted: which algorithm cuDNN uses depends on shapes, the cuDNN build and
the determinism flags. `conv1d_same` compares the kernel with cuDNN bit for bit
on the first call for each input signature, and uses it for that signature
only if equal; otherwise it calls cuDNN for the rest of the process.
KILOSORT_NO_FUSED_CONV=1 (check-only) always calls cuDNN.

Measured (ms per batch, cuDNN -> this kernel): templates 8.5-9.6 -> 2.2-2.7,
PCs 8.0-9.0 -> 1.5-2.0.
"""
import logging
import os

import torch
from torch.nn.functional import conv1d

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:  # pragma: no cover - depends on the install
    _HAVE_TRITON = False

_CONFIGS = ((1024, 8), (512, 4), (256, 4))
# signature -> config, or False for "use cuDNN"
_CHOICE = {}


if _HAVE_TRITON:

    @triton.jit
    def _conv_same_kernel(X_ptr, W_ptr, Out_ptr, NT, sX0, sW0, sO0, sO1,
                          NTAP: tl.constexpr, NO: tl.constexpr,
                          NO_P: tl.constexpr, BLOCK: tl.constexpr):
        c = tl.program_id(0)
        t = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        tm = t < NT
        oo = tl.arange(0, NO_P)
        om = oo < NO
        pad = NTAP // 2
        xrow = X_ptr + c.to(tl.int64) * sX0
        acc = tl.zeros((NO_P, BLOCK), tl.float32)
        for k in tl.static_range(NTAP):
            src = t + (k - pad)
            x = tl.load(xrow + src, mask=tm & (src >= 0) & (src < NT), other=0.0)
            w = tl.load(W_ptr + oo * sW0 + k, mask=om, other=0.0)
            acc = acc + w[:, None] * x[None, :]
        tl.store(Out_ptr + c.to(tl.int64) * sO0 + oo[:, None] * sO1 + t[None, :],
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
        NTAP=NTAP, NO=NO, NO_P=triton.next_power_of_2(NO), BLOCK=block,
        num_warps=nw)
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
    if not W.is_contiguous() or W.shape[1] % 2 != 1 or W.shape[0] > 64:
        return False
    return True


def conv1d_same(X, W):
    """conv1d(X.unsqueeze(1), W.unsqueeze(1), padding=W.shape[1] // 2).

    X: (n_chan, NT) float32, W: (n_filters, nt) float32 with nt odd.
    Returns (n_chan, n_filters, NT), the same tensor bit for bit.
    """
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
        except Exception as e:
            logger.debug(f'fused conv config {c} failed to run: {e}')
            continue
        if ok:
            _CHOICE[sig] = c
            logger.info(f'fused conv enabled for X {tuple(X.shape)}, W '
                        f'{tuple(W.shape)}: bit-identical to cuDNN, config {c}')
            return ref
    _CHOICE[sig] = False
    logger.info(f'fused conv disabled for X {tuple(X.shape)}, W '
                f'{tuple(W.shape)}: not bit-identical to cuDNN here')
    return ref
