"""Fused peak condition kernel for template_matching.run_matching."""
import logging
import os

import torch
from torch.nn.functional import max_pool1d

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:  # pragma: no cover
    _HAVE_TRITON = False

_CHOICE = None
_CHOICE_SIG = None
_CONFIGS = [(256, 4), (512, 4), (128, 4), (1024, 8)]


if _HAVE_TRITON:

    @triton.jit
    def _cond_kernel(RAW_ptr, CMAX_ptr, MASK_ptr, NT, nt, Th2, EPS,
                     BLOCK: tl.constexpr, WIN: tl.constexpr):
        cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = cols < NT
        neg_inf = float('-inf')

        x = tl.load(RAW_ptr + cols, mask=valid, other=0.0)
        a = tl.maximum(x, 0.0)
        a = a * a
        a = tl.where((cols < nt) | (cols >= NT - nt), 0.0, a)

        m = tl.full((BLOCK,), neg_inf, tl.float32)
        for k in tl.static_range(WIN):
            kc = cols + k - nt
            inb = (kc >= 0) & (kc < NT)
            v = tl.load(RAW_ptr + kc, mask=inb, other=0.0)
            v = tl.maximum(v, 0.0)
            v = v * v
            v = tl.where((kc < nt) | (kc >= NT - nt), 0.0, v)
            m = tl.maximum(m, tl.where(inb, v, neg_inf))

        tl.store(CMAX_ptr + cols, m, mask=valid)
        res = (m > Th2) & (tl.abs(m - a) < EPS)
        tl.store(MASK_ptr + cols, res.to(tl.int8), mask=valid)


def _stock(raw, nt, Th2):
    c = torch.relu(raw)
    c = c * c
    c[:nt] = 0
    c[-nt:] = 0
    cmax = max_pool1d(c.view(1, 1, -1), 2 * nt + 1, stride=1, padding=nt)[0, 0]
    return cmax, (cmax > Th2) & (torch.abs(cmax - c) < 1e-9)


def _eligible(raw, nt):
    if raw.device.type != 'cuda' or raw.dtype != torch.float32:
        return False
    return raw.dim() == 1 and raw.stride(0) == 1 and raw.numel() >= 2 * nt + 1


def _run(raw, cmax, mask, nt, Th2, cfg):
    BLOCK, num_warps = cfg
    NT = raw.numel()
    _cond_kernel[(triton.cdiv(NT, BLOCK),)](
        raw, cmax, mask, NT, nt, float(Th2), 1e-9,
        BLOCK=BLOCK, WIN=2 * nt + 1, num_warps=num_warps
    )


def peak_condition(raw, nt, Th2):
    """Return `(cmax, mask)` for one peel, fused where provably bit-identical."""
    global _CHOICE, _CHOICE_SIG

    if not _HAVE_TRITON or os.environ.get('KILOSORT_NO_PEEL_COND'):
        _CHOICE = False
        return _stock(raw, nt, Th2)
    if not _eligible(raw, nt):
        return _stock(raw, nt, Th2)

    sig = (raw.device, int(nt))
    if sig != _CHOICE_SIG:
        _CHOICE = None
        _CHOICE_SIG = sig

    if _CHOICE is False:
        return _stock(raw, nt, Th2)
    if _CHOICE is not None:
        cmax = torch.empty_like(raw)
        mask = torch.empty(raw.shape, dtype=torch.bool, device=raw.device)
        _run(raw, cmax, mask, nt, Th2, _CHOICE)
        return cmax, mask

    ref_cmax, ref_mask = _stock(raw, nt, Th2)
    cmax = torch.empty_like(raw)
    mask = torch.empty(raw.shape, dtype=torch.bool, device=raw.device)
    for cfg in _CONFIGS:
        try:
            _run(raw, cmax, mask, nt, Th2, cfg)
            ok = (torch.equal(cmax.view(torch.int32), ref_cmax.view(torch.int32))
                  and torch.equal(mask, ref_mask))
        except Exception:
            continue
        if ok:
            _CHOICE = cfg
            logger.info(f'fused peel cond enabled: config {cfg}')
            return cmax, mask

    _CHOICE = False
    return ref_cmax, ref_mask
