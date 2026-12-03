"""Fused spike-store kernel for template_matching.run_matching."""
import logging
import os

import torch

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:  # pragma: no cover
    _HAVE_TRITON = False

_CHOICE = None
BLOCK = 128


if _HAVE_TRITON:

    @triton.jit
    def _store_kernel(IX_ptr, IMAX_ptr, B_ptr, S_ptr, CMAX_ptr,
                      ST_ptr, AMPS_ptr, TH_ptr, IY_ptr,
                      k, nsp, sB0, sST0,
                      BLOCK: tl.constexpr):
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = off < nsp
        ix = tl.load(IX_ptr + off, mask=m, other=0)
        iy = tl.load(IMAX_ptr + ix, mask=m, other=0)
        tl.store(IY_ptr + off, iy, mask=m)

        row = (k + off).to(tl.int64)
        tl.store(ST_ptr + row * sST0, ix, mask=m)
        tl.store(ST_ptr + row * sST0 + 1, iy, mask=m)

        b = tl.load(B_ptr + iy.to(tl.int64) * sB0 + ix, mask=m, other=0.0)
        sv = tl.load(S_ptr + iy, mask=m, other=0.0)
        tl.store(AMPS_ptr + row, b * sv, mask=m)

        c = tl.load(CMAX_ptr + ix, mask=m, other=0.0)
        tl.store(TH_ptr + row, tl.math.sqrt_rn(c), mask=m)


def _stock(st, amps, th_amps, k, iX, imax, B, s, cmax):
    nsp = iX.shape[0]
    iY = imax[iX]
    st[k:k + nsp, 0] = iX[:, 0]
    st[k:k + nsp, 1] = iY[:, 0]
    amps[k:k + nsp] = B[iY, iX] * s[iY]
    th_amps[k:k + nsp] = cmax[iX[:, 0], None] ** 0.5
    return iY


def _eligible(st, amps, th_amps, iX, imax, B, s, cmax):
    if not (st.is_cuda and st.dtype == torch.int64):
        return False
    if amps.dtype != torch.float32 or th_amps.dtype != torch.float32:
        return False
    if B.dtype != torch.float32 or s.dtype != torch.float32:
        return False
    if cmax.dtype != torch.float32 or iX.dtype != torch.int64 or imax.dtype != torch.int64:
        return False
    if amps.stride(0) != 1 or th_amps.stride(0) != 1 or st.stride(1) != 1:
        return False
    if iX.dim() != 2 or iX.shape[1] != 1 or iX.stride(0) != 1:
        return False
    return B.stride(1) == 1 and s.stride(0) == 1 and cmax.stride(0) == 1


def _run(st, amps, th_amps, k, iX, imax, B, s, cmax, iY):
    nsp = iX.shape[0]
    _store_kernel[(triton.cdiv(nsp, BLOCK),)](
        iX, imax, B, s, cmax, st, amps, th_amps, iY,
        k, nsp, B.stride(0), st.stride(0),
        BLOCK=BLOCK, num_warps=4
    )


def store_spikes(st, amps, th_amps, k, iX, imax, B, s, cmax):
    """Write one peel's spikes into `st`, `amps`, `th_amps` and return `iY`."""
    global _CHOICE

    if not _HAVE_TRITON or os.environ.get('KILOSORT_NO_PEEL_STORE'):
        _CHOICE = False
        return _stock(st, amps, th_amps, k, iX, imax, B, s, cmax)
    if not _eligible(st, amps, th_amps, iX, imax, B, s, cmax) or _CHOICE is False:
        return _stock(st, amps, th_amps, k, iX, imax, B, s, cmax)

    nsp = iX.shape[0]
    iY = torch.empty_like(iX)
    if _CHOICE is not None:
        _run(st, amps, th_amps, k, iX, imax, B, s, cmax, iY)
        return iY

    ref_iY = imax[iX]
    ref_st = torch.stack((iX[:, 0], ref_iY[:, 0]), dim=1)
    ref_amps = B[ref_iY, iX] * s[ref_iY]
    ref_th = cmax[iX[:, 0], None] ** 0.5
    try:
        _run(st, amps, th_amps, k, iX, imax, B, s, cmax, iY)
        ok = (torch.equal(iY, ref_iY)
              and torch.equal(st[k:k + nsp], ref_st)
              and torch.equal(amps[k:k + nsp].view(torch.int32), ref_amps.view(torch.int32))
              and torch.equal(th_amps[k:k + nsp].view(torch.int32), ref_th.view(torch.int32)))
    except Exception:
        ok = False

    if ok:
        _CHOICE = True
        logger.info(f'fused peel store enabled ({nsp} spikes)')
        return iY

    _CHOICE = False
    return _stock(st, amps, th_amps, k, iX, imax, B, s, cmax)
