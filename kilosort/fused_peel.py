"""Fused live-tile scatter-subtract for template_matching.run_matching."""
import logging
import os
import weakref

import torch

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception as _e:  # pragma: no cover
    _HAVE_TRITON = False
    _TRITON_ERR = _e

_CHOICE = None
_LUT_CHOICE = None
BLOCK_R = 8
_LUT_CACHE = {}


if _HAVE_TRITON:

    @triton.jit
    def _scatter_sub_kernel(
            OUT_ptr, SRC_ptr, POS_ptr, YI_ptr, AMP_ptr,
            n_row, n_t, off0, NT,
            sO0, sO1,
            sS_y, sS_r, sS_t,
            sP, sY, sA,
            BLOCK_R: tl.constexpr, BLOCK_T: tl.constexpr):
        s = tl.program_id(0).to(tl.int64)
        offs_r = (tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
        offs_t = tl.arange(0, BLOCK_T).to(tl.int64)
        mask = (offs_r[:, None] < n_row) & (offs_t[None, :] < n_t)

        p = tl.load(POS_ptr + s * sP).to(tl.int64)
        y = tl.load(YI_ptr + s * sY).to(tl.int64)
        a = tl.load(AMP_ptr + s * sA)

        src = tl.load(SRC_ptr + y * sS_y + offs_r[:, None] * sS_r + offs_t[None, :] * sS_t,
                      mask=mask, other=0.0)
        col = p + off0 + offs_t
        cmask = mask & ((col[None, :] >= 0) & (col[None, :] < NT))
        out_ptr = OUT_ptr + offs_r[:, None] * sO0 + col[None, :] * sO1

        v = a * src
        o = tl.load(out_ptr, mask=cmask, other=0.0)
        tl.store(out_ptr, o - v, mask=cmask)

    @triton.jit
    def _scatter_sub_lut_kernel(
            OUT_ptr, SRC_ptr, POS_ptr, YI_ptr, AMP_ptr,
            LUT_ptr, NLIVE_ptr,
            n_row, n_t, off0, NT, sLUT,
            sO0, sO1,
            sS_y, sS_r, sS_t,
            sP, sY, sA,
            BLOCK_R: tl.constexpr, BLOCK_T: tl.constexpr):
        s = tl.program_id(0).to(tl.int64)
        k = tl.program_id(1)
        y = tl.load(YI_ptr + s * sY).to(tl.int64)
        if k < tl.load(NLIVE_ptr + y):
            tile = tl.load(LUT_ptr + y * sLUT + k).to(tl.int64)
            offs_r = tile * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
            offs_t = tl.arange(0, BLOCK_T).to(tl.int64)
            mask = (offs_r[:, None] < n_row) & (offs_t[None, :] < n_t)

            p = tl.load(POS_ptr + s * sP).to(tl.int64)
            a = tl.load(AMP_ptr + s * sA)
            src = tl.load(SRC_ptr + y * sS_y + offs_r[:, None] * sS_r + offs_t[None, :] * sS_t,
                          mask=mask, other=0.0)

            col = p + off0 + offs_t
            cmask = mask & ((col[None, :] >= 0) & (col[None, :] < NT))
            out_ptr = OUT_ptr + offs_r[:, None] * sO0 + col[None, :] * sO1

            v = a * src
            o = tl.load(out_ptr, mask=cmask, other=0.0)
            tl.store(out_ptr, o - v, mask=cmask)


def _build_tile_lut(src, block_r):
    """Live-tile table for `src[y, r, t]` where live == not bitwise all +0.0."""
    n_y, n_row, n_t = src.shape
    n_tiles = (n_row + block_r - 1) // block_r
    pad = n_tiles * block_r - n_row

    live_r = torch.empty((n_y, n_row), dtype=torch.bool, device=src.device)
    step = max(1, (1 << 22) // max(n_row * n_t, 1))
    for i in range(0, n_y, step):
        live_r[i:i + step] = (src[i:i + step].view(torch.int32) != 0).any(-1)

    if pad:
        live_r = torch.nn.functional.pad(live_r, (0, pad))
    live = live_r.view(n_y, n_tiles, block_r).any(-1)
    n_live = live.sum(1).to(torch.int32)
    maxt = int(n_live.max())
    order = torch.argsort(live.to(torch.int8), dim=1, descending=True, stable=True)
    return order[:, :maxt].contiguous().to(torch.int32), n_live, maxt


def _get_tile_lut(src, block_r=None):
    block_r = BLOCK_R if block_r is None else block_r
    base = src._base if src._base is not None else src
    key = (id(base), int(block_r))
    sig = (tuple(src.shape), tuple(src.stride()), src.storage_offset(), int(block_r))
    ent = _LUT_CACHE.get(key)
    if ent is not None:
        ref, ver, ent_sig, lut = ent
        if ref() is base and ver == base._version and ent_sig == sig:
            return lut
    lut = _build_tile_lut(src, block_r)
    try:
        _LUT_CACHE[key] = (weakref.ref(base), base._version, sig, lut)
        weakref.finalize(base, _LUT_CACHE.pop, key, None)
    except TypeError:  # pragma: no cover
        pass
    return lut


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _scatter_sub(out, src, pos, yi, amp, off0):
    n_spk = pos.shape[0]
    if n_spk == 0:
        return
    n_row, n_t = src.shape[1], src.shape[2]
    _scatter_sub_kernel[(n_spk, triton.cdiv(n_row, BLOCK_R))](
        out, src, pos, yi, amp,
        n_row, n_t, off0, out.shape[1],
        out.stride(0), out.stride(1),
        src.stride(0), src.stride(1), src.stride(2),
        pos.stride(0), yi.stride(0), amp.stride(0),
        BLOCK_R=BLOCK_R, BLOCK_T=_next_pow2(n_t),
        num_warps=4, num_stages=1, enable_fp_fusion=False
    )


def _scatter_sub_lut(out, src, pos, yi, amp, off0):
    n_spk = pos.shape[0]
    if n_spk == 0:
        return
    tile_lut, n_live, maxt = _get_tile_lut(src)
    if maxt == 0:
        return
    n_row, n_t = src.shape[1], src.shape[2]
    _scatter_sub_lut_kernel[(n_spk, maxt)](
        out, src, pos, yi, amp, tile_lut, n_live,
        n_row, n_t, off0, out.shape[1], tile_lut.stride(0),
        out.stride(0), out.stride(1),
        src.stride(0), src.stride(1), src.stride(2),
        pos.stride(0), yi.stride(0), amp.stride(0),
        BLOCK_R=BLOCK_R, BLOCK_T=_next_pow2(n_t),
        num_warps=4, num_stages=1, enable_fp_fusion=False
    )


def phases_disjoint(pos_all, nt):
    if pos_all.numel() < 3:
        return torch.ones((), dtype=torch.bool, device=pos_all.device)
    d = torch.diff(pos_all)
    return (d[:-1] + d[1:]).min() > 2 * nt


def _stock_phase(Xres, B, iX, iY, amp, U_time, ctc, tiwave, trange, j, n):
    waves = U_time[iY[j::n, 0]].permute(1, 0, 2)
    Xres[:, iX[j::n] + tiwave] -= amp[j::n] * waves
    B[:, iX[j::n] + trange] -= amp[j::n] * ctc[:, iY[j::n, 0], :]


def _fused_phase(Xres, B, iX, iY, amp, U_time, ctc_p, nt, j, n):
    pos, yi, a = iX[j::n, 0], iY[j::n, 0], amp[j::n, 0]
    _scatter_sub(Xres, U_time, pos, yi, a, -(nt // 2))
    _scatter_sub(B, ctc_p, pos, yi, a, -nt)


def _lut_phase(Xres, B, iX, iY, amp, U_time, ctc_p, nt, j, n):
    pos, yi, a = iX[j::n, 0], iY[j::n, 0], amp[j::n, 0]
    _scatter_sub_lut(Xres, U_time, pos, yi, a, -(nt // 2))
    _scatter_sub_lut(B, ctc_p, pos, yi, a, -nt)


def _eligible(Xres, B, U_time, ctc, iX):
    if not _HAVE_TRITON or os.environ.get('KILOSORT_NO_FUSED_PEEL'):
        return False
    return (Xres.is_cuda and Xres.dtype == torch.float32
            and B.dtype == torch.float32 and U_time.dtype == torch.float32
            and ctc.dtype == torch.float32 and iX.dtype == torch.int64)


def peel_subtract(Xres, B, iX, iY, amp, U_time, ctc, ctc_p, tiwave, trange, nt, n=2):
    """Apply one peel's subtractions to `Xres` and `B`, fused where provably safe."""
    global _CHOICE, _LUT_CHOICE

    if _CHOICE is False or not _eligible(Xres, B, U_time, ctc, iX):
        if _CHOICE is None and (not _HAVE_TRITON or os.environ.get('KILOSORT_NO_FUSED_PEEL')):
            _CHOICE = False
        for j in range(n):
            _stock_phase(Xres, B, iX, iY, amp, U_time, ctc, tiwave, trange, j, n)
        return False

    disjoint, amp_pos = torch.stack((phases_disjoint(iX[:, 0], nt), (amp > 0).all())).tolist()

    if _CHOICE is None:
        if not disjoint:
            for j in range(n):
                _stock_phase(Xres, B, iX, iY, amp, U_time, ctc, tiwave, trange, j, n)
            return False
        Xs, Bs = Xres.clone(), B.clone()
        for j in range(n):
            _stock_phase(Xs, Bs, iX, iY, amp, U_time, ctc, tiwave, trange, j, n)
        for j in range(n):
            _fused_phase(Xres, B, iX, iY, amp, U_time, ctc_p, nt, j, n)
        ok = (torch.equal(Xres.view(torch.int32), Xs.view(torch.int32))
              and torch.equal(B.view(torch.int32), Bs.view(torch.int32)))
        if ok:
            _CHOICE = True
            logger.info(f'fused peel enabled: bit-identical on first phase ({Xres.numel() + B.numel():,} elements)')
        else:
            _CHOICE = False
            Xres.copy_(Xs)
            B.copy_(Bs)
            logger.info('fused peel disabled: using stock subtract')
        del Xs, Bs
        return False

    if _LUT_CHOICE is None and os.environ.get('KILOSORT_NO_PEEL_LUT'):
        _LUT_CHOICE = False
    use_lut = disjoint and amp_pos and _LUT_CHOICE is not False

    if use_lut and _LUT_CHOICE is None:
        Xs, Bs = Xres.clone(), B.clone()
        _fused_phase(Xs, Bs, iX, iY, amp, U_time, ctc_p, nt, 0, n)
        _lut_phase(Xres, B, iX, iY, amp, U_time, ctc_p, nt, 0, n)
        ok = (torch.equal(Xres.view(torch.int32), Xs.view(torch.int32))
              and torch.equal(B.view(torch.int32), Bs.view(torch.int32)))
        if ok:
            _LUT_CHOICE = True
            logger.info('fused peel live-tile LUT enabled')
        else:
            _LUT_CHOICE = False
            Xres.copy_(Xs)
            B.copy_(Bs)
            _fused_phase(Xres, B, iX, iY, amp, U_time, ctc_p, nt, 0, n)
        del Xs, Bs
        for j in range(1, n):
            if _LUT_CHOICE:
                _lut_phase(Xres, B, iX, iY, amp, U_time, ctc_p, nt, j, n)
            else:
                _fused_phase(Xres, B, iX, iY, amp, U_time, ctc_p, nt, j, n)
        return bool(disjoint and amp_pos)

    for j in range(n):
        if not disjoint:
            _stock_phase(Xres, B, iX, iY, amp, U_time, ctc, tiwave, trange, j, n)
        elif use_lut and _LUT_CHOICE:
            _lut_phase(Xres, B, iX, iY, amp, U_time, ctc_p, nt, j, n)
        else:
            _fused_phase(Xres, B, iX, iY, amp, U_time, ctc_p, nt, j, n)
    return bool(disjoint and amp_pos)
