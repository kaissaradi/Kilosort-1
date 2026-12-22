"""Fused Van Herk time-pool + compact neighbour-last peak extraction for spikedetect."""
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

_PEAKS_NBR_CONFIGS = (((16, 4), (128, 2)), ((8, 4), (128, 2)), ((8, 4), (64, 1)))
_PEAKS_NBR_CHOICE = None
_PEAKS_NBR_SIG = None


if _HAVE_TRITON:

    @triton.jit
    def _max_op(a, b):
        return tl.maximum(a, b)

    @triton.jit
    def _time_pool_vanherk_kernel(
            As_ptr, P_ptr, s_row, NT, nt, nt0,
            WIN: tl.constexpr, W_P: tl.constexpr, B_SEG: tl.constexpr):
        """O(1)-per-element sliding max over [m - nt0, m + nt0] via Van Herk scans."""
        r = tl.program_id(0)
        seg0 = tl.program_id(1) * B_SEG
        base = r.to(tl.int64) * s_row

        s = tl.arange(0, B_SEG)[:, None]
        k = tl.arange(0, W_P)[None, :]
        valid_k = k < WIN
        out_c = (seg0 + s) * WIN + k

        c_l = out_c - nt0
        inb_l = valid_k & (c_l >= 0) & (c_l < NT)
        vl = tl.load(As_ptr + base + c_l, mask=inb_l, other=float('-inf'))
        vl = tl.where(inb_l & ((c_l < nt) | (c_l >= NT - nt)), 0.0, vl)
        vl = tl.where(valid_k, vl, float('-inf'))
        suf = tl.associative_scan(vl, axis=1, combine_fn=_max_op, reverse=True)

        c_r = out_c + nt0
        inb_r = valid_k & (c_r >= 0) & (c_r < NT)
        vr = tl.load(As_ptr + base + c_r, mask=inb_r, other=float('-inf'))
        vr = tl.where(inb_r & ((c_r < nt) | (c_r >= NT - nt)), 0.0, vr)
        vr = tl.where(valid_k, vr, float('-inf'))
        pre = tl.associative_scan(vr, axis=1, combine_fn=_max_op, reverse=False)

        tl.store(P_ptr + base + out_c, tl.maximum(suf, pre), mask=valid_k & (out_c < NT))

    @triton.jit
    def _nbr_peaks_compact_kernel(
            As_ptr, P_ptr, iC2_ptr, out_k_ptr, out_c_ptr, count_ptr, max_peaks,
            s_row, NT, Nfilt, Th,
            NC2: tl.constexpr, BLOCK_C: tl.constexpr):
        """Compact early-exit neighbour-max peak extraction via atomic counter."""
        k = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        valid = cols < NT
        rbase = k.to(tl.int64) * s_row
        a = tl.load(As_ptr + rbase + cols, mask=valid, other=0.0)
        alive = (a > Th) & valid
        if tl.sum(alive.to(tl.int32)) != 0:
            c0 = tl.load(iC2_ptr + k).to(tl.int64)
            acc = tl.load(P_ptr + c0 * s_row + cols, mask=valid, other=float('-inf'))
            alive = alive & (acc <= a)
            if tl.sum(alive.to(tl.int32)) != 0:
                p = 1
                while p < NC2:
                    for _ in tl.static_range(4):
                        if p < NC2:
                            c = tl.load(iC2_ptr + p * Nfilt + k).to(tl.int64)
                            v = tl.load(P_ptr + c * s_row + cols, mask=valid,
                                        other=float('-inf'))
                            acc = tl.maximum(acc, v)
                            p += 1
                    alive = alive & (acc <= a)
                    if tl.sum(alive.to(tl.int32)) == 0:
                        p = NC2
                res = (acc == a) & alive
                n_hit = tl.sum(res.to(tl.int32))
                if n_hit > 0:
                    pos = tl.cumsum(res.to(tl.int32), axis=0) - 1
                    base_idx = tl.atomic_add(count_ptr, n_hit)
                    slot = base_idx + pos
                    store_m = res & (slot < max_peaks)
                    tl.store(out_k_ptr + slot, k.to(tl.int32), mask=store_m)
                    tl.store(out_c_ptr + slot, cols.to(tl.int32), mask=store_m)

    @triton.jit
    def _nbr_peaks_mask_kernel(
            As_ptr, P_ptr, iC2_ptr, out_ptr, s_row, NT, Nfilt, Th,
            NC2: tl.constexpr, BLOCK_C: tl.constexpr):
        """Same test as `_nbr_peaks_compact_kernel`, written to a mask: no atomics."""
        k = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        valid = cols < NT
        rbase = k.to(tl.int64) * s_row
        a = tl.load(As_ptr + rbase + cols, mask=valid, other=0.0)
        alive = (a > Th) & valid
        p = 0
        if tl.sum(alive.to(tl.int32)) == 0:
            p = NC2
        acc = tl.full((BLOCK_C,), float('-inf'), tl.float32)
        while p < NC2:
            for _ in tl.static_range(4):
                if p < NC2:
                    c = tl.load(iC2_ptr + p * Nfilt + k).to(tl.int64)
                    v = tl.load(P_ptr + c * s_row + cols, mask=valid, other=float('-inf'))
                    acc = tl.maximum(acc, v)
                    p += 1
            alive = alive & (acc <= a)
            if tl.sum(alive.to(tl.int32)) == 0:
                p = NC2
        res = (acc == a) & alive
        tl.store(out_ptr + k.to(tl.int64) * NT + cols, res.to(tl.uint8), mask=valid)


def _has_atomics(device):
    """Triton's `atomic_add` does not compile below sm_70, whatever its `sem`."""
    return torch.cuda.get_device_capability(device)[0] >= 7


def _stock_mask(As, Amaxs, nt, nt0, Th):
    Am = Amaxs.clone()
    Am[:, :nt] = 0
    Am[:, -nt:] = 0
    Am = max_pool1d(Am.unsqueeze(0), 2 * nt0 + 1, stride=1, padding=nt0).squeeze(0)
    return torch.logical_and(Am == As, As > Th)


def _nbr_signature(As, iC2_flat, nC2, nt, nt0):
    return (As.device, As.dtype, tuple(As.shape), tuple(As.stride()),
            iC2_flat.dtype, int(nC2), int(iC2_flat.numel()), int(nt), int(nt0))


def _nbr_eligible(As, Amaxs, iC2_flat, nC2):
    if not _HAVE_TRITON or os.environ.get('KILOSORT_NO_FUSED_PEAKS'):
        return False
    if As.device.type != 'cuda' or As.dtype != torch.float32 or Amaxs.dtype != torch.float32:
        return False
    if As.shape != Amaxs.shape or As.dim() != 2:
        return False
    if As.stride(1) != 1 or Amaxs.stride(1) != 1 or As.stride(0) != Amaxs.stride(0):
        return False
    if int(nC2) < 1 or iC2_flat.device != As.device or iC2_flat.dim() != 1:
        return False
    if not iC2_flat.is_contiguous() or iC2_flat.dtype not in (torch.int32, torch.int64):
        return False
    return iC2_flat.numel() == int(nC2) * As.shape[0]


def nbr_ready(As, iC2_flat, nC2, nt, nt0):
    """True once `try_peaks_nbr` is validated for this input signature."""
    sig = _nbr_signature(As, iC2_flat, nC2, nt, nt0)
    return _PEAKS_NBR_CHOICE not in (None, False) and _PEAKS_NBR_SIG == sig


def _get_peak_buffers(device, scratch, min_cap=65536):
    if scratch is not None:
        bufs = scratch.get('_peaks_buf')
        if bufs is not None and bufs[0].device == device and bufs[0].numel() >= min_cap:
            return bufs
    cap = max(65536, int(min_cap))
    bufs = (
        torch.empty((cap,), dtype=torch.int32, device=device),
        torch.empty((cap,), dtype=torch.int32, device=device),
        torch.empty((1,), dtype=torch.int32, device=device),
    )
    if scratch is not None:
        scratch['_peaks_buf'] = bufs
    return bufs


def _run_peaks_nbr(As, P, iC2_flat, nC2, nt, nt0, Th, cfg, scratch=None):
    (b_seg, pw), (mc, mw) = cfg
    Nfilt, NT = As.shape
    win = 2 * nt0 + 1
    w_p = triton.next_power_of_2(win)
    n_segs = triton.cdiv(NT, win)
    _time_pool_vanherk_kernel[(Nfilt, triton.cdiv(n_segs, b_seg))](
        As, P, As.stride(0), NT, nt, nt0,
        WIN=win, W_P=w_p, B_SEG=b_seg, num_warps=pw
    )
    grid = (Nfilt, triton.cdiv(NT, mc))
    if not _has_atomics(As.device):
        hit = torch.empty((Nfilt, NT), dtype=torch.uint8, device=As.device)
        _nbr_peaks_mask_kernel[grid](
            As, P, iC2_flat, hit, As.stride(0), NT, Nfilt, float(Th),
            NC2=int(nC2), BLOCK_C=mc, num_warps=mw
        )
        return hit.nonzero()
    out_k, out_c, cnt = _get_peak_buffers(As.device, scratch)
    while True:
        max_peaks = out_k.numel()
        cnt.zero_()
        _nbr_peaks_compact_kernel[grid](
            As, P, iC2_flat, out_k, out_c, cnt, max_peaks,
            As.stride(0), NT, Nfilt, float(Th),
            NC2=int(nC2), BLOCK_C=mc, num_warps=mw
        )
        n = int(cnt.item())
        if n <= max_peaks:
            break
        out_k, out_c, cnt = _get_peak_buffers(
            As.device, scratch, min_cap=max(n, max_peaks * 2)
        )
    if n == 0:
        return torch.empty((0, 2), dtype=torch.int64, device=As.device)
    ks = out_k[:n].to(torch.int64)
    cs = out_c[:n].to(torch.int64)
    order = torch.argsort(ks * NT + cs)
    return torch.stack((ks[order], cs[order]), dim=1)


def try_peaks_nbr(As, Amaxs, iC2_flat, nC2, nt, nt0, Th, scratch=None):
    """Return row-major peak coordinates `(nsp, 2)` int64 from `As`, or `None`."""
    global _PEAKS_NBR_CHOICE, _PEAKS_NBR_SIG

    sig = _nbr_signature(As, iC2_flat, nC2, nt, nt0)
    if sig != _PEAKS_NBR_SIG:
        _PEAKS_NBR_CHOICE = None
        _PEAKS_NBR_SIG = sig
    if _PEAKS_NBR_CHOICE is False:
        return None
    if _PEAKS_NBR_CHOICE is not None:
        return _run_peaks_nbr(
            As, Amaxs, iC2_flat, nC2, nt, nt0, Th, _PEAKS_NBR_CHOICE, scratch=scratch
        )
    if (not _nbr_eligible(As, Amaxs, iC2_flat, nC2)
            or triton.next_power_of_2(2 * int(nt0) + 1) > 1024):
        _PEAKS_NBR_CHOICE = False
        return None

    ref = _stock_mask(As, Amaxs, nt, nt0, Th).nonzero()
    P = torch.empty_like(As)
    for cfg in _PEAKS_NBR_CONFIGS:
        try:
            xy = _run_peaks_nbr(As, P, iC2_flat, nC2, nt, nt0, Th, cfg, scratch=scratch)
            ok = torch.equal(xy, ref)
        except Exception as e:
            logger.debug(f'compact neighbour-last peaks config {cfg} failed: {e}')
            continue
        if not ok:
            continue
        _PEAKS_NBR_CHOICE = cfg
        logger.info(
            f'compact neighbour-last peaks enabled: identical to stock peak '
            f'selection on the first batch ({As.numel():,} elements, '
            f'{len(ref):,} peaks), config {cfg}'
        )
        return xy
    _PEAKS_NBR_CHOICE = False
    logger.info('compact neighbour-last peaks disabled: falling back to stock')
    return None
