"""Fused Triton kernel for the peak-selection tail of spikedetect.template_match.

After the (already fused, see fused_detect.py) per-chunk loop fills As / Amaxs /
imaxs, the tail selects peaks with

    Amaxs[:, :nt] = 0 ; Amaxs[:, -nt:] = 0
    Amaxs = max_pool1d(Amaxs, 2*nt0+1, stride=1, padding=nt0)
    xy    = logical_and(Amaxs == As, As > Th).nonzero()

At production shapes (Nfilt=4048, NT=10122) each of As/Amaxs is 41 M float32 =
164 MB, and that sequence moves ~1 GB per batch to produce one bool array:
the pool reads and writes a full copy, the two comparisons read another three,
and logical_and reads and writes two more. Every output element depends only on
its own row, on a +/-nt0 window, so one kernel reading As and Amaxs once does
the same work with ~1/3 of the traffic.

BIT-IDENTITY
------------
This tail contains **no floating-point arithmetic at all** -- only a max
reduction and two comparisons:

  * `max` is a selection, not an accumulation. The maximum of a set of float32
    values is the same bit pattern regardless of the order in which the
    comparisons are performed, so the fused window max is exactly the value
    max_pool1d produces. There is no rounding, no FMA contraction, and no
    accumulation order to reproduce.
  * The *indices* of maxima are never used here (unlike fused_detect, where the
    argmax tie-break had to be matched), so exact ties are harmless: only the
    value is compared.
  * `==`, `>` and `&` are exact.

That makes this the safest fusion in this series -- but "safest" is not
"trusted". The one thing that is a genuine semantic question is what
`max_pool1d` does at the array ends: it pads with -inf, so a window clipped by
the boundary is the max over the in-range part only. The kernel reproduces that
by loading out-of-range positions as -inf, and `try_mask` checks the whole
result against the stock statements on the first real batch of every sort.

Set KILOSORT_NO_FUSED_PEAKS=1 to skip the fused path entirely.
"""
import logging
import os

import torch

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
    _TRITON_ERR = ''
except Exception as e:  # pragma: no cover - depends on the install
    _HAVE_TRITON = False
    _TRITON_ERR = repr(e)

# None = undecided (validate on the first eligible batch), False = use stock,
# otherwise the winning config. Valid only for inputs whose signature equals
# _CHOICE_SIG: a process global outlives one sort, and the check was run on one
# device, dtype, shape, stride and (nt, nt0) -- WIN = 2*nt0+1 is a constexpr,
# so another nt0 is another compiled kernel. Any other input re-validates.
_CHOICE = None
_CHOICE_SIG = None

# Ordered by measured speed at production shapes (Nfilt=4048, NT=10122): the
# short-circuit makes small blocks win, because a block is skipped whole and
# smaller blocks are skipped more often. try_mask keeps the first config that
# is identical, so this order is the preference order.
_CONFIGS = [(128, 4), (256, 4), (512, 4)]


if _HAVE_TRITON:

    @triton.jit
    def _peak_mask_kernel(As_ptr, Am_ptr, out_ptr, s_row, NT, nt, nt0, Th,
                          BLOCK_C: tl.constexpr, WIN: tl.constexpr):
        r = tl.program_id(0)
        cb = tl.program_id(1)
        cols = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        valid = cols < NT
        base = r.to(tl.int64) * s_row

        # `As > Th` is the cheap half of the test and is extremely sparse --
        # at production shapes ~1.4k of 41 M positions survive the pair. Test
        # it first and skip the whole WIN-iteration window max for any block
        # with no candidate, which is nearly all of them. This is a pure
        # short-circuit: `(m == a) & (a > Th)` is False wherever `a > Th` is
        # False, whatever m turns out to be, so the skipped blocks are storing
        # exactly the value the full path would have stored.
        a = tl.load(As_ptr + base + cols, mask=valid, other=0.0)
        hot = (a > Th) & valid
        if tl.sum(hot.to(tl.int32)) == 0:
            tl.store(out_ptr + base + cols, tl.zeros((BLOCK_C,), tl.int8),
                     mask=valid)
        else:
            neg_inf = float('-inf')
            m = tl.full((BLOCK_C,), neg_inf, tl.float32)
            # max_pool1d(..., stride=1, padding=nt0) pads with -inf, so a
            # window clipped by the array end reduces over its in-range part
            # only.
            for k in tl.static_range(WIN):
                kc = cols + k - nt0
                inb = (kc >= 0) & (kc < NT)
                v = tl.load(Am_ptr + base + kc, mask=inb, other=neg_inf)
                # Amaxs[:, :nt] = 0 and Amaxs[:, -nt:] = 0, folded in rather
                # than written back to the buffer.
                edge = (kc < nt) | (kc >= NT - nt)
                v = tl.where(inb & edge, 0.0, v)
                m = tl.maximum(m, v)

            res = (m == a) & hot
            tl.store(out_ptr + base + cols, res.to(tl.int8), mask=valid)

    @triton.jit
    def _time_pool_kernel(As_ptr, P_ptr, s_row, NT, nt, nt0,
                          BLOCK_C: tl.constexpr, WIN: tl.constexpr):
        """P[r, m] = max over the +/-nt0 window of Aaz[r], where Aaz is As
        with columns < nt and >= NT-nt read as 0 and out-of-range columns as
        -inf -- the stock edge zeroing and max_pool1d padding, applied per
        template row instead of per neighbour max (see try_mask_nbr)."""
        r = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        valid = cols < NT
        base = r.to(tl.int64) * s_row
        m = tl.full((BLOCK_C,), float('-inf'), tl.float32)
        for d in tl.static_range(WIN):
            kc = cols + d - nt0
            inb = (kc >= 0) & (kc < NT)
            v = tl.load(As_ptr + base + kc, mask=inb, other=float('-inf'))
            edge = (kc < nt) | (kc >= NT - nt)
            v = tl.where(inb & edge, 0.0, v)
            m = tl.maximum(m, v)
        tl.store(P_ptr + base + cols, m, mask=valid)

    @triton.jit
    def _max_op(a, b):
        return tl.maximum(a, b)

    @triton.jit
    def _time_pool_vanherk_kernel(
            As_ptr, P_ptr, s_row, NT, nt, nt0,
            WIN: tl.constexpr, W_P: tl.constexpr, B_SEG: tl.constexpr):
        """Exact O(1)-per-element sliding max over [m - nt0, m + nt0] via
        Van Herk / Gil-Werman prefix-suffix scans.

        Each segment s covers outputs m = (seg0 + s)*WIN + k for k in [0, WIN)
        around midpoint MID = (seg0 + s)*WIN + nt0:
          - Left  [m - nt0 .. MID] = suffix_max(Aaz[MID - (WIN-1) .. MID])[k]
          - Right [MID .. m + nt0] = prefix_max(Aaz[MID .. MID + (WIN-1)])[k]
        Exact bit-for-bit match to _time_pool_kernel (max is associative and
        exact; zeroed edges < nt / >= NT-nt and -inf OOB padding are identical).
        """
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
        edge_l = (c_l < nt) | (c_l >= NT - nt)
        vl = tl.where(inb_l & edge_l, 0.0, vl)
        vl = tl.where(valid_k, vl, float('-inf'))
        suf = tl.associative_scan(vl, axis=1, combine_fn=_max_op, reverse=True)

        c_r = out_c + nt0
        inb_r = valid_k & (c_r >= 0) & (c_r < NT)
        vr = tl.load(As_ptr + base + c_r, mask=inb_r, other=float('-inf'))
        edge_r = (c_r < nt) | (c_r >= NT - nt)
        vr = tl.where(inb_r & edge_r, 0.0, vr)
        vr = tl.where(valid_k, vr, float('-inf'))
        pre = tl.associative_scan(vr, axis=1, combine_fn=_max_op, reverse=False)

        res = tl.maximum(suf, pre)
        tl.store(P_ptr + base + out_c, res, mask=valid_k & (out_c < NT))

    @triton.jit
    def _nbr_mask_kernel(As_ptr, P_ptr, iC2_ptr, out_ptr, s_row, NT, Nfilt, Th,
                         NC2: tl.constexpr, BLOCK_C: tl.constexpr):
        """mask[k, m] = (As[k,m] > Th) & (As[k,m] == max_p P[iC2[p,k], m]).

        Short-circuits blocks with no As > Th and exits the neighbour loop
        early once every candidate in the block is strictly beaten (P > a)."""
        k = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        valid = cols < NT
        rbase = k.to(tl.int64) * s_row
        a = tl.load(As_ptr + rbase + cols, mask=valid, other=0.0)
        alive = (a > Th) & valid
        if tl.sum(alive.to(tl.int32)) == 0:
            tl.store(out_ptr + rbase + cols, tl.zeros((BLOCK_C,), tl.int8),
                     mask=valid)
        else:
            c0 = tl.load(iC2_ptr + k).to(tl.int64)
            acc = tl.load(P_ptr + c0 * s_row + cols, mask=valid,
                          other=float('-inf'))
            alive = alive & (acc <= a)
            if tl.sum(alive.to(tl.int32)) == 0:
                tl.store(out_ptr + rbase + cols, tl.zeros((BLOCK_C,), tl.int8),
                         mask=valid)
            else:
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
                tl.store(out_ptr + rbase + cols, res.to(tl.int8), mask=valid)

    @triton.jit
    def _nbr_peaks_compact_kernel(
            As_ptr, P_ptr, iC2_ptr, out_k_ptr, out_c_ptr, count_ptr, max_peaks,
            s_row, NT, Nfilt, Th,
            NC2: tl.constexpr, BLOCK_C: tl.constexpr):
        """Same exact peak condition as _nbr_mask_kernel, but appends winning
        (k, col) coordinates directly to a compact buffer via atomic counter,
        skipping the full (Nfilt, NT) bool mask write and nonzero() scan."""
        k = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        valid = cols < NT
        rbase = k.to(tl.int64) * s_row
        a = tl.load(As_ptr + rbase + cols, mask=valid, other=0.0)
        alive = (a > Th) & valid
        if tl.sum(alive.to(tl.int32)) != 0:
            c0 = tl.load(iC2_ptr + k).to(tl.int64)
            acc = tl.load(P_ptr + c0 * s_row + cols, mask=valid,
                          other=float('-inf'))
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


def _run(As, Amaxs, out, nt, nt0, Th, cfg):
    BLOCK_C, num_warps = cfg
    Nfilt, NT = As.shape
    grid = (Nfilt, triton.cdiv(NT, BLOCK_C))
    _peak_mask_kernel[grid](
        As, Amaxs, out, As.stride(0), NT, nt, nt0, float(Th),
        BLOCK_C=BLOCK_C, WIN=2 * nt0 + 1, num_warps=num_warps,
    )


def _eligible(As, Amaxs):
    if not _HAVE_TRITON or os.environ.get('KILOSORT_NO_FUSED_PEAKS'):
        return False
    if As.device.type != 'cuda':
        return False
    if As.dtype != torch.float32 or Amaxs.dtype != torch.float32:
        return False
    if As.shape != Amaxs.shape or As.dim() != 2:
        return False
    # Row-major with contiguous columns: the kernel indexes base + col.
    if As.stride(1) != 1 or Amaxs.stride(1) != 1:
        return False
    if As.stride(0) != Amaxs.stride(0):
        return False
    return True


def _stock_mask(As, Amaxs, nt, nt0, Th):
    """Exactly the stock statements, on a copy (Amaxs is written in place)."""
    from torch.nn.functional import max_pool1d
    Am = Amaxs.clone()
    Am[:, :nt] = 0
    Am[:, -nt:] = 0
    Am = max_pool1d(Am.unsqueeze(0), (2 * nt0 + 1), stride=1,
                    padding=nt0).squeeze(0)
    return torch.logical_and(Am == As, As > Th)


def _signature(As, Amaxs, nt, nt0):
    """Everything a validated choice depends on."""
    return (As.device, As.dtype, Amaxs.dtype, tuple(As.shape),
            tuple(Amaxs.shape), tuple(As.stride()), tuple(Amaxs.stride()),
            int(nt), int(nt0))


def try_mask(As, Amaxs, nt, nt0, Th):
    """Return the peak mask, fused if it is provably safe to, else None.

    Returning None means the caller must run the stock statements itself.
    On the first eligible batch with a new signature (_signature) this
    computes the stock mask and every candidate config, and keeps the first
    config that is exactly equal.
    """
    global _CHOICE, _CHOICE_SIG

    sig = _signature(As, Amaxs, nt, nt0)
    if sig != _CHOICE_SIG:
        if _CHOICE not in (None, False):
            logger.info('fused peaks: inputs changed, re-validating against '
                        'the stock peak selection')
        _CHOICE = None
        _CHOICE_SIG = sig

    if _CHOICE is False:
        return None
    if not _eligible(As, Amaxs):
        if _CHOICE is None:
            _CHOICE = False
            if not _HAVE_TRITON:
                logger.info(f'fused peaks unavailable (no triton: {_TRITON_ERR})')
        return None

    if _CHOICE is not None:
        out = torch.empty(As.shape, dtype=torch.bool, device=As.device)
        _run(As, Amaxs, out, nt, nt0, Th, _CHOICE)
        return out

    ref = _stock_mask(As, Amaxs, nt, nt0, Th)
    out = torch.empty(As.shape, dtype=torch.bool, device=As.device)
    for cfg in _CONFIGS:
        try:
            _run(As, Amaxs, out, nt, nt0, Th, cfg)
            ok = torch.equal(out, ref)
        except Exception as e:
            logger.debug(f'fused peaks config {cfg} failed to run: {e}')
            continue
        if not ok:
            logger.debug(f'fused peaks config {cfg} is not identical')
            continue
        _CHOICE = cfg
        logger.info(
            f'fused peaks enabled: identical to the stock peak selection on '
            f'the first batch ({ref.numel():,} elements), config {cfg}')
        del ref
        return out

    _CHOICE = False
    logger.info('fused peaks disabled: no identical config on this device; '
                'using the stock peak selection')
    del out
    return ref


# ---------------------------------------------------------------------------
# Neighbour max taken last: the same mask without the full Amaxs.
#
# Stock builds Amaxs[k, m] = max_p As[iC2[p,k], m] at EVERY position (100
# neighbours at production settings, nearest_templates=100), zeroes its edge
# columns, pools it over +/-nt0 in time and compares it with As. Building
# Amaxs is fused_detect._amax_kernel: 50 ms of a 142 ms batch on
# 20260505A/data019 (Nfilt=4048, NT=10122, RTX A2000), more than the
# projection itself after the 'rows' kernel.
#
# Max over a set is exact and does not depend on order, so the two maxes
# commute:
#
#   pooled[k,m] = max_{|d|<=nt0} Amaxz[k, m+d]
#               = max_{|d|<=nt0} max_p Aaz[iC2[p,k], m+d]
#               = max_p max_{|d|<=nt0} Aaz[iC2[p,k], m+d]
#               = max_p P[iC2[p,k], m]
#
# where Aaz is As with the stock edge treatment moved inside the neighbour
# max: Amaxz = Amaxs with columns < nt and >= NT-nt set to 0 equals
# max_p Aaz[iC2[p,k], .] when Aaz has those columns 0 (the max of 0s is 0),
# and max_pool1d's -inf padding is the same in both orders. P is one time-pool
# pass over As (_time_pool_kernel). The neighbour max is then needed only where
# the mask can be True, i.e. where As > Th (~2% of positions); every other
# position is False whatever the max is, so blocks with no As > Th skip it.
#
# Measured on the same 5 batches: _amax_kernel + _peak_mask_kernel 54 ms,
# _time_pool_kernel + _nbr_mask_kernel 21-24 ms, masks identical. As with the
# kernels above, try_mask_nbr does not trust this: it checks the whole mask
# against the stock statements on the first batch (where the caller has
# filled Amaxs) and is used only if equal.
# ---------------------------------------------------------------------------

# ((pool BLOCK_C, warps), (mask BLOCK_C, warps)), preference order.
_NBR_CONFIGS = (((1024, 4), (64, 1)), ((512, 4), (64, 2)),
                ((256, 4), (128, 4)))
_NBR_CHOICE = None
_NBR_SIG = None

# ((vanherk B_SEG, warps), (compact BLOCK_C, warps)), preference order.
_PEAKS_NBR_CONFIGS = (((16, 4), (128, 2)), ((8, 4), (128, 2)),
                      ((8, 4), (64, 1)))
_PEAKS_NBR_CHOICE = None
_PEAKS_NBR_SIG = None


def _nbr_signature(As, iC2_flat, nC2, nt, nt0):
    # nt0 sets the constexpr WIN, so another nt0 is another compiled kernel.
    return (As.device, As.dtype, tuple(As.shape), tuple(As.stride()),
            iC2_flat.dtype, int(nC2), int(iC2_flat.numel()), int(nt), int(nt0))


def _nbr_eligible(As, Amaxs, iC2_flat, nC2):
    if not _eligible(As, Amaxs):
        return False
    if int(nC2) < 1:
        return False
    if iC2_flat.device != As.device or iC2_flat.dim() != 1:
        return False
    if not iC2_flat.is_contiguous():
        return False
    if iC2_flat.dtype not in (torch.int32, torch.int64):
        return False
    # The kernel reads entry (p, k) at p*Nfilt + k.
    if iC2_flat.numel() != int(nC2) * As.shape[0]:
        return False
    return True


def nbr_ready(As, iC2_flat, nC2, nt, nt0):
    """True once try_peaks_nbr or try_mask_nbr is validated for inputs like
    these. Only then may the caller leave Amaxs unfilled."""
    sig = _nbr_signature(As, iC2_flat, nC2, nt, nt0)
    return ((_PEAKS_NBR_CHOICE not in (None, False) and _PEAKS_NBR_SIG == sig)
            or (_NBR_CHOICE not in (None, False) and _NBR_SIG == sig))


def _run_time_pool(As, P, nt, nt0, pc, pw, use_vanherk=True):
    Nfilt, NT = As.shape
    win = 2 * nt0 + 1
    w_p = triton.next_power_of_2(win)
    if use_vanherk and w_p <= 1024:
        # When called from _run_nbr, pc is BLOCK_C (256..1024); map to B_SEG.
        # When called from _run_peaks_nbr, pc is already B_SEG (8..16).
        b_seg = pc if pc <= 32 else max(4, min(16, pc // 64))
        n_segs = triton.cdiv(NT, win)
        _time_pool_vanherk_kernel[(Nfilt, triton.cdiv(n_segs, b_seg))](
            As, P, As.stride(0), NT, nt, nt0,
            WIN=win, W_P=w_p, B_SEG=b_seg, num_warps=pw)
    else:
        _time_pool_kernel[(Nfilt, triton.cdiv(NT, pc))](
            As, P, As.stride(0), NT, nt, nt0, BLOCK_C=pc, WIN=win,
            num_warps=pw)


def _run_nbr(As, P, out, iC2_flat, nC2, nt, nt0, Th, cfg):
    (pc, pw), (mc, mw) = cfg
    Nfilt, NT = As.shape
    _run_time_pool(As, P, nt, nt0, pc, pw, use_vanherk=True)
    _nbr_mask_kernel[(Nfilt, triton.cdiv(NT, mc))](
        As, P, iC2_flat, out, As.stride(0), NT, Nfilt, float(Th),
        NC2=int(nC2), BLOCK_C=mc, num_warps=mw)


def _get_peak_buffers(device, scratch, min_cap=65536):
    if scratch is not None:
        bufs = scratch.get('_peaks_buf')
        if (bufs is not None and bufs[0].device == device
                and bufs[0].numel() >= min_cap):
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
    """Van Herk time-pool + early-exit compact atomic peak extraction, sorted
    into exact row-major (k, col) order identical to mask.nonzero()."""
    (b_seg, pw), (mc, mw) = cfg
    Nfilt, NT = As.shape
    _run_time_pool(As, P, nt, nt0, b_seg, pw, use_vanherk=True)
    out_k, out_c, cnt = _get_peak_buffers(As.device, scratch)
    grid = (Nfilt, triton.cdiv(NT, mc))
    while True:
        max_peaks = out_k.numel()
        cnt.zero_()
        _nbr_peaks_compact_kernel[grid](
            As, P, iC2_flat, out_k, out_c, cnt, max_peaks,
            As.stride(0), NT, Nfilt, float(Th),
            NC2=int(nC2), BLOCK_C=mc, num_warps=mw)
        n = int(cnt.item())
        if n <= max_peaks:
            break
        # Overflow on an unusually dense batch: grow buffer and re-extract.
        out_k, out_c, cnt = _get_peak_buffers(
            As.device, scratch, min_cap=max(n, max_peaks * 2))
    if n == 0:
        return torch.empty((0, 2), dtype=torch.int64, device=As.device)
    ks = out_k[:n].to(torch.int64)
    cs = out_c[:n].to(torch.int64)
    order = torch.argsort(ks * NT + cs)
    return torch.stack((ks[order], cs[order]), dim=1)


def try_peaks_nbr(As, Amaxs, iC2_flat, nC2, nt, nt0, Th, scratch=None):
    """Return peak coordinates (nsp, 2) int64 directly from As alone, or None.

    Produces the exact same tensor (values and row-major order) as
    `try_mask_nbr(...).nonzero()` without materialising or scanning the full
    (Nfilt, NT) bool mask. Validated against stock `_stock_mask(...).nonzero()`
    on the first call for each input signature.
    """
    global _PEAKS_NBR_CHOICE, _PEAKS_NBR_SIG

    sig = _nbr_signature(As, iC2_flat, nC2, nt, nt0)
    if sig != _PEAKS_NBR_SIG:
        _PEAKS_NBR_CHOICE = None
        _PEAKS_NBR_SIG = sig
    if _PEAKS_NBR_CHOICE is False:
        return None
    if _PEAKS_NBR_CHOICE is not None:
        return _run_peaks_nbr(
            As, Amaxs, iC2_flat, nC2, nt, nt0, Th, _PEAKS_NBR_CHOICE,
            scratch=scratch)
    if (not _HAVE_TRITON or os.environ.get('KILOSORT_NO_FUSED_PEAKS')
            or not _nbr_eligible(As, Amaxs, iC2_flat, nC2)):
        _PEAKS_NBR_CHOICE = False
        return None

    ref = _stock_mask(As, Amaxs, nt, nt0, Th).nonzero()
    P = torch.empty_like(As)
    for cfg in _PEAKS_NBR_CONFIGS:
        try:
            xy = _run_peaks_nbr(
                As, P, iC2_flat, nC2, nt, nt0, Th, cfg, scratch=scratch)
            ok = torch.equal(xy, ref)
        except Exception as e:
            logger.debug(f'compact neighbour-last peaks config {cfg} failed: {e}')
            continue
        if not ok:
            logger.debug(f'compact neighbour-last peaks config {cfg} not identical')
            continue
        _PEAKS_NBR_CHOICE = cfg
        logger.info(
            f'compact neighbour-last peaks enabled: identical to stock peak '
            f'selection on the first batch ({As.numel():,} elements, '
            f'{len(ref):,} peaks), config {cfg}')
        return xy
    _PEAKS_NBR_CHOICE = False
    logger.info('compact neighbour-last peaks disabled: no identical config '
                'on this device; falling back to mask path')
    return None


def try_mask_nbr(As, Amaxs, iC2_flat, nC2, nt, nt0, Th):
    """Peak mask from As alone, or None if the caller must use try_mask.

    Once validated (nbr_ready is True) Amaxs is not read: its storage is used
    as scratch for P, so its contents are overwritten. On the validating call
    Amaxs must hold the stock neighbour max; it is left unchanged then.
    """
    global _NBR_CHOICE, _NBR_SIG

    sig = _nbr_signature(As, iC2_flat, nC2, nt, nt0)
    if sig != _NBR_SIG:
        _NBR_CHOICE = None
        _NBR_SIG = sig
    if _NBR_CHOICE is False:
        return None
    if _NBR_CHOICE is not None:
        out = torch.empty(As.shape, dtype=torch.bool, device=As.device)
        _run_nbr(As, Amaxs, out, iC2_flat, nC2, nt, nt0, Th, _NBR_CHOICE)
        return out
    if (not _HAVE_TRITON or os.environ.get('KILOSORT_NO_FUSED_PEAKS')
            or not _nbr_eligible(As, Amaxs, iC2_flat, nC2)):
        _NBR_CHOICE = False
        return None

    ref = _stock_mask(As, Amaxs, nt, nt0, Th)
    P = torch.empty_like(As)
    out = torch.empty(As.shape, dtype=torch.bool, device=As.device)
    for cfg in _NBR_CONFIGS:
        try:
            _run_nbr(As, P, out, iC2_flat, nC2, nt, nt0, Th, cfg)
            ok = torch.equal(out, ref)
        except Exception as e:
            logger.debug(f'neighbour-last peaks config {cfg} failed to run: {e}')
            continue
        if not ok:
            logger.debug(f'neighbour-last peaks config {cfg} is not identical')
            continue
        _NBR_CHOICE = cfg
        logger.info(
            f'neighbour-last peaks enabled: identical to the stock peak '
            f'selection on the first batch ({ref.numel():,} elements), '
            f'config {cfg}')
        return out
    _NBR_CHOICE = False
    logger.info('neighbour-last peaks disabled: no identical config on this '
                'device; using the full neighbour max')
    return None
