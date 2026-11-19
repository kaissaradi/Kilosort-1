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
    def _nbr_mask_kernel(As_ptr, P_ptr, iC2_ptr, out_ptr, s_row, NT, Nfilt, Th,
                         NC2: tl.constexpr, BLOCK_C: tl.constexpr):
        """mask[k, m] = (As[k,m] > Th) & (As[k,m] == max_p P[iC2[p,k], m]).

        A block with no As > Th stores False without reading P: the mask is
        False there whatever the max is (same short-circuit as above)."""
        k = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        valid = cols < NT
        rbase = k.to(tl.int64) * s_row
        a = tl.load(As_ptr + rbase + cols, mask=valid, other=0.0)
        hot = (a > Th) & valid
        if tl.sum(hot.to(tl.int32)) == 0:
            tl.store(out_ptr + rbase + cols, tl.zeros((BLOCK_C,), tl.int8),
                     mask=valid)
        else:
            acc = tl.full((BLOCK_C,), float('-inf'), tl.float32)
            for p in range(NC2):
                c = tl.load(iC2_ptr + p * Nfilt + k).to(tl.int64)
                acc = tl.maximum(acc, tl.load(P_ptr + c * s_row + cols,
                                              mask=valid, other=float('-inf')))
            res = (acc == a) & hot
            tl.store(out_ptr + rbase + cols, res.to(tl.int8), mask=valid)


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


def _nbr_signature(As, iC2_flat, nC2, nt, nt0):
    # nt0 sets the constexpr WIN, so another nt0 is another compiled kernel.
    return (As.device, As.dtype, tuple(As.shape), tuple(As.stride()),
            iC2_flat.dtype, int(nC2), int(iC2_flat.numel()), int(nt), int(nt0))


def _nbr_eligible(As, Amaxs, iC2_flat, nC2):
    if not _eligible(As, Amaxs):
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
    """True once try_mask_nbr is validated for inputs like these. Only then
    may the caller leave Amaxs unfilled."""
    return (_NBR_CHOICE not in (None, False)
            and _NBR_SIG == _nbr_signature(As, iC2_flat, nC2, nt, nt0))


def _run_nbr(As, P, out, iC2_flat, nC2, nt, nt0, Th, cfg):
    (pc, pw), (mc, mw) = cfg
    Nfilt, NT = As.shape
    _time_pool_kernel[(Nfilt, triton.cdiv(NT, pc))](
        As, P, As.stride(0), NT, nt, nt0, BLOCK_C=pc, WIN=2 * nt0 + 1,
        num_warps=pw)
    _nbr_mask_kernel[(Nfilt, triton.cdiv(NT, mc))](
        As, P, iC2_flat, out, As.stride(0), NT, Nfilt, float(Th),
        NC2=int(nC2), BLOCK_C=mc, num_warps=mw)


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
