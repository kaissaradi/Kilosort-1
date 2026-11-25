"""Fused Triton kernel for the inner loop of spikedetect.template_match.

Universal detection is the dominant stage of an MEA sort (927 s of 1602 s on
20260724A/chunk12_9-11, 57.9%), and 97% of it is template_match, of which 96%
is the per-chunk loop body. That body was measured at the memory roofline: its
statements run at 35-103% of this card's 279 GB/s device-to-device copy rate,
so no amount of retiling can help it. It moves 8.5 GB per chunk to produce
65 MB of output -- 130x the irreducible traffic -- because

    A    = einsum('ijk, jklm-> iklm', weigh, Bsl[iC])      # (ns, Nfilt, nk, M)
    Aa   = max(|A|, 0);  imax = argmax;  sign via gather
    Amax = max(Aa[iC2_flat].view(nC2, Nfilt, -1), 0)

materialises both gathers in full. `Bsl[iC]` alone expands 1.3 M floats into
103 M (78x). Every output column depends only on its own column of B, so a
kernel that keeps those gathers in registers and L2 does the same arithmetic
with ~1/130 of the traffic.

BIT-IDENTITY
------------
This is not a numerically-equivalent rewrite, it is the same arithmetic:

  * einsum lowers to a plain torch.bmm here (verified bitwise), so the
    reference is cuBLAS's sgemm with K = nC.
  * Modelling candidate fp32 instruction sequences in float64 showed cuBLAS
    reproduces, on 20000/20000 sampled outputs, exactly SPLIT-K 2: two
    contiguous halves of K accumulated separately with FMA, then added. A
    single ascending FMA chain matches only 54%. The j loop below emits the
    split.
  * max/min are exact in floating point, so the reductions' order does not
    matter; torch.max(dim=0)'s first-index tie-break is reproduced by taking
    the minimum index among the maximal entries.

That gets it bit-identical *on this GPU, this cuBLAS, this Triton and these
shapes* -- and only at some block sizes. At production shapes BLOCK_M=128 with
4 warps matches and 64 and 32 do not; at the small shapes in
tests/test_fused_detect.py it is the other way round and the gate settles on
(64, 2). cuBLAS picks a different kernel per shape and Triton schedules
differently per block size, so which config agrees is not predictable and is
not a constant of the code.

So none of it is trusted. `try_fill` runs the stock path and the fused path on
the first real batch of every sort and compares all three output buffers
element by element; the fused path is used only for configs that come out
exactly equal, and a sort where nothing matches logs why and runs stock
throughout, one batch slower.

Measured on 40 real batches of 20260724A (Nfilt=4048, nC=10, nk=10, ns=5,
NT=10122), 4.92 billion elements compared, all equal:

    stock tiled dispatch   229.85 ms/batch
    fused single launch     33.33 ms/batch     6.90x

On the RTX A2000 the same kernel ran at 58 ms/batch, plus 50 ms for
_amax_kernel. Two later changes, both the same outputs:

  * _tm_rows_kernel ('rows' configs) does the same FMA chain per element but
    loads each B row once instead of once per template size: 58 -> 18.5 ms.
  * The neighbour max (_amax_kernel, 100 neighbours at production settings) is
    skipped once fused_peaks.try_mask_nbr is validated; that tail gets the same
    peak mask from As alone (try_fill(need_amax=False)).

Set KILOSORT_NO_FUSED_DETECT=1 to skip the fused path entirely.
"""
import logging
import os
import time

import torch

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception as _e:            # pragma: no cover - depends on install
    _HAVE_TRITON = False
    _TRITON_ERR = _e

# Config candidates, best-first: (kernel, BLOCK_M, warps). Only ones that pass
# the runtime bit-identity check are eligible; the fastest survivor is used.
#
# 'rows' is _tm_rows_kernel, 'tile' the original _tm_fused_kernel. Both do the
# same FMAs in the same order for every output element; they differ only in how
# the work is laid out (see _tm_rows_kernel). Measured on 5 real batches of
# 20260505A/data019 (Nfilt=4048, nC=10, nk=10, ns=5, NT=10122), RTX A2000,
# every config below bit-identical to ('tile', 128, 4):
#
#     ('tile', 128, 4)   58.4 ms/batch     the kernel before this change
#     ('rows', 128, 1)   18.4-18.9         3.1x
#     ('rows', 256, 2)   20.0-20.2
#     ('rows',  64, 1)   21.9-22.4
#
# The 'tile' configs stay as fallbacks. BLOCK_M=128/warps=4 is the one
# verified at production shapes on the RTX 4000 Ada, and the unit tests' small
# shapes reject it and land on (64, 2), so the ladder is exercised in practice.
_CONFIGS = (('rows2', 128, 1), ('rows2', 64, 1),
            ('rows', 128, 1), ('rows', 256, 2), ('rows', 64, 1),
            ('tile', 128, 4), ('tile', 128, 2), ('tile', 64, 2),
            ('tile', 64, 4), ('tile', 256, 4), ('tile', 32, 2))

# None = not yet tested this process; False = disabled; else (block_m, warps).
_CHOICE = None

# The signature _CHOICE was validated against, and only that signature.
#
# _CHOICE is a process global, so it outlives one sort. Two things make a
# cached choice unsafe to reuse blindly on different inputs. Which block size
# is bit-identical is SHAPE-dependent -- see the module docstring: at
# production shapes BLOCK_M=128/warps=4 matches and 64 and 32 do not, and at
# the unit tests' shapes the opposite. And _eligible's structural checks
# (device, dtypes, the ns*nk and nC register budget) were only ever run on the
# first call. A second run_kilosort() in one process, on an array with a
# different channel count, would otherwise take the first array's block size
# with no validation, and a CPU tensor would reach the Triton launch.
_CHOICE_SIG = None


if _HAVE_TRITON:

    @triton.jit
    def _tm_fused_kernel(
            B_ptr, W_ptr, iC_ptr, Aa_ptr, Im_ptr,
            NT,
            sB0, sB1, sB2,
            sW0, sW1, sW2,
            siC0, siC1,
            sA0, sA1,
            NK: tl.constexpr, NC: tl.constexpr,
            NIL: tl.constexpr, NIL_P: tl.constexpr, BLOCK_M: tl.constexpr):
        """One program per (template k, time tile).

            A[i,l,m] = sum_j weigh[i,j,k] * B[iC[j,k], l, m]
            Aa[k,m]  = max_{i,l} |A[i,l,m]|
            Im[k,m]  = (1 + argmax_{i,l} |A|) * sign(A there)

        The (i,l) axis is flattened as il = i*NK + l, which is what
        A.transpose(1,2).reshape(-1, Nfilt, M) produces, so the argmax index
        means the same thing as the stock body's. NIL_P is NIL rounded up to a
        power of two (Triton tiles must be); pad rows are forced to -1 before
        the max so they can never win.
        """
        k = tl.program_id(0)
        offs_m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < NT

        offs_il = tl.arange(0, NIL_P)
        il_mask = offs_il < NIL
        i_idx = offs_il // NK
        l_idx = offs_il % NK

        b_off = l_idx[:, None] * sB1 + offs_m[None, :] * sB2
        b_mask = il_mask[:, None] & mask_m[None, :]
        w_off = i_idx * sW0 + k * sW2

        # Two contiguous half-K accumulators summed at the end: this is
        # cuBLAS's arithmetic for this gemm, established by modelling. A
        # single ascending chain is a different answer (54% match).
        acc0 = tl.zeros((NIL_P, BLOCK_M), dtype=tl.float32)
        acc1 = tl.zeros((NIL_P, BLOCK_M), dtype=tl.float32)
        half = (NC + 1) // 2
        for j in range(NC):
            c = tl.load(iC_ptr + j * siC0 + k * siC1)
            b = tl.load(B_ptr + c * sB0 + b_off, mask=b_mask, other=0.0)
            w = tl.load(W_ptr + w_off + j * sW1, mask=il_mask, other=0.0)
            if j < half:
                acc0 = acc0 + w[:, None] * b
            else:
                acc1 = acc1 + w[:, None] * b
        acc = acc0 + acc1

        aabs = tl.where(il_mask[:, None], tl.abs(acc), -1.0)
        best = tl.max(aabs, axis=0)
        # First maximal index, matching torch.max(dim=0). max/min are exact,
        # so the reduction order here cannot change the answer.
        bidx = tl.min(tl.where(aabs == best[None, :], offs_il[:, None], NIL_P),
                      axis=0)
        sgn = tl.where(acc > 0, 1, tl.where(acc < 0, -1, 0)).to(tl.int32)
        bsgn = tl.sum(tl.where(offs_il[:, None] == bidx[None, :], sgn, 0),
                      axis=0)

        tl.store(Aa_ptr + k * sA0 + offs_m * sA1, best, mask=mask_m)
        tl.store(Im_ptr + k * sA0 + offs_m * sA1,
                 (1 + bidx).to(tl.int32) * bsgn, mask=mask_m)

    @triton.jit
    def _tm_rows_kernel(
            B_ptr, W_ptr, iC_ptr, Aa_ptr, Im_ptr,
            NT,
            sB0, sB1, sB2,
            sW0, sW1, sW2,
            siC0, siC1,
            sA0, sA1,
            NS: tl.constexpr, NS_P: tl.constexpr, NK: tl.constexpr,
            NC: tl.constexpr, BLOCK_M: tl.constexpr):
        """Same outputs as _tm_fused_kernel, with each B row loaded once.

        _tm_fused_kernel holds A as one (NS*NK padded to 64, BLOCK_M) tile,
        so each B row B[iC[j,k], l, :] is loaded NS times (once per template
        size i) plus the pad rows: 64 loads per column per j where 10 are
        distinct. Here l is an unrolled outer loop and the tile is
        (NS_P, BLOCK_M), so each (l, j) loads its B row once.

        Arithmetic: for every (i, l, m) the accumulation is the same as in
        _tm_fused_kernel -- acc0 over j < half and acc1 over j >= half, each
        an ascending chain of `acc + w * b` from zero, then acc0 + acc1. Only
        the loop nesting around that chain changes, and the chain for one
        element never sees another element.

        Argmax: torch.max(dim=0) over il = i*NK + l returns the first index
        among the maxima. Per row i, `aabs > rbest` (strict) over ascending l
        keeps the first l at which that row reaches its maximum. Then over
        rows: the global maximum is the max of the row maxima, and the first
        il among the global maxima is the smallest i*NK + rl[i] over the rows
        whose maximum equals it -- in each such row, rl[i] is the smallest l
        with that value. max, min and == are exact, so none of this has an
        order to reproduce. The sign is that of A at the chosen (i, l), as
        stock's gather + sign takes it.
        """
        k = tl.program_id(0)
        offs_m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < NT
        offs_i = tl.arange(0, NS_P)
        i_mask = offs_i < NS
        w_base = W_ptr + offs_i * sW0 + k * sW2
        half = (NC + 1) // 2
        rbest = tl.full((NS_P, BLOCK_M), -1.0, tl.float32)
        rl = tl.zeros((NS_P, BLOCK_M), tl.int32)
        rval = tl.zeros((NS_P, BLOCK_M), tl.float32)
        for l in tl.static_range(NK):
            acc0 = tl.zeros((NS_P, BLOCK_M), dtype=tl.float32)
            acc1 = tl.zeros((NS_P, BLOCK_M), dtype=tl.float32)
            for j in tl.static_range(NC):
                c = tl.load(iC_ptr + j * siC0 + k * siC1)
                b = tl.load(B_ptr + c * sB0 + l * sB1 + offs_m * sB2,
                            mask=mask_m, other=0.0)
                w = tl.load(w_base + j * sW1, mask=i_mask, other=0.0)
                if j < half:
                    acc0 = acc0 + w[:, None] * b[None, :]
                else:
                    acc1 = acc1 + w[:, None] * b[None, :]
            acc = acc0 + acc1
            aabs = tl.abs(acc)
            take = aabs > rbest
            rbest = tl.where(take, aabs, rbest)
            rl = tl.where(take, l, rl)
            rval = tl.where(take, acc, rval)
        # Pad rows (i >= NS) can never win.
        rbest = tl.where(i_mask[:, None], rbest, -1.0)
        best = tl.max(rbest, axis=0)
        il = offs_i[:, None] * NK + rl
        cand = (rbest == best[None, :]) & i_mask[:, None]
        bidx = tl.min(tl.where(cand, il, NS_P * NK), axis=0)
        v = tl.sum(tl.where(cand & (il == bidx[None, :]), rval, 0.0), axis=0)
        bsgn = tl.where(v > 0, 1, tl.where(v < 0, -1, 0)).to(tl.int32)

        tl.store(Aa_ptr + k * sA0 + offs_m * sA1, best, mask=mask_m)
        tl.store(Im_ptr + k * sA0 + offs_m * sA1,
                 (1 + bidx).to(tl.int32) * bsgn, mask=mask_m)

    @triton.jit
    def _tm_rows_v2_kernel(
            B_ptr, W_ptr, iC_ptr, Aa_ptr, Im_ptr,
            NT,
            sB0, sB1, sB2,
            sW0, sW1, sW2,
            siC0, siC1,
            sA0, sA1,
            NS: tl.constexpr, NS_P: tl.constexpr, NK: tl.constexpr,
            NC: tl.constexpr, BLOCK_M: tl.constexpr):
        """Lower-register variant of _tm_rows_kernel: collapses the per-size
        (NS_P, BLOCK_M) running-max state into 1D (BLOCK_M,) tensors while
        preserving exact smallest-(i*NK + l) tie-breaking and identical FMA
        chains."""
        k = tl.program_id(0)
        offs_m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < NT
        offs_i = tl.arange(0, NS_P)
        i_mask = offs_i < NS
        w_base = W_ptr + offs_i * sW0 + k * sW2
        half = (NC + 1) // 2

        best = tl.full((BLOCK_M,), -1.0, tl.float32)
        best_il = tl.full((BLOCK_M,), NS_P * NK, tl.int32)
        best_val = tl.zeros((BLOCK_M,), tl.float32)

        for l in tl.static_range(NK):
            acc0 = tl.zeros((NS_P, BLOCK_M), dtype=tl.float32)
            acc1 = tl.zeros((NS_P, BLOCK_M), dtype=tl.float32)
            for j in tl.static_range(NC):
                c = tl.load(iC_ptr + j * siC0 + k * siC1)
                b = tl.load(B_ptr + c * sB0 + l * sB1 + offs_m * sB2,
                            mask=mask_m, other=0.0)
                w = tl.load(w_base + j * sW1, mask=i_mask, other=0.0)
                if j < half:
                    acc0 = acc0 + w[:, None] * b[None, :]
                else:
                    acc1 = acc1 + w[:, None] * b[None, :]
            acc = acc0 + acc1
            aabs = tl.where(i_mask[:, None], tl.abs(acc), -1.0)
            l_best = tl.max(aabs, axis=0)
            l_i = tl.min(tl.where(aabs == l_best[None, :], offs_i[:, None],
                                  NS_P), axis=0)
            l_val = tl.sum(tl.where(offs_i[:, None] == l_i[None, :], acc, 0.0),
                           axis=0)
            l_il = l_i * NK + l
            take = (l_best > best) | ((l_best == best) & (l_il < best_il))
            best = tl.where(take, l_best, best)
            best_il = tl.where(take, l_il, best_il)
            best_val = tl.where(take, l_val, best_val)

        bsgn = tl.where(best_val > 0, 1,
                        tl.where(best_val < 0, -1, 0)).to(tl.int32)
        tl.store(Aa_ptr + k * sA0 + offs_m * sA1, best, mask=mask_m)
        tl.store(Im_ptr + k * sA0 + offs_m * sA1,
                 (1 + best_il).to(tl.int32) * bsgn, mask=mask_m)

    @triton.jit
    def _amax_kernel(Aa_ptr, iC2_ptr, Am_ptr, NT, Nfilt, sA0, sA1,
                     NC2: tl.constexpr, BLOCK_M: tl.constexpr):
        """Am[k,m] = max_p Aa[iC2[p,k], m].

        iC2_flat is (NC2*Nfilt,) laid out p-major, so entry (p,k) sits at
        p*Nfilt + k. Replaces the index_select that materialised a
        (NC2, Nfilt, M) copy -- 1.5 GB per chunk at production shapes.
        """
        k = tl.program_id(0)
        offs_m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < NT
        acc = tl.full((BLOCK_M,), float('-inf'), dtype=tl.float32)
        for p in range(NC2):
            c = tl.load(iC2_ptr + p * Nfilt + k)
            acc = tl.maximum(acc, tl.load(Aa_ptr + c * sA0 + offs_m * sA1,
                                          mask=mask_m, other=float('-inf')))
        tl.store(Am_ptr + k * sA0 + offs_m * sA1, acc, mask=mask_m)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _run(B, weigh, iC, iC2_flat, nC2, Nfilt, As, imaxs, Amaxs, cfg,
         need_amax=True):
    """Fill As / imaxs (and Amaxs if need_amax) in place from the full-width B.
    One launch each -- the fused body needs no column tiling, since output
    column m reads only B[:, :, m].

    need_amax=False leaves Amaxs untouched. The caller passes it only when the
    peak selection does not read Amaxs (fused_peaks.try_mask_nbr, validated).
    """
    kind, block_m, num_warps = cfg
    NT = B.shape[-1]
    ns, nC, _ = weigh.shape
    nk = B.shape[1]
    nil = ns * nk
    grid = (Nfilt, triton.cdiv(NT, block_m))
    args = (B, weigh, iC, As, imaxs, NT,
            B.stride(0), B.stride(1), B.stride(2),
            weigh.stride(0), weigh.stride(1), weigh.stride(2),
            iC.stride(0), iC.stride(1),
            As.stride(0), As.stride(1))
    if kind == 'rows2':
        _tm_rows_v2_kernel[grid](
            *args, NS=ns, NS_P=_next_pow2(ns), NK=nk, NC=nC, BLOCK_M=block_m,
            num_warps=num_warps, num_stages=1)
    elif kind == 'rows':
        _tm_rows_kernel[grid](
            *args, NS=ns, NS_P=_next_pow2(ns), NK=nk, NC=nC, BLOCK_M=block_m,
            num_warps=num_warps, num_stages=1)
    else:
        _tm_fused_kernel[grid](
            *args, NK=nk, NC=nC, NIL=nil, NIL_P=_next_pow2(nil),
            BLOCK_M=block_m, num_warps=num_warps, num_stages=1)
    if need_amax:
        amax_bm = 128 if kind in ('rows', 'rows2') else block_m
        amax_w = 4 if kind in ('rows', 'rows2') else num_warps
        _amax_kernel[(Nfilt, triton.cdiv(NT, amax_bm))](
            As, iC2_flat, Amaxs, NT, Nfilt, As.stride(0), As.stride(1),
            NC2=nC2, BLOCK_M=amax_bm, num_warps=amax_w, num_stages=1)


def _eligible(B, weigh, iC, As, imaxs, Amaxs):
    """Cheap structural preconditions. Anything unusual falls back to stock
    rather than being handled -- the fused path is an optimisation, not a
    second implementation to keep in sync."""
    if not _HAVE_TRITON or os.environ.get('KILOSORT_NO_FUSED_DETECT'):
        return False
    if not (B.is_cuda and B.dtype == torch.float32):
        return False
    if weigh.dtype != torch.float32 or As.dtype != torch.float32:
        return False
    if Amaxs.dtype != torch.float32 or imaxs.dtype != torch.int32:
        return False
    if iC.dtype not in (torch.int32, torch.int64):
        return False
    ns, nC, _ = weigh.shape
    nk = B.shape[1]
    # Register budget: the kernel holds two (NIL_P, BLOCK_M) accumulators.
    if ns * nk > 128 or nC > 32:
        return False
    return True


def _signature(B, weigh, iC, As, imaxs, Amaxs, nC2, Nfilt):
    """Everything a validated choice depends on: shapes, dtypes, device."""
    return (B.device, B.dtype, weigh.dtype, iC.dtype,
            As.dtype, imaxs.dtype, Amaxs.dtype,
            tuple(B.shape), tuple(weigh.shape), tuple(iC.shape),
            tuple(As.shape), int(nC2), int(Nfilt))


def _configs_for(weigh, B):
    """The ladder minus 'rows' configs whose unrolled body would be too big
    to compile quickly (the l and j loops are unrolled: nk * nC copies)."""
    ns, nC, _ = weigh.shape
    nk = B.shape[1]
    if nk * nC <= 256 and ns <= 16:
        return _CONFIGS
    return tuple(c for c in _CONFIGS if c[0] not in ('rows', 'rows2'))


def try_fill(B, weigh, iC, iC2_flat, nC2, Nfilt, As, imaxs, Amaxs, stock_fill,
             need_amax=True):
    """Fill the three peak buffers, fused if it is provably safe to.

    Returns True if the buffers are filled and the caller should do nothing
    else. On the first call of a process this runs `stock_fill` (which fills
    the buffers) and then every candidate config into scratch buffers,
    comparing all three element by element; the fastest config that is exactly
    equal is kept for the rest of the sort. It returns True in that case too --
    the stock result is already in place and is the one used for this batch.

    need_amax=False skips the Amaxs fill on the fused path once a config is
    chosen (the validating call and the stock path always fill it).
    """
    global _CHOICE, _CHOICE_SIG

    sig = _signature(B, weigh, iC, As, imaxs, Amaxs, nC2, Nfilt)
    if sig != _CHOICE_SIG:
        # Different shapes, dtypes or device from the ones that were checked.
        # Nothing that was validated applies here, so validate again.
        if _CHOICE is not None:
            logger.info('fused detection: inputs changed shape or dtype, '
                        're-validating against the stock loop')
        _CHOICE = None
        _CHOICE_SIG = sig

    if _CHOICE is False:
        return False
    if _CHOICE is not None:
        _run(B, weigh, iC, iC2_flat, nC2, Nfilt, As, imaxs, Amaxs, _CHOICE,
             need_amax=need_amax)
        return True

    if not _eligible(B, weigh, iC, As, imaxs, Amaxs):
        _CHOICE = False
        if not _HAVE_TRITON:
            logger.info(f'fused detection unavailable (no triton: {_TRITON_ERR})')
        return False

    # First batch: stock result is the reference, and is what this batch uses.
    stock_fill()
    fA = torch.empty_like(As)
    fI = torch.empty_like(imaxs)
    fM = torch.empty_like(Amaxs)
    passed = []
    ladder = _configs_for(weigh, B)
    for cfg in ladder:
        try:
            _run(B, weigh, iC, iC2_flat, nC2, Nfilt, fA, fI, fM, cfg)
            ok = (torch.equal(fA, As) and torch.equal(fI, imaxs)
                  and torch.equal(fM, Amaxs))
        except Exception as e:
            logger.debug(f'fused detect config {cfg} failed to run: {e}')
            continue
        if not ok:
            logger.debug(f'fused detect config {cfg} is not bit-identical')
            continue
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            _run(B, weigh, iC, iC2_flat, nC2, Nfilt, fA, fI, fM, cfg)
        torch.cuda.synchronize()
        passed.append(((time.perf_counter() - t0) / 3, cfg))
        # First candidate is the one validated in development; if it passes
        # and is fast there is nothing to gain from compiling the rest.
        if cfg == ladder[0]:
            break
    del fA, fI, fM

    if not passed:
        _CHOICE = False
        logger.info('fused detection disabled: no bit-identical config on this '
                    'device; using the stock template_match loop')
        return True

    dt, cfg = min(passed)
    _CHOICE = cfg
    logger.info(f'fused detection enabled: kernel={cfg[0]} BLOCK_M={cfg[1]} '
                f'warps={cfg[2]}, '
                f'bit-identical to the stock loop on batch 0 '
                f'({As.numel()*3:,} elements), {dt*1e3:.1f} ms/batch')
    return True
