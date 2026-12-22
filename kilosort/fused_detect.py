"""Fused Triton kernel for the inner loop of spikedetect.template_match."""
import logging
import os
import time

import torch

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception as _e:  # pragma: no cover
    _HAVE_TRITON = False
    _TRITON_ERR = _e

_CONFIGS = (
    ('rows2', 128, 1), ('rows2', 64, 1),
    ('tile', 128, 4), ('tile', 128, 2), ('tile', 64, 2),
    ('tile', 64, 4), ('tile', 256, 4), ('tile', 32, 2),
)
# Tried first on cards before Volta (sm_70). The kernels above shuffle their 2-D
# tiles between threads through shared memory (450-1000 barriers per program),
# which dominates on Maxwell: Quadro M4000, 512 channels, 602 ms/batch for
# 'rows2' against 63 ms for 'lane'. Newer cards keep the ladder above.
_OLD_GPU_CONFIGS = (('lane', 128, 1), ('lane', 512, 4))
LANE_PAD = 512
_CHOICE = None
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
        k = tl.program_id(0).to(tl.int64)
        offs_m = (tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        mask_m = offs_m < NT

        offs_il = tl.arange(0, NIL_P)
        il_mask = offs_il < NIL
        i_idx = offs_il // NK
        l_idx = offs_il % NK

        b_off = l_idx[:, None].to(tl.int64) * sB1 + offs_m[None, :] * sB2
        b_mask = il_mask[:, None] & mask_m[None, :]
        w_off = i_idx.to(tl.int64) * sW0 + k * sW2

        acc0 = tl.zeros((NIL_P, BLOCK_M), dtype=tl.float32)
        acc1 = tl.zeros((NIL_P, BLOCK_M), dtype=tl.float32)
        half = (NC + 1) // 2
        for j in range(NC):
            c = tl.load(iC_ptr + j * siC0 + k * siC1).to(tl.int64)
            b = tl.load(B_ptr + c * sB0 + b_off, mask=b_mask, other=0.0)
            w = tl.load(W_ptr + w_off + j * sW1, mask=il_mask, other=0.0)
            if j < half:
                acc0 = acc0 + w[:, None] * b
            else:
                acc1 = acc1 + w[:, None] * b
        acc = acc0 + acc1

        aabs = tl.where(il_mask[:, None], tl.abs(acc), -1.0)
        best = tl.max(aabs, axis=0)
        bidx = tl.min(tl.where(aabs == best[None, :], offs_il[:, None], NIL_P), axis=0)
        sgn = tl.where(acc > 0, 1, tl.where(acc < 0, -1, 0)).to(tl.int32)
        bsgn = tl.sum(tl.where(offs_il[:, None] == bidx[None, :], sgn, 0), axis=0)

        tl.store(Aa_ptr + k * sA0 + offs_m * sA1, best, mask=mask_m)
        tl.store(Im_ptr + k * sA0 + offs_m * sA1, (1 + bidx).to(tl.int32) * bsgn, mask=mask_m)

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
        """Low-register row-unrolled split-K FMA template detection kernel."""
        k = tl.program_id(0).to(tl.int64)
        offs_m = (tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        mask_m = offs_m < NT
        offs_i = tl.arange(0, NS_P)
        i_mask = offs_i < NS
        w_base = W_ptr + offs_i.to(tl.int64) * sW0 + k * sW2
        half = (NC + 1) // 2

        best = tl.full((BLOCK_M,), -1.0, tl.float32)
        best_il = tl.full((BLOCK_M,), NS_P * NK, tl.int32)
        best_val = tl.zeros((BLOCK_M,), tl.float32)

        for l in tl.static_range(NK):
            acc0 = tl.zeros((NS_P, BLOCK_M), dtype=tl.float32)
            acc1 = tl.zeros((NS_P, BLOCK_M), dtype=tl.float32)
            for j in tl.static_range(NC):
                c = tl.load(iC_ptr + j * siC0 + k * siC1).to(tl.int64)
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
            l_i = tl.min(tl.where(aabs == l_best[None, :], offs_i[:, None], NS_P), axis=0)
            l_val = tl.sum(tl.where(offs_i[:, None] == l_i[None, :], acc, 0.0), axis=0)
            l_il = l_i * NK + l
            take = (l_best > best) | ((l_best == best) & (l_il < best_il))
            best = tl.where(take, l_best, best)
            best_il = tl.where(take, l_il, best_il)
            best_val = tl.where(take, l_val, best_val)

        bsgn = tl.where(best_val > 0, 1, tl.where(best_val < 0, -1, 0)).to(tl.int32)
        tl.store(Aa_ptr + k * sA0 + offs_m * sA1, best, mask=mask_m)
        tl.store(Im_ptr + k * sA0 + offs_m * sA1, (1 + best_il).to(tl.int32) * bsgn, mask=mask_m)

    @triton.jit
    def _tm_lane_kernel(
            B_ptr, W_ptr, iC_ptr, Aa_ptr, Im_ptr,
            NT, sB0, sB1, siC0, siC1, sA0,
            NS: tl.constexpr, NK: tl.constexpr, NC: tl.constexpr,
            BLOCK_M: tl.constexpr):
        """1-D-block kernel: every thread owns its samples, so nothing is shuffled.

        `B` rows are padded to a multiple of BLOCK_M (loads need no mask and
        vectorise); `W` is contiguous (Nfilt, NC, NS). The repeated loads are
        merged by the compiler.
        """
        k = tl.program_id(0).to(tl.int64)
        offs_m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < NT
        w_base = W_ptr + k * (NC * NS)
        half = (NC + 1) // 2

        best = tl.full((BLOCK_M,), -1.0, tl.float32)
        best_il = tl.full((BLOCK_M,), NS * NK, tl.int32)
        best_val = tl.zeros((BLOCK_M,), tl.float32)
        for l in range(NK):
            for i in tl.static_range(NS):
                acc0 = tl.zeros((BLOCK_M,), tl.float32)
                acc1 = tl.zeros((BLOCK_M,), tl.float32)
                for j in tl.static_range(NC):
                    c = tl.load(iC_ptr + j * siC0 + k * siC1).to(tl.int64)
                    b = tl.load(B_ptr + c * sB0 + l * sB1 + offs_m)
                    w = tl.load(w_base + j * NS + i)
                    if j < half:
                        acc0 = acc0 + w * b
                    else:
                        acc1 = acc1 + w * b
                acc = acc0 + acc1
                aabs = tl.abs(acc)
                il = i * NK + l
                take = (aabs > best) | ((aabs == best) & (il < best_il))
                best = tl.where(take, aabs, best)
                best_il = tl.where(take, il, best_il)
                best_val = tl.where(take, acc, best_val)

        bsgn = tl.where(best_val > 0, 1, tl.where(best_val < 0, -1, 0)).to(tl.int32)
        tl.store(Aa_ptr + k * sA0 + offs_m, best, mask=mask_m)
        tl.store(Im_ptr + k * sA0 + offs_m, (1 + best_il).to(tl.int32) * bsgn, mask=mask_m)

    @triton.jit
    def _amax_kernel(Aa_ptr, iC2_ptr, Am_ptr, NT, Nfilt, sA0, sA1,
                     NC2: tl.constexpr, BLOCK_M: tl.constexpr):
        k = tl.program_id(0).to(tl.int64)
        offs_m = (tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        mask_m = offs_m < NT
        acc = tl.full((BLOCK_M,), float('-inf'), dtype=tl.float32)
        for p in range(NC2):
            c = tl.load(iC2_ptr + p * Nfilt + k).to(tl.int64)
            acc = tl.maximum(acc, tl.load(Aa_ptr + c * sA0 + offs_m * sA1,
                                          mask=mask_m, other=float('-inf')))
        tl.store(Am_ptr + k * sA0 + offs_m * sA1, acc, mask=mask_m)


def _run(B, weigh, iC, iC2_flat, nC2, Nfilt, As, imaxs, Amaxs, cfg, need_amax=True):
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
            *args, NS=ns, NS_P=triton.next_power_of_2(ns), NK=nk, NC=nC, BLOCK_M=block_m,
            num_warps=num_warps, num_stages=1)
    elif kind == 'lane':
        Bp = torch.empty((B.shape[0], nk, triton.cdiv(NT, LANE_PAD) * LANE_PAD),
                         dtype=B.dtype, device=B.device)
        Bp[:, :, :NT] = B
        _tm_lane_kernel[grid](
            Bp, weigh.permute(2, 1, 0).contiguous(), iC, As, imaxs, NT,
            Bp.stride(0), Bp.stride(1), iC.stride(0), iC.stride(1), As.stride(0),
            NS=ns, NK=nk, NC=nC, BLOCK_M=block_m, num_warps=num_warps, num_stages=1)
    else:
        _tm_fused_kernel[grid](
            *args, NK=nk, NC=nC, NIL=nil, NIL_P=triton.next_power_of_2(nil),
            BLOCK_M=block_m, num_warps=num_warps, num_stages=1)
    if need_amax:
        amax_bm, amax_w = {'rows2': (128, 4), 'lane': (1024, 8)}.get(
            kind, (block_m, num_warps))
        _amax_kernel[(Nfilt, triton.cdiv(NT, amax_bm))](
            As, iC2_flat, Amaxs, NT, Nfilt, As.stride(0), As.stride(1),
            NC2=nC2, BLOCK_M=amax_bm, num_warps=amax_w, num_stages=1)


def _eligible(B, weigh, iC, As, imaxs, Amaxs):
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
    return ns * nk <= 128 and nC <= 32


def _signature(B, weigh, iC, As, imaxs, Amaxs, nC2, Nfilt):
    return (B.device, B.dtype, weigh.dtype, iC.dtype,
            As.dtype, imaxs.dtype, Amaxs.dtype,
            tuple(B.shape), tuple(weigh.shape), tuple(iC.shape),
            tuple(As.shape), int(nC2), int(Nfilt))


def _configs_for(weigh, B):
    ns, nC, _ = weigh.shape
    nk = B.shape[1]
    if nk * nC <= 256 and ns <= 16:
        if B.is_cuda and torch.cuda.get_device_capability(B.device)[0] < 7:
            return _OLD_GPU_CONFIGS + _CONFIGS
        return _CONFIGS
    return tuple(c for c in _CONFIGS if c[0] != 'rows2')


def try_fill(B, weigh, iC, iC2_flat, nC2, Nfilt, As, imaxs, Amaxs, stock_fill,
             need_amax=True):
    """Fill `As`, `imaxs` (and `Amaxs` if `need_amax`), validating bit-identity on batch 0."""
    global _CHOICE, _CHOICE_SIG

    sig = _signature(B, weigh, iC, As, imaxs, Amaxs, nC2, Nfilt)
    if sig != _CHOICE_SIG:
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

    stock_fill()
    fA = torch.empty_like(As)
    fI = torch.empty_like(imaxs)
    fM = torch.empty_like(Amaxs)
    passed = []
    ladder = _configs_for(weigh, B)
    for cfg in ladder:
        try:
            _run(B, weigh, iC, iC2_flat, nC2, Nfilt, fA, fI, fM, cfg)
            ok = (torch.equal(fA, As) and torch.equal(fI, imaxs) and torch.equal(fM, Amaxs))
        except Exception as e:
            logger.debug(f'fused detect config {cfg} failed to run: {e}')
            continue
        if not ok:
            continue
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            _run(B, weigh, iC, iC2_flat, nC2, Nfilt, fA, fI, fM, cfg)
        torch.cuda.synchronize()
        passed.append(((time.perf_counter() - t0) / 3, cfg))
        if cfg == ladder[0]:
            break
    del fA, fI, fM

    if not passed:
        _CHOICE = False
        logger.info('fused detection disabled: using stock template_match loop')
        return True

    dt, cfg = min(passed)
    _CHOICE = cfg
    logger.info(
        f'fused detection enabled: kernel={cfg[0]} BLOCK_M={cfg[1]} warps={cfg[2]}, '
        f'bit-identical to the stock loop on batch 0 ({As.numel()*3:,} elements), {dt*1e3:.1f} ms/batch'
    )
    return True
