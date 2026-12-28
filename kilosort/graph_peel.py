"""The peel loop of template_matching.run_matching, replayed as a CUDA graph.

The loop launches ~100 rounds of small kernels per batch from Python and waits
for the GPU in each one, so the GPU is idle most of the time. Here a block of
rounds is recorded once and replayed with one call.

Output is bit-identical: same kernels, same peaks, same order of subtraction.
Accepted peaks are more than nt samples apart, so a block of nt + 1 samples
holds at most one and the block index is the spike slot (no nonzero()). Tied
peaks break that rule; they set a flag and the caller redoes the batch with the
loop. The first VALIDATE_BATCHES batches run both ways, and any difference or
error turns this off for the rest of the sort.

KILOSORT_NO_GRAPH_PEEL=1 turns it off, as does the off switch of any kernel it reuses.
"""
import logging
import os

import torch

from kilosort import fused_peel as fp, fused_peel_cond as fc, fused_peel_max as fm

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:  # pragma: no cover
    _HAVE_TRITON = False

VALIDATE_BATCHES = 5
UNROLL = 10
_SWITCHES = ('KILOSORT_NO_GRAPH_PEEL', 'KILOSORT_NO_FUSED_PEEL', 'KILOSORT_NO_PEEL_COND',
             'KILOSORT_NO_PEEL_STORE', 'KILOSORT_NO_PEEL_LUT', 'KILOSORT_NO_PEEL_COLMAX')


if _HAVE_TRITON:

    @triton.jit
    def _pick(MASK, CMAX, IMAX, B, S, POS, YI, AMP, HT, HY, HA, HS, RND, FLAG, NT, sB, nslot, STEP: tl.constexpr, BLOCK: tl.constexpr):
        s = tl.program_id(0)
        o = tl.arange(0, BLOCK); c = s * STEP + o
        m = tl.load(MASK + c, mask=(o < STEP) & (c < NT), other=0).to(tl.int32)
        n = tl.sum(m, axis=0)
        r = tl.load(RND).to(tl.int64) * nslot + s
        if n == 0:
            tl.store(POS + s, -1); tl.store(HT + r, -1)
        else:
            if n > 1:
                tl.store(FLAG, 1)
            t = tl.max(tl.where(m != 0, c, -1), axis=0).to(tl.int64)
            y = tl.load(IMAX + t)
            a = tl.load(B + y * sB + t) * tl.load(S + y)
            tl.store(POS + s, t); tl.store(YI + s, y); tl.store(AMP + s, a)
            tl.store(HT + r, t); tl.store(HY + r, y); tl.store(HA + r, a); tl.store(HS + r, tl.load(CMAX + t))

    @triton.jit
    def _sub(OUT, SRC, POS, YI, AMP, RANK, LUT, NLIVE, phase, n_row, n_t, off0, NT, sLUT, sO, sSy, sSr, sSt, R: tl.constexpr, BT: tl.constexpr):
        s = tl.program_id(0); k = tl.program_id(1)
        p = tl.load(POS + s)
        if p >= 0:
            if (tl.load(RANK + s) & 1) == phase:
                y = tl.load(YI + s)
                if k < tl.load(NLIVE + y):
                    r = tl.load(LUT + y * sLUT + k).to(tl.int64) * R + tl.arange(0, R)
                    o = tl.arange(0, BT).to(tl.int64)
                    m = (r[:, None] < n_row) & (o[None, :] < n_t)
                    src = tl.load(SRC + y * sSy + r[:, None] * sSr + o[None, :] * sSt, mask=m, other=0.0)
                    col = p + off0 + o
                    m = m & ((col[None, :] >= 0) & (col[None, :] < NT))
                    ptr = OUT + r[:, None] * sO + col[None, :]
                    v = tl.load(AMP + s) * src
                    tl.store(ptr, tl.load(ptr, mask=m, other=0.0) - v, mask=m)

    @triton.jit
    def _regroup(B, M, I, POS, YI, LUT, NLIVE, n_row, NT, sB, sM, sLUT, nt, NW, G: tl.constexpr, BT: tl.constexpr):
        s = tl.program_id(0); k = tl.program_id(1)
        p = tl.load(POS + s)
        if p >= 0:
            y = tl.load(YI + s)
            if k < tl.load(NLIVE + y):
                g = tl.load(LUT + y * sLUT + k).to(tl.int64)
                o = tl.arange(0, BT); cols = p - nt + o
                cm = (o < NW) & (cols >= 0) & (cols < NT)
                rows = g * G + tl.arange(0, G); rm = rows < n_row
                v = tl.load(B + rows[:, None] * sB + cols[None, :], mask=rm[:, None] & cm[None, :], other=float('-inf'))
                idx = fm._lowest_argmax(v, rows.to(tl.int32), rm)
                tl.store(M + g * sM + cols, tl.load(B + idx.to(tl.int64) * sB + cols, mask=cm, other=0.0), mask=cm)
                tl.store(I + g * sM + cols, idx, mask=cm)


class GraphPeel:
    """Fixed buffers plus the recorded graph, for one template set and batch shape."""

    def __init__(self, uc, ctc, nt, NT, n_chan, Th, rounds):
        unroll = UNROLL if rounds % UNROLL == 0 else 1
        self.n_ok = 0
        dev = ctc.device; n = ctc.shape[0]; self.nt, self.NT, self.n, self.rounds, self.unroll = nt, NT, n, rounds, unroll
        self.X = torch.zeros((n_chan, NT), device=dev); self.B = torch.zeros((n, NT), device=dev)
        self.s, self.U, self.cp, self.Th2 = uc['s'], uc['U_time'], ctc.permute(1, 0, 2), float(Th) ** 2
        self.lx, self.lb, self.lg = fp._get_tile_lut(self.U), fp._get_tile_lut(self.cp), fp._get_tile_lut(self.cp, block_r=fm.GROUP)
        self.ng = triton.cdiv(n, fm.GROUP); self.ns = triton.cdiv(NT, nt + 1); z = lambda *s, d=torch.float32: torch.zeros(s, dtype=d, device=dev)
        self.M, self.I = z(self.ng, NT), z(self.ng, NT, d=torch.int32)
        self.V, self.J, self.cmax, self.mask = z(NT), z(NT, d=torch.int64), z(NT), z(NT, d=torch.bool)
        self.pos, self.yi, self.amp, self.rank = z(self.ns, d=torch.int64), z(self.ns, d=torch.int64), z(self.ns), z(self.ns, d=torch.int64)
        self.HT, self.HY, self.HA, self.HS = z(rounds, self.ns, d=torch.int64), z(rounds, self.ns, d=torch.int64), z(rounds, self.ns), z(rounds, self.ns)
        self.r, self.flag = z(1, d=torch.int64), z(1, d=torch.int32)
        self._round(); torch.cuda.synchronize()          # compile outside the capture
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            for _ in range(unroll): self._round()

    def _round(self):
        nt, NT, BT = self.nt, self.NT, triton.next_power_of_2(2 * self.nt + 1)
        fm._combine_kernel[(triton.cdiv(NT, fm.BLOCK_T),)](self.M, self.I, self.V, self.J, self.ng, NT, self.M.stride(0), BLOCK_T=fm.BLOCK_T, num_warps=4)
        fc._run(self.V, self.cmax, self.mask, nt, self.Th2, fc._CONFIGS[0])
        _pick[(self.ns,)](self.mask, self.cmax, self.J, self.B, self.s, self.pos, self.yi, self.amp, self.HT, self.HY, self.HA, self.HS, self.r, self.flag,
                          NT, self.B.stride(0), self.ns, STEP=nt + 1, BLOCK=triton.next_power_of_2(nt + 1), num_warps=2)
        ok = self.pos >= 0
        self.rank.copy_(torch.cumsum(ok, 0) - 1)
        self.flag.logical_or_((ok[1:] & ok[:-1] & (self.pos[1:] - self.pos[:-1] <= nt)).any())
        for out, src, off, (lut, nl, mx) in ((self.X, self.U, -(nt // 2), self.lx), (self.B, self.cp, -nt, self.lb)):
            for ph in (0, 1):
                _sub[(self.ns, mx)](out, src, self.pos, self.yi, self.amp, self.rank, lut, nl, ph, src.shape[1], src.shape[2], off, NT, lut.stride(0), out.stride(0),
                                    src.stride(0), src.stride(1), src.stride(2), R=fp.BLOCK_R, BT=triton.next_power_of_2(src.shape[2]), num_warps=4, num_stages=1, enable_fp_fusion=False)
        lut, nl, mx = self.lg
        _regroup[(self.ns, mx)](self.B, self.M, self.I, self.pos, self.yi, lut, nl, self.n, NT, self.B.stride(0), self.M.stride(0), lut.stride(0), nt, 2 * nt + 1, G=fm.GROUP, BT=BT, num_warps=4)
        self.r.add_(1)

    def peel(self, X, B):
        """Returns (st, amps, th_amps, Xres, Bres, tie). Xres/Bres are reused by the next call."""
        self.X.copy_(X); self.B.copy_(B); self.r.zero_(); self.flag.zero_(); self.HT.fill_(-1)
        fm._group_max_kernel[(self.ng, triton.cdiv(self.NT, fm.BLOCK_T))](self.B, self.M, self.I, self.n, self.NT, self.B.stride(0), self.M.stride(0), G=fm.GROUP, BLOCK_T=fm.BLOCK_T, num_warps=4)
        for i in range(self.unroll, self.rounds + 1, self.unroll):
            self.g.replay()
            if i < self.rounds and not bool((self.HT[i - 1] >= 0).any()):
                break                    # a round without peaks changes nothing, so the rest are empty too
        k = torch.nonzero(self.HT.view(-1) >= 0)[:, 0]    # round first, then time: the order run_matching stores
        return torch.stack((self.HT.view(-1)[k], self.HY.view(-1)[k]), 1), self.HA.view(-1)[k][:, None], self.HS.view(-1)[k][:, None] ** 0.5, self.X, self.B, bool(self.flag)


def _bits_equal(a, b):
    if a.shape != b.shape:
        return False
    if a.dtype == torch.float32:
        a, b = a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)
    return torch.equal(a, b)


def _disable(uc, why):
    uc['graph_peel'] = False
    logger.info(f'graph peel disabled: {why}')


def run(uc, X, B, ctc, nt, Th, max_peels):
    """Peel one batch. Returns (st, amps, th_amps, Xres, Bres, capped), or None when
    the caller has to run the loop. X and B are left untouched."""
    gp = uc.get('graph_peel')
    if gp is False:
        return None
    if gp is None:
        if (not _HAVE_TRITON or not X.is_cuda or int(max_peels) < 1 or ctc.shape[0] == 0
                or any(t.dtype != torch.float32 for t in (X, B, ctc, uc['U_time'], uc['s']))
                or X.shape[1] < 2 * nt + 1 or any(os.environ.get(k) for k in _SWITCHES)):
            uc['graph_peel'] = False
            return None
        try:
            gp = uc['graph_peel'] = GraphPeel(
                uc, ctc, nt, int(X.shape[1]), int(X.shape[0]), Th, int(max_peels))
        except Exception as e:
            _disable(uc, f'{type(e).__name__}: {str(e)[:200]}')
            return None
    if X.shape != gp.X.shape or B.shape != gp.B.shape:
        return None
    try:
        st, amps, th_amps, Xr, Br, tie = gp.peel(X, B)
    except Exception as e:
        _disable(uc, f'{type(e).__name__}: {str(e)[:200]}')
        return None
    if tie:
        uc['n_graph_ties'] = uc.get('n_graph_ties', 0) + 1
        return None
    return st, amps, th_amps, Xr, Br, bool((gp.HT[-1] >= 0).any())


def trusted(uc):
    """False while batches still have to be checked against the loop."""
    gp = uc.get('graph_peel')
    return bool(gp) and gp.n_ok >= VALIDATE_BATCHES


def check(uc, out, ref):
    """Compare a graph result with the loop's (st, amps, th_amps, Xres, B)."""
    if not all(_bits_equal(a, b) for a, b in zip(out, ref)):
        _disable(uc, 'output differs from the peel loop')
        return
    gp = uc['graph_peel']
    gp.n_ok += 1
    if gp.n_ok == VALIDATE_BATCHES:
        logger.info(f'graph peel enabled: bit-identical on {gp.n_ok} batches')
