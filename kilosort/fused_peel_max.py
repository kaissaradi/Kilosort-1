"""The peel's `torch.max(B, 0)` without re-reading all of B on every peel.

run_matching starts every peel with

    Cfmax, imax = torch.max(B, 0)          # B: (n_units, NT)

and at production shapes (20260505A/data019: 2088 units, NT=10122) that one
reduction reads 85 MB per peel, ~80 peels per batch: 32 ms of the ~75 ms of GPU
work in a batch (torch.profiler, RTX A2000), more than the gemm that builds B.

But a peel changes very little of B. Its subtract is

    B[:, iX + (-nt..nt)] -= amp * ctc[:, iY, :]

and for a unit y most rows of ctc[:, y, :] are bitwise +0.0 (units with no
channel in common). With amp > 0, B - amp * (+0.0) == B exactly, -0.0 included,
so only the rows where ctc[:, y, :] is "live" (not bitwise all +0.0) can change,
and only in the 2nt+1 columns of each spike's window. fused_peel.peel_subtract
returns True exactly when that holds for the whole peel (all windows disjoint,
all amp > 0); otherwise everything is assumed changed.

So B's rows are cut into groups of GROUP consecutive rows, and the per-group
column max and argmax are kept in two small tables (n_groups, NT). Each peel:

  * combine: the column max over the group tables -- n_groups rows instead of
    n_units;
  * after the subtract, recompute the table entries of the live groups of each
    spike's unit, in that spike's window (fused_peel's live-tile table at
    GROUP-row granularity); a peel where peel_subtract returned False
    recomputes every group.

EXACTNESS. There is no arithmetic here, only selection. torch.max(dim=0) on
CUDA returns, per column, the maximum and the LOWEST index among the entries
equal to it (ATen's GreaterOrNan: on a == b the lower index wins; a NaN beats
any number and the lowest-index NaN wins). The group kernels take the lowest
row among the entries equal to the group maximum, with NaNs first, and read the
returned value back from B at that row, so the bits are that element's
(-0.0 vs +0.0, NaN payload). The combine walks the groups in ascending row
order and replaces only on strictly greater (or on the first NaN), which keeps
the earlier group -- the lower index -- on ties. The tables are exact for the
current B because every entry whose rows could have changed is recomputed from
the current B after the subtract (a separate launch, so it sees both phases).

Not trusted all the same: for the first VALIDATE_PEELS peels of a process the
result is compared with torch.max(B, 0) bit for bit, and any difference turns
this off for the rest of the process. KILOSORT_NO_PEEL_COLMAX=1 (check-only)
turns it off.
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

GROUP = 64
BLOCK_T = 128
VALIDATE_PEELS = 300

# None = validating, True = on, False = off for the rest of the process.
_CHOICE = None
_VALIDATED = 0


if _HAVE_TRITON:

    @triton.jit
    def _lowest_argmax(v, rows, rm):
        """Per column of v (G, T): the lowest row among the maxima, NaN first
        (rows outside rm ignored)."""
        BIG: tl.constexpr = 2147483647
        isn = (v != v) & rm[:, None]
        vv = tl.where(isn | (~rm[:, None]), float('-inf'), v)
        best = tl.max(vv, axis=0)
        idx = tl.min(tl.where((vv == best[None, :]) & rm[:, None],
                              rows[:, None], BIG), axis=0)
        has_nan = tl.max(isn.to(tl.int32), axis=0) > 0
        nan_idx = tl.min(tl.where(isn, rows[:, None], BIG), axis=0)
        return tl.where(has_nan, nan_idx, idx)

    @triton.jit
    def _group_max_kernel(B_ptr, Mg_ptr, Ig_ptr, n_row, NT, sB0, sM0,
                          G: tl.constexpr, BLOCK_T: tl.constexpr):
        g = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
        cm = cols < NT
        rows = g * G + tl.arange(0, G)
        rm = rows < n_row
        v = tl.load(B_ptr + rows[:, None].to(tl.int64) * sB0 + cols[None, :],
                    mask=rm[:, None] & cm[None, :], other=float('-inf'))
        idx = _lowest_argmax(v, rows, rm)
        best = tl.load(B_ptr + idx.to(tl.int64) * sB0 + cols, mask=cm, other=0.0)
        tl.store(Mg_ptr + g * sM0 + cols, best, mask=cm)
        tl.store(Ig_ptr + g * sM0 + cols, idx, mask=cm)

    @triton.jit
    def _regroup_kernel(B_ptr, Mg_ptr, Ig_ptr, POS_ptr, YI_ptr, LUT_ptr,
                        NLIVE_ptr, n_row, NT, sB0, sM0, sLUT, sP, sY, nt, NW,
                        G: tl.constexpr, BLOCK_T: tl.constexpr):
        """Program (s, k): recompute group LUT[y_s][k] in spike s's window."""
        s = tl.program_id(0)
        k = tl.program_id(1)
        y = tl.load(YI_ptr + s * sY)
        if k < tl.load(NLIVE_ptr + y):
            g = tl.load(LUT_ptr + y * sLUT + k)
            p = tl.load(POS_ptr + s * sP)
            offs = tl.arange(0, BLOCK_T)
            cols = p - nt + offs
            cm = (offs < NW) & (cols >= 0) & (cols < NT)
            rows = g * G + tl.arange(0, G)
            rm = rows < n_row
            v = tl.load(B_ptr + rows[:, None].to(tl.int64) * sB0 + cols[None, :],
                        mask=rm[:, None] & cm[None, :], other=float('-inf'))
            idx = _lowest_argmax(v, rows, rm)
            best = tl.load(B_ptr + idx.to(tl.int64) * sB0 + cols, mask=cm,
                           other=0.0)
            tl.store(Mg_ptr + g * sM0 + cols, best, mask=cm)
            tl.store(Ig_ptr + g * sM0 + cols, idx, mask=cm)

    @triton.jit
    def _combine_kernel(Mg_ptr, Ig_ptr, V_ptr, I_ptr, n_groups, NT, sM0,
                        BLOCK_T: tl.constexpr):
        cols = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
        cm = cols < NT
        best = tl.load(Mg_ptr + cols, mask=cm, other=0.0)
        bidx = tl.load(Ig_ptr + cols, mask=cm, other=0)
        for g in range(1, n_groups):
            m = tl.load(Mg_ptr + g * sM0 + cols, mask=cm, other=0.0)
            i = tl.load(Ig_ptr + g * sM0 + cols, mask=cm, other=0)
            mn = m != m
            bn = best != best
            take = (mn & ~bn) | (~mn & ~bn & (m > best))
            best = tl.where(take, m, best)
            bidx = tl.where(take, i, bidx)
        tl.store(V_ptr + cols, best, mask=cm)
        tl.store(I_ptr + cols, bidx.to(tl.int64), mask=cm)


class ColMax:
    """Per-batch state: the group tables for one B."""

    def __init__(self, B, ctc_p):
        from kilosort import fused_peel
        self.n_row, self.NT = B.shape
        self.n_groups = triton.cdiv(self.n_row, GROUP)
        dev = B.device
        self.Mg = torch.empty((self.n_groups, self.NT), dtype=torch.float32,
                              device=dev)
        self.Ig = torch.empty((self.n_groups, self.NT), dtype=torch.int32,
                              device=dev)
        self.lut, self.nlive, self.maxt = fused_peel._get_tile_lut(
            ctc_p, block_r=GROUP)
        self.full(B)

    def full(self, B):
        _group_max_kernel[(self.n_groups, triton.cdiv(self.NT, BLOCK_T))](
            B, self.Mg, self.Ig, self.n_row, self.NT, B.stride(0),
            self.Mg.stride(0), G=GROUP, BLOCK_T=BLOCK_T, num_warps=4)

    def _combined(self):
        V = torch.empty(self.NT, dtype=torch.float32, device=self.Mg.device)
        I = torch.empty(self.NT, dtype=torch.int64, device=self.Mg.device)
        _combine_kernel[(triton.cdiv(self.NT, BLOCK_T),)](
            self.Mg, self.Ig, V, I, self.n_groups, self.NT, self.Mg.stride(0),
            BLOCK_T=BLOCK_T, num_warps=4)
        return V, I

    def get(self, B):
        """(Cfmax, imax) == torch.max(B, 0), checked against it while the
        process is still validating."""
        global _CHOICE, _VALIDATED
        if _CHOICE is False:
            return torch.max(B, 0)
        V, I = self._combined()
        if _CHOICE is None:
            rV, rI = torch.max(B, 0)
            if not (torch.equal(V.view(torch.int32), rV.view(torch.int32))
                    and torch.equal(I, rI)):
                _CHOICE = False
                logger.info('peel column max disabled: differs from '
                            'torch.max(B, 0) on peel '
                            f'{_VALIDATED + 1}; using torch.max')
                return rV, rI
            _VALIDATED += 1
            if _VALIDATED >= VALIDATE_PEELS:
                _CHOICE = True
                logger.info(f'peel column max enabled: bit-identical to '
                            f'torch.max(B, 0) on {_VALIDATED} peels')
        return V, I

    def update(self, B, iX, iY, only_live_rows, nt):
        """After peel_subtract: refresh every entry the subtract can have
        changed."""
        if _CHOICE is False:
            return
        if not only_live_rows:
            self.full(B)
            return
        nsp = iX.shape[0]
        if nsp == 0 or self.maxt == 0:
            return
        pos = iX[:, 0]
        yi = iY[:, 0]
        _regroup_kernel[(nsp, self.maxt)](
            B, self.Mg, self.Ig, pos, yi, self.lut, self.nlive,
            self.n_row, self.NT, B.stride(0), self.Mg.stride(0),
            self.lut.stride(0), pos.stride(0), yi.stride(0), nt, 2 * nt + 1,
            G=GROUP, BLOCK_T=triton.next_power_of_2(2 * nt + 1), num_warps=4)


def start(B, ctc_p):
    """A ColMax for this batch's B, or None to use torch.max(B, 0)."""
    global _CHOICE
    if _CHOICE is False:
        return None
    if (not _HAVE_TRITON or os.environ.get('KILOSORT_NO_PEEL_COLMAX')
            or not B.is_cuda or B.dtype != torch.float32 or B.dim() != 2
            or B.stride(1) != 1 or B.shape[0] == 0 or B.shape[1] == 0
            or ctc_p.dim() != 3 or ctc_p.shape[1] != B.shape[0]):
        return None
    try:
        return ColMax(B, ctc_p)
    except Exception as e:
        _CHOICE = False
        logger.info(f'peel column max unavailable: {e}')
        return None
