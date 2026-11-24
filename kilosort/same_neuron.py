"""Same-neuron merge: the last change to the spikes before save_sorting.

Why
---
On a 30 um mouse sort (20260505A/data019, 1,138 units) pairs of units that are
one neuron survive every merge of the sort:
  * split with no shared spikes: similar templates, but too few spikes for the
    final merge's CCG test to decide;
  * double detection: most spikes of a small unit sit within +-0.5 ms of a big
    unit's spikes, with the same EI.
("Burst" pairs whose EIs match only through the partner's spike 3 ms away are
not candidates: at one unit's spike times the partner's soma electrode shows no
deflection, measured on data019 pairs 179/525, 801/815, 38/131.)
The final merge needs template similarity; the pipeline's merge_duplicates needs
shared spikes and, because it de-duplicates the union before it counts
refractory violations, cannot see a second neuron inside a unit.

Rule (pair a = the unit with more spikes, b = the other)
--------------------------------------------------------
Candidates: the EIs from the filtered data (ei_peel.unit_eis) have their main
channels within PITCHES electrode pitches and a lag-aligned cosine >= EI_COS.
The EI lag gives the time offset between the two units' spike times for one
event; b's times are corrected by it before the trains are compared.
  copy          the EI offset is outside +-SHADOW_MS: the two units' times mark
                different points of the same events, an axonal copy. Not merged
                (axonal_copies labels it). A fixed lag in the trains alone is not
                used: a burst follower repeats its first spike at a fixed lag too,
                but its own EI sits at its own spike time.
  refractory    cross pairs (a, b) at SHADOW_MS <= |dt| <= REF_MS of the raw
                trains, against the count the 10-30 ms flank of the same CCG
                predicts for two independent trains. The inner +-SHADOW_MS is
                the sorter's own detection shadow (two overlapping spikes at
                one site cannot both be found): no evidence either way.
  double detection  >= DD_FRAC of b's spikes have a spike of a within
                +-SHADOW_MS: merged when b's OTHER spikes have no excess
                refractory pairs with a (counted from REST_MS: the duplicates'
                jitter reaches past SHADOW_MS). Otherwise b is a mixture: its
                duplicates are removed and its other spikes stay in b
                ('dd_drop'), so a second neuron is never imported.
  dip           expected >= MIN_EXP, observed <= DIP_RATIO x expected and
                Poisson P(X <= observed) <= DIP_P: merged.
  low power     expected < MIN_EXP: merged only when the waveforms are not
                separable (swarmsplitter.separable, the held-out ridge test of
                the tree split) and the pair has no excess refractory pairs.
A pair whose refractory window holds MORE pairs than expected (synchrony) fails
every rule. Pairs are taken in descending EI similarity; a pair whose units
are already in merged groups is tested on the groups' trains.
Merged unit: the template of its largest member; the other members' spikes
move by the EI offset (tF rolled as in the final merge), and spikes of the
merged unit within SHADOW_MS of each other are one spike detected twice
(postprocessing.remove_duplicates keeps the first). Unit ids are then
renumbered without gaps.

KILOSORT_NO_SAME_NEURON_MERGE=1 skips the step (a check switch, not a setting).
"""
import logging
import os
import time

import numpy as np
import torch
from numba import njit
from scipy.stats import poisson

from kilosort import ei_peel
from kilosort.postprocessing import remove_duplicates
from kilosort.swarmsplitter import separable

logger = logging.getLogger(__name__)

# candidates
PITCHES = 2.0           # EI main channels at most this many electrode pitches apart
EI_COS = 0.85           # lag-aligned cosine of the whitened EIs. data019 labelled pairs:
                        # 'two cells' max 0.845, 'same cell' that pass the trains min 0.858
EI_LAG_MS = 0.25        # largest EI lag searched
# spike trains (ms)
SHADOW_MS = 0.5         # detection shadow; also the double-detection window
REF_MS = 1.5            # refractory window SHADOW_MS..REF_MS
FLANK_MS = (10.0, 30.0)
# decisions
MIN_EXP = 10.0          # expected refractory pairs needed for the dip rule
DIP_RATIO = 0.25
DIP_P = 1e-3
# Borderline dip (e.g. obs=3/10.02 from a 1-sample lag split with slight
# contamination): bridge the exp=MIN_EXP cliff by verifying on lag-aligned
# waveforms via `sep()` plus tight EI similarity & amplitude agreement.
BORDER_DIP_RATIO = 0.35
BORDER_DIP_P = 0.02
BORDER_EI_COS = 0.90
BORDER_NORM_RATIO = 0.70
DD_FRAC = 0.5
REST_MS = 0.75          # double detection: b's other spikes are tested from here to REF_MS
NO_EXCESS = 0.5         # "no excess": observed <= NO_EXCESS x expected
# separability test
SEP_SPIKES = 300        # spikes per unit
SEP_CHANS = 6           # top EI channels of each unit
SEP_PCS = 6
# EI sampling: every unit gets up to ei_peel.MAX_SPIKES_PER_UNIT spikes from a
# subset of the batches (all 3,700 batches of data019 took 107 s, file not in the
# page cache): EI_BASE_BATCHES spread over the recording, plus the batches that
# give each unit at least EI_MIN_SPIKES (data019: 843 batches, 14 s).
EI_BASE_BATCHES = 400
EI_MIN_SPIKES = 30


def disabled():
    return bool(os.environ.get('KILOSORT_NO_SAME_NEURON_MERGE'))


def _samples(ms, fs):
    return int(round(ms * fs / 1000.0))


def pair_diffs(ta, tb, w):
    """tb - ta for every pair with |tb - ta| <= w (ta, tb sorted int64)."""
    lo = np.searchsorted(tb, ta - w)
    hi = np.searchsorted(tb, ta + w, 'right')
    lens = hi - lo
    tot = int(lens.sum())
    if tot == 0:
        return np.zeros(0, np.int64)
    ends = np.cumsum(lens)
    idx = np.arange(tot) - np.repeat(ends - lens, lens) + np.repeat(lo, lens)
    return tb[idx] - np.repeat(ta, lens)


def near(ta, tb, w):
    """Boolean per spike of tb: a spike of ta within |dt| < w (ta sorted)."""
    if ta.size == 0:
        return np.zeros(tb.size, bool)
    k = np.searchsorted(ta, tb)
    d1 = np.abs(tb - ta[np.clip(k - 1, 0, ta.size - 1)])
    d2 = np.abs(ta[np.clip(k, 0, ta.size - 1)] - tb)
    return np.minimum(d1, d2) < w


@njit(cache=True, nogil=True)
def _refractory_counts_nb(ta, tb, sh, rh, fl, fh):
    """Exact two-pointer cross-pair counts in [sh, rh] and (fl, fh] (ta, tb sorted int64)."""
    na = ta.size
    nb = tb.size
    lo = 0
    hi = 0
    obs = 0
    flank = 0
    for i in range(na):
        a = ta[i]
        a_lo = a - fh
        a_hi = a + fh
        while lo < nb and tb[lo] < a_lo:
            lo += 1
        while hi < nb and tb[hi] <= a_hi:
            hi += 1
        for j in range(lo, hi):
            d = tb[j] - a
            if d < 0:
                d = -d
            if sh <= d <= rh:
                obs += 1
            if fl < d <= fh:
                flank += 1
    return obs, flank


def refractory_counts(ta, tb, fs, lo_ms=SHADOW_MS):
    """(observed, expected) cross pairs at lo_ms <= |dt| <= REF_MS.

    Expected from the pairs at FLANK_MS of the same cross-correlogram, i.e. the
    count two trains with this rate co-modulation and no refractoriness give.
    Raw trains: nothing is de-duplicated before counting.
    """
    sh, rh = _samples(lo_ms, fs), _samples(REF_MS, fs)
    fl, fh = _samples(FLANK_MS[0], fs), _samples(FLANK_MS[1], fs)
    ta64 = np.ascontiguousarray(ta, dtype=np.int64)
    tb64 = np.ascontiguousarray(tb, dtype=np.int64)
    obs, flank = _refractory_counts_nb(ta64, tb64, sh, rh, fl, fh)
    return int(obs), flank * (rh - sh + 1) / (fh - fl)


def no_excess(obs, exp):
    """Not more refractory pairs than one neuron could leave: <= NO_EXCESS x expected
    (one pair allowed when fewer than 1 / NO_EXCESS are expected)."""
    return obs <= max(1.0, NO_EXCESS * exp)


def decide(ta, tb, fs, offset=0, sep=None, ei_cos=None, ei_norm_ratio=None):
    """Is the pair one neuron? ta: the bigger train, tb: the smaller (sorted int64,
    raw times). offset: b's spike times minus a's for one event (from the EIs).
    sep: callable returning True/False/None (separable) for the low-power /
    borderline-dip waveform test.

    Returns (merge, rule, stats). rule 'dd_drop': b's spikes within +-SHADOW_MS of a's
    are a's spikes detected twice, but b's other spikes are not refractory with a:
    the caller removes the duplicates and keeps the rest as b.
    """
    sh = _samples(SHADOW_MS, fs)
    st = dict(n_a=int(ta.size), n_b=int(tb.size), offset=int(offset))
    if abs(offset) >= sh:
        # the EIs match only when one unit's times are moved by >= SHADOW_MS: the two
        # units mark different points of the same events (an axonal copy)
        return False, 'copy_offset', st
    tbc = tb - int(offset)
    obs, exp = refractory_counts(ta, tbc, fs)
    shared = near(ta, tbc, sh)
    share = float(shared.mean()) if tb.size else 0.0
    st.update(ref_obs=obs, ref_exp=round(exp, 2), share=round(share, 4))
    if share >= DD_FRAC:
        rest = tbc[~shared]
        # from REST_MS: the duplicates' own jitter reaches past +-SHADOW_MS
        o2, e2 = refractory_counts(ta, rest, fs, lo_ms=REST_MS)
        st.update(rest=int(rest.size), rest_obs=o2, rest_exp=round(e2, 2))
        if e2 >= MIN_EXP:
            ok = o2 <= DIP_RATIO * e2 and poisson.cdf(o2, e2) <= DIP_P
        else:
            ok = no_excess(o2, e2)
        return bool(ok), 'double_detection' if ok else 'dd_drop', st
    if exp >= MIN_EXP:
        p = float(poisson.cdf(obs, exp))
        st['p'] = p
        ok = obs <= DIP_RATIO * exp and p <= DIP_P
        if ok:
            # A large neuron on the same electrode can shadow a half-amplitude
            # neighbor out to ~1.5 ms, creating a false refractory dip. When
            # the two EIs disagree sharply in amplitude, verify on lag-aligned
            # waveforms before merging.
            if (not os.environ.get('KILOSORT_NO_DIP_AMP_CHECK')
                    and ei_norm_ratio is not None
                    and ei_norm_ratio < BORDER_NORM_RATIO):
                s = sep() if sep is not None else None
                st['separable'] = s
                if s is None:
                    return False, 'dip_amp_undecided', st
                return (not s), ('dip' if not s else 'dip_amp_separable'), st
            return True, 'dip', st
        if (not os.environ.get('KILOSORT_NO_BORDERLINE_DIP')
                and obs <= BORDER_DIP_RATIO * exp
                and p <= BORDER_DIP_P
                and (ei_cos is None or ei_cos >= BORDER_EI_COS)
                and (ei_norm_ratio is None or ei_norm_ratio >= BORDER_NORM_RATIO)):
            s = sep() if sep is not None else None
            st['separable'] = s
            if s is None:
                return False, 'borderline_dip_undecided', st
            return (not s), ('borderline_dip_same' if not s else 'borderline_dip_separable'), st
        return False, 'no_dip', st
    if not no_excess(obs, exp):
        return False, 'low_power_excess', st
    s = sep() if sep is not None else None
    st['separable'] = s
    if s is None:
        return False, 'low_power_undecided', st
    return (not s), ('low_power_same' if not s else 'low_power_separable'), st


def _pitch(xy):
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    d[d == 0] = np.inf
    return float(np.median(d.min(1)))


def ei_batches(ib, clu, n_units, n_batches):
    """The batch subset the EIs are averaged from (see EI_BASE_BATCHES)."""
    nb = int(n_batches)
    base = np.unique(np.linspace(0, nb - 1, min(nb, EI_BASE_BATCHES)).round().astype(np.int64))
    inb = np.zeros(nb, bool)
    inb[base] = True
    have = np.bincount(clu[inb[ib]], minlength=n_units)
    tot = np.bincount(clu, minlength=n_units)
    need = np.minimum(EI_MIN_SPIKES, tot) - have
    rows = np.flatnonzero(need[clu] > 0)
    if rows.size:
        o = np.argsort(clu[rows], kind='stable')
        rows = rows[o]
        cu, start = np.unique(clu[rows], return_index=True)
        for u, s, e in zip(cu, start, np.r_[start[1:], rows.size]):
            b = np.unique(ib[rows[s:e]])
            b = b[~inb[b]]
            k = int(min(need[u], b.size))
            if k > 0:
                inb[b[np.linspace(0, b.size - 1, k).round().astype(np.int64)]] = True
    return np.flatnonzero(inb)


def ei_similarity(E, pairs, max_lag, chunk=512):
    """Lag-aligned cosine of E[i], E[j] for each pair, |lag| <= max_lag.

    lag: E[j][tau] best matches E[i][tau + lag]. Returns (cos, lag) numpy.
    """
    n, C, T = E.shape
    nrm = E.pow(2).sum((1, 2)).sqrt()
    out = np.zeros(len(pairs))
    lags = np.zeros(len(pairs), np.int64)
    if len(pairs) == 0:
        return out, lags
    P = torch.as_tensor(np.asarray(pairs), device=E.device)
    L = list(range(-max_lag, max_lag + 1))
    for s in range(0, P.shape[0], chunk):
        i, j = P[s:s + chunk, 0], P[s:s + chunk, 1]
        A, B = E[i], E[j]
        r = torch.stack([
            (A[:, :, l:] * B[:, :, :T - l]).sum((1, 2)) if l >= 0 else
            (A[:, :, :T + l] * B[:, :, -l:]).sum((1, 2)) for l in L], 1)
        best, k = r.max(1)
        out[s:s + chunk] = (best / (nrm[i] * nrm[j] + 1e-12)).cpu().numpy()
        lags[s:s + chunk] = (k - max_lag).cpu().numpy()
    return out, lags


def _clips(ops, bfile, times, chans, device):
    """Whitened clips (n, len(chans), nt), trough at nt0min, for spikes at `times`
    (one entry per request: list of (times int64, chans)). Returns a list of arrays."""
    nt = int(ops['nt'])
    NTpad = int(bfile.NT) + 2 * int(bfile.nt)
    tw = torch.arange(-(nt // 2), nt // 2 + 1, device=device)
    reqs = []
    by_batch = {}
    for k, (t, c) in enumerate(zip(times, chans)):
        fake = np.zeros((t.size, 1))
        fake[:, 0] = t
        ib, xy1 = ei_peel._batch_positions(ops, bfile, fake, 'peel')
        ok = (xy1 - nt // 2 >= 0) & (xy1 + nt // 2 < NTpad)
        ib_ok = ib[ok]
        xy1_ok = xy1[ok]
        c_t = torch.as_tensor(np.asarray(c), device=device)
        reqs.append((ib_ok, xy1_ok, c_t))
        if ib_ok.size:
            b_ord = np.argsort(ib_ok, kind='stable')
            ib_s = ib_ok[b_ord]
            xy_s = xy1_ok[b_ord]
            ub, starts = np.unique(ib_s, return_index=True)
            ends = np.r_[starts[1:], xy_s.size]
            for b, s0, s1 in zip(ub, starts, ends):
                by_batch.setdefault(int(b), []).append((k, xy_s[s0:s1], c_t))
    out = [[] for _ in reqs]
    sorted_b = sorted(by_batch.keys())
    if sorted_b:
        if getattr(bfile, '_iter_batches_supports_ids', False):
            batch_iter = zip(sorted_b, bfile.iter_batches(ops, batch_ids=sorted_b))
        else:
            batch_iter = ((b, bfile.padded_batch_to_torch(int(b), ops)) for b in sorted_b)
        for b, X in batch_iter:
            for k, sel, c_t in by_batch[b]:
                t = torch.as_tensor(sel, device=device)
                out[k].append(X[c_t][:, t.unsqueeze(1) + tw].permute(1, 0, 2).cpu().numpy())
    C = [len(r[2]) for r in reqs]
    return [np.concatenate(o) if o else np.zeros((0, C[k], nt), np.float32) for k, o in enumerate(out)]


def _features(Xa, Xb):
    """Rows = spikes of a then b; columns = top SEP_PCS PCs of the pooled clips, then 1."""
    Z = np.concatenate([Xa.reshape(len(Xa), -1), Xb.reshape(len(Xb), -1)]).astype(np.float64)
    Z -= Z.mean(0)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    F = Z @ Vt[:SEP_PCS].T
    return np.concatenate([F, np.ones((F.shape[0], 1))], 1)


def _sample_rows(rows, k):
    if rows.size <= k:
        return rows
    return rows[np.linspace(0, rows.size - 1, k).round().astype(np.int64)]


def find_merges(ops, bfile, st, clu, n_units, device, E=None, cnt=None, shift=None,
                info=None):
    """Return (target, offset, dropped, log): target[u] = the unit u's spikes go to,
    offset[u] = samples to subtract from u's spike times, dropped = bool per row of st
    (double detections removed), log = list of dicts (one per pair tested).
    info: optional dict, filled with main (EI main channel per unit, -1 without an EI),
    cand (every candidate pair within PITCHES pitches: pairs, dist, cos) and skipped
    (pairs already in one group when their turn came)."""
    tic = time.time()
    fs = float(ops['fs'])
    t_all = np.asarray(st[:, 0]).astype(np.int64)
    clu = np.asarray(clu).astype(np.int64)
    ib_all, _ = ei_peel._batch_positions(ops, bfile, st, 'peel')
    if E is None:
        sel = ei_batches(ib_all, clu, n_units, bfile.n_batches)
        E, cnt, shift = ei_peel.unit_eis(ops, bfile, st, clu, n_units, 'peel', device=device,
                                         return_shift=True, batches=sel)
        logger.info(f'same-neuron EIs from {sel.size} of {int(bfile.n_batches)} batches '
                    f'({time.time() - tic:.1f}s)')
    else:
        sel = np.arange(int(bfile.n_batches))
    in_sel = np.zeros(int(bfile.n_batches), bool)
    in_sel[sel] = True
    E = E.float()
    cnt = torch.as_tensor(cnt).cpu().numpy()
    shift = torch.as_tensor(shift).cpu().numpy().astype(np.int64)
    xy = np.stack([np.asarray(ops['probe']['xc']), np.asarray(ops['probe']['yc'])], 1).astype(float)
    pitch = _pitch(xy)
    energy = E.pow(2).sum(2)                                  # (n, C)
    alive = ((torch.as_tensor(cnt) >= ei_peel.MIN_SPIKES).numpy()
             & (energy.sum(1) > 0).cpu().numpy())
    main = energy.argmax(1).cpu().numpy()
    pos = xy[main]
    idx = np.flatnonzero(alive)
    d = np.hypot(*(pos[idx][:, None, :] - pos[idx][None, :, :]).transpose(2, 0, 1))
    ii, jj = np.nonzero(np.triu(d <= PITCHES * pitch * (1 + 1e-6), 1))
    pairs = np.stack([idx[ii], idx[jj]], 1) if ii.size else np.zeros((0, 2), np.int64)
    max_lag = max(1, _samples(EI_LAG_MS, fs))
    cos, lag = ei_similarity(E, pairs, max_lag)
    if info is not None:
        info['main'] = np.where(alive, main, -1).astype(np.int64)
        info['cand'] = dict(pairs=np.asarray(pairs).copy(), dist=np.asarray(d[ii, jj]).copy(),
                            cos=np.asarray(cos).copy())
        info['skipped'] = []
    keep = cos >= EI_COS
    pairs, cos, lag = pairs[keep], cos[keep], lag[keep]
    logger.info(f'same-neuron candidates: {keep.size} unit pairs within {PITCHES:g} pitches '
                f'({pitch:.0f} um), {int(keep.sum())} with EI cosine >= {EI_COS}')

    by_unit = np.argsort(clu, kind='stable')
    edges = np.searchsorted(clu[by_unit], np.arange(n_units + 1))
    rows_of = lambda u: by_unit[edges[u]:edges[u + 1]]
    trains = {}

    dropped = np.zeros(t_all.size, bool)               # double detections removed from b

    def live_rows(u):
        r = rows_of(u)
        return r[~dropped[r]]

    def train(u):
        if u not in trains:
            trains[u] = np.sort(t_all[live_rows(u)])
        return trains[u]

    n_sp = np.diff(edges)
    root = np.arange(n_units)
    off = np.zeros(n_units, np.int64)                    # t_u = t_root + off[u] for one event
    members = {u: [u] for u in range(n_units)}
    group_n = n_sp.copy()

    def group_train(r):
        if len(members[r]) == 1:
            return train(r)
        return np.sort(np.concatenate([train(m) - off[m] for m in members[r]]))

    def sep_rows(u):
        r = rows_of(u)
        return r[in_sel[np.clip(ib_all[r], 0, in_sel.size - 1)]]

    def pair_offset(k):
        # j's spike times minus i's for one event: lag - shift_j + shift_i
        i, j = int(pairs[k, 0]), int(pairs[k, 1])
        return i, j, int(lag[k]) - int(shift[j]) + int(shift[i])

    ei_norm = E.pow(2).sum((1, 2)).sqrt().cpu().numpy()
    order = np.argsort(-cos, kind='stable')
    # The waveform test needs clips from the data: collect every pair that needs it
    # on the initial trains and read the batches once.
    need = []
    for k in order:
        i, j, o_ij = pair_offset(k)
        a, b, o_ab = (i, j, o_ij) if n_sp[i] >= n_sp[j] else (j, i, -o_ij)
        nr = float(min(ei_norm[i], ei_norm[j]) / max(ei_norm[i], ei_norm[j], 1e-12))
        _, r0, _ = decide(train(a), train(b), fs, offset=o_ab,
                          ei_cos=float(cos[k]), ei_norm_ratio=nr)
        if r0 in ('low_power_undecided', 'borderline_dip_undecided', 'dip_amp_undecided'):
            need.append((a, b, o_ab))
    tic = time.time()
    sep_cache = _separable_many(ops, bfile, E, need, sep_rows, t_all, ib_all, device)
    logger.info(f'same-neuron waveform test: {len(need)} low-power pairs ({time.time() - tic:.1f}s)')
    miss_cache = {}
    sh = _samples(SHADOW_MS, fs)
    log = []
    for pos_idx, k in enumerate(order):
        i, j, o_ij = pair_offset(k)
        ri, rj = root[i], root[j]
        if ri == rj:
            if info is not None:
                info['skipped'].append((i, j))
            continue
        # frame of rj relative to ri: t_rj = t_ri + O
        O = off[i] + o_ij - off[j]
        if group_n[ri] >= group_n[rj]:
            A, B, O_ab = ri, rj, O
        else:
            A, B, O_ab = rj, ri, -O
        a_u, b_u = (i, j) if A == ri else (j, i)
        o_u = o_ij if a_u == i else -o_ij          # b_u's spike times minus a_u's

        def sep(a_u=a_u, b_u=b_u, o_u=o_u, pos_idx=pos_idx):
            key = (min(a_u, b_u), max(a_u, b_u))
            if key in sep_cache:
                return sep_cache[key]
            okey = (a_u, b_u)
            if okey not in miss_cache:
                # Batch-fetch this miss together with remaining uncached low-power
                # candidates in one pass over the binary (keyed by ordered (a, b)
                # so output is strictly identical even if group sizes later swap).
                batch_reqs = [(a_u, b_u, o_u)]
                seen = {okey}
                for k2 in order[pos_idx + 1:]:
                    i2, j2, o_ij2 = pair_offset(k2)
                    ri2, rj2 = root[i2], root[j2]
                    if ri2 == rj2:
                        continue
                    O2 = off[i2] + o_ij2 - off[j2]
                    if abs(O2) >= sh:
                        continue
                    if group_n[ri2] >= group_n[rj2]:
                        A2, B2, O_ab2 = ri2, rj2, O2
                    else:
                        A2, B2, O_ab2 = rj2, ri2, -O2
                    a2, b2 = (i2, j2) if A2 == ri2 else (j2, i2)
                    o2 = o_ij2 if a2 == i2 else -o_ij2
                    key2 = (min(a2, b2), max(a2, b2))
                    okey2 = (a2, b2)
                    if key2 in sep_cache or okey2 in miss_cache or okey2 in seen:
                        continue
                    nr2 = float(min(ei_norm[i2], ei_norm[j2]) / max(ei_norm[i2], ei_norm[j2], 1e-12))
                    _, r2, _ = decide(group_train(A2), group_train(B2), fs, offset=O_ab2,
                                      ei_cos=float(cos[k2]), ei_norm_ratio=nr2)
                    if r2 in ('low_power_undecided', 'borderline_dip_undecided', 'dip_amp_undecided'):
                        seen.add(okey2)
                        batch_reqs.append((a2, b2, o2))
                miss_cache.update(_separable_many(
                    ops, bfile, E, batch_reqs, sep_rows, t_all, ib_all, device,
                    ordered_key=True))
            return miss_cache[okey]

        nr = float(min(ei_norm[i], ei_norm[j]) / max(ei_norm[i], ei_norm[j], 1e-12))
        ok, rule, stats = decide(group_train(A), group_train(B), fs, offset=O_ab, sep=sep,
                                 ei_cos=float(cos[k]), ei_norm_ratio=nr)
        stats.update(a=int(A), b=int(B), unit_a=int(a_u), unit_b=int(b_u),
                     ei_cos=round(float(cos[k]), 4), rule=rule, merged=bool(ok))
        log.append(stats)
        if rule == 'dd_drop' and len(members[B]) == 1:
            rb = live_rows(B)
            dup = near(group_train(A), t_all[rb] - O_ab, _samples(SHADOW_MS, fs))
            dropped[rb[dup]] = True
            trains.pop(B, None)
            group_n[B] -= int(dup.sum())
            stats['dropped'] = int(dup.sum())
        if not ok:
            continue
        for m in members[B]:
            root[m] = A
            off[m] = off[m] + O_ab
        members[A] = members[A] + members[B]
        members[B] = []
        group_n[A] += group_n[B]
        group_n[B] = 0
    target = root.copy()
    return target, off, dropped, log


def _separable_many(ops, bfile, E, reqs, rows_of, t_all, ib_all, device, ordered_key=False):
    """Held-out separability of the waveforms of each (a, b, offset b - a) in reqs.
    Returns {(min, max) or (a, b): True / False / None (too few spikes)}. One pass over the
    batches; a's spikes come from the batches that hold b's (b is the small unit)."""
    if not reqs:
        return {}
    times, chans = [], []
    for a, b, o in reqs:
        k = min(SEP_CHANS, E.shape[1])
        ch = np.union1d(torch.topk(E[a].pow(2).sum(1), k).indices.cpu().numpy(),
                        torch.topk(E[b].pow(2).sum(1), k).indices.cpu().numpy())
        rb = _sample_rows(rows_of(b), SEP_SPIKES)
        ra = rows_of(a)
        ra = _sample_rows(ra[np.isin(ib_all[ra], np.unique(ib_all[rb]))], SEP_SPIKES)
        times += [np.sort(t_all[ra]), np.sort(t_all[rb]) - o]
        chans += [ch, ch]
    X = _clips(ops, bfile, times, chans, device)
    out = {}
    for k, (a, b, o) in enumerate(reqs):
        key = (a, b) if ordered_key else (min(a, b), max(a, b))
        Xa, Xb = X[2 * k], X[2 * k + 1]
        if min(len(Xa), len(Xb)) == 0:
            out[key] = None
            continue
        labels = np.r_[-np.ones(len(Xa)), np.ones(len(Xb))]
        out[key] = separable(_features(Xa, Xb), labels)
    return out


PAIR_COLS = ('unit_a', 'unit_b', 'final_a', 'final_b', 'dist_um', 'ei_cos', 'outcome',
             'merged', 'same_final_unit')


def pairs_table(info, log, target):
    """One row per candidate pair (EI main channels within PITCHES pitches). unit_a/b are the
    units before the merge, final_a/b after it (the exported cluster ids). outcome is the
    decide() rule of a tested pair (the merge rule, or why it failed), 'ei_cos_below' (cosine
    under EI_COS, not tested) or 'already_one_group' (joined through other pairs first)."""
    cand = info.get('cand')
    if cand is None:
        return []
    target = np.asarray(target)
    n = target.size
    remap = np.cumsum(target == np.arange(n)) - 1
    final = remap[target]
    tested = {(min(x['unit_a'], x['unit_b']), max(x['unit_a'], x['unit_b'])): x for x in log}
    skipped = {(min(i, j), max(i, j)) for i, j in info.get('skipped', ())}
    rows = []
    for (i, j), dist, c in zip(cand['pairs'], cand['dist'], cand['cos']):
        i, j = int(i), int(j)
        key = (min(i, j), max(i, j))
        x = tested.get(key)
        if x is not None:
            outcome, merged = x['rule'], bool(x['merged'])
        elif key in skipped:
            outcome, merged = 'already_one_group', False
        else:
            outcome, merged = 'ei_cos_below', False
        rows.append(dict(unit_a=i, unit_b=j, final_a=int(final[i]), final_b=int(final[j]),
                         dist_um=round(float(dist), 1), ei_cos=round(float(c), 4),
                         outcome=outcome, merged=merged,
                         same_final_unit=bool(final[i] == final[j])))
    return rows


def write_pairs_table(results_dir, rows):
    """results_dir/same_neuron_pairs.tsv, one line per pairs_table row."""
    with open(os.path.join(str(results_dir), 'same_neuron_pairs.tsv'), 'w') as f:
        f.write('\t'.join(PAIR_COLS) + '\n')
        for r in rows:
            f.write('\t'.join(str(r[c]) for c in PAIR_COLS) + '\n')


def apply_merges(ops, st, clu, tF, Wall, target, off, shadow, dropped=None, inplace=False):
    """Remove dropped rows; relabel, move and de-duplicate spikes of merged units; drop
    absorbed units from Wall and renumber. Rows stay aligned and sorted by time.
    inplace=True permutes CPU `tF` in-place via `permute_rows_inplace` to avoid
    allocating a second ~20-36 GB copy on 80M-spike recordings.
    Returns (st, clu, tF, Wall, n_duplicates_removed)."""
    from kilosort.template_matching import roll_features
    from kilosort.utils import permute_rows_inplace
    n_units = int(Wall.shape[0])
    clu = np.asarray(clu).astype(np.int64)
    moved = np.flatnonzero(target != np.arange(n_units))
    n_drop = int(dropped.sum()) if dropped is not None else 0
    if moved.size == 0 and n_drop == 0:
        return st, clu.astype('int32'), tF, Wall, 0
    # Compose dropped, time-sort, and duplicate-removal masks on lightweight 1D/2D
    # arrays so the large tF tensor (up to ~20 GB on 80M spikes) is gathered ONCE
    # instead of three times.
    orig = np.flatnonzero(~dropped) if n_drop else np.arange(clu.size, dtype=np.int64)
    st_live = st[orig].copy()
    clu_old = clu[orig]
    clu_live = clu_old.copy()
    if moved.size:
        is_moved = np.zeros(n_units, bool)
        is_moved[moved] = True
        m_rows = np.flatnonzero(is_moved[clu_old])
        if m_rows.size:
            dts = off[clu_old[m_rows]]
            st_live[m_rows, 0] -= dts
            clu_live[m_rows] = target[clu_old[m_rows]]
    by_time = np.argsort(st_live[:, 0], kind='stable')
    st_live = st_live[by_time]
    clu_live = clu_live[by_time]
    clu_old = clu_old[by_time]
    orig = orig[by_time]
    merged = np.zeros(n_units, bool)
    merged[target[moved]] = True
    rows = np.flatnonzero(merged[clu_live])
    keep = np.ones(clu_live.size, bool)
    if rows.size:
        _, _, k = remove_duplicates(np.asarray(st_live[rows, 0]).astype(np.int64),
                                    clu_live[rows].astype(np.int32), shadow)
        keep[rows[~k]] = False
    n_rem = int((~keep).sum())
    n_dup = n_rem + n_drop
    if n_rem:
        kk = np.flatnonzero(keep)
        st_live = st_live[kk]
        clu_live = clu_live[kk]
        clu_old = clu_old[kk]
        orig = orig[kk]
    # Single copy/gather of tF (or zero-copy in-place permutation when caller
    # transfers ownership), then roll features only for surviving shifted spikes.
    if inplace and torch.is_tensor(tF) and not tF.is_cuda and tF.is_contiguous():
        n_orig = int(tF.shape[0])
        if orig.size == n_orig:
            tF = permute_rows_inplace(tF, orig)
        else:
            used = np.zeros(n_orig, dtype=bool)
            used[orig] = True
            perm = np.concatenate([orig, np.flatnonzero(~used)])
            tF = permute_rows_inplace(tF, perm)[:orig.size]
    else:
        tF = tF[torch.as_tensor(orig, device=tF.device)]
    shifted_units = [int(u) for u in moved if int(off[u]) != 0]
    if shifted_units:
        W = ops['wPCA'].contiguous()
        is_sh = np.zeros(n_units, bool)
        is_sh[shifted_units] = True
        s_rows = np.flatnonzero(is_sh[clu_old])
        if s_rows.size:
            s_ord = np.argsort(clu_old[s_rows], kind='stable')
            s_rows = s_rows[s_ord]
            su, starts = np.unique(clu_old[s_rows], return_index=True)
            ends = np.r_[starts[1:], s_rows.size]
            for u, s0, s1 in zip(su, starts, ends):
                idx = s_rows[s0:s1]
                scratch = Wall[u:u + 1].clone()
                tF, _ = roll_features(W, tF, scratch, torch.as_tensor(idx), 0, int(off[u]))
    gone = np.zeros(n_units, bool)
    gone[moved] = True
    remap = np.cumsum(~gone) - 1
    clu_out = remap[clu_live].astype('int32')
    Wall = Wall[torch.as_tensor(~gone, device=Wall.device)]
    return st_live, clu_out, tF, Wall, n_dup


def run(ops, bfile, st, clu, tF, Wall, device, results_dir=None):
    """The step called by run_kilosort._sort. Returns (st, clu, tF, Wall).
    Also stores ops['same_neuron_main'] (EI main channel of each final unit, see below) and
    writes results_dir/same_neuron_pairs.tsv when results_dir is given."""
    ops.pop('same_neuron_main', None)
    if disabled():
        logger.info('same-neuron merge skipped (KILOSORT_NO_SAME_NEURON_MERGE)')
        return st, clu, tF, Wall
    from kilosort import resplit
    clu, Wall, _ = resplit.run(ops, st, clu, tF, Wall)
    tic = time.time()
    n_units = int(Wall.shape[0])
    info = {}
    target, off, dropped, log = find_merges(ops, bfile, st, clu, n_units, device, info=info)
    fs = float(ops['fs'])
    st, clu, tF, Wall, n_dup = apply_merges(ops, st, clu, tF, Wall, target, off,
                                            _samples(SHADOW_MS, fs), dropped,
                                            inplace=True)
    from kilosort.template_matching import drop_spikes_outside_recording
    st, clu, tF = drop_spikes_outside_recording(st, clu, tF, bfile.n_samples, 'same-neuron merge')
    # One main-channel definition: the EI energy argmax that the candidate distance above
    # uses. A merged unit keeps its root's; -1 = no EI (too few spikes). The axonal labeller
    # (io.save_to_phy) measures its distances with these.
    roots = np.flatnonzero(np.asarray(target) == np.arange(n_units))
    if roots.size == int(Wall.shape[0]):
        ops['same_neuron_main'] = info['main'][roots]
    else:
        logger.warning(f'same-neuron: {roots.size} roots but {int(Wall.shape[0])} units; '
                       'main channels not stored')
    pair_rows = pairs_table(info, log, target)
    if results_dir is not None:
        write_pairs_table(results_dir, pair_rows)
    merged = [x for x in log if x['merged']]
    rules = {}
    for x in merged:
        rules[x['rule']] = rules.get(x['rule'], 0) + 1
    ops['same_neuron_merge'] = dict(
        done=True, n_units_before=n_units, n_units_after=int(Wall.shape[0]),
        n_pairs_tested=len(log), n_merges=len(merged), rules=rules,
        n_dd_drop=sum(x['rule'] == 'dd_drop' and 'dropped' in x for x in log),
        dd_drop=[{k: x[k] for k in ('unit_a', 'unit_b', 'dropped')} for x in log
                 if 'dropped' in x],
        n_duplicates_removed=n_dup, runtime=time.time() - tic,
        merges=[{k: x[k] for k in ('unit_a', 'unit_b', 'a', 'b', 'rule', 'ei_cos')} for x in merged],
        thresholds=dict(PITCHES=PITCHES, EI_COS=EI_COS, SHADOW_MS=SHADOW_MS, REF_MS=REF_MS,
                        FLANK_MS=FLANK_MS, MIN_EXP=MIN_EXP, DIP_RATIO=DIP_RATIO, DIP_P=DIP_P,
                        DD_FRAC=DD_FRAC, REST_MS=REST_MS, NO_EXCESS=NO_EXCESS))
    logger.info(f'same-neuron merge: {len(merged)} merges {rules} of {len(log)} pairs tested; '
                f'{n_units} -> {int(Wall.shape[0])} units, {n_dup} duplicate spikes removed, '
                f'{time.time() - tic:.1f}s')
    return st, clu, tF, Wall
