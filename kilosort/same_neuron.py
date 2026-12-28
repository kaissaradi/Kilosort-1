"""Same-neuron merge and duplicate removal on whitened electrical images and spike trains.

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

Check-only env switches (not user settings):
  KILOSORT_NO_SAME_NEURON_MERGE=1    skip the entire step
  KILOSORT_NO_LOCAL_EI_COS=1         revert top-16 EI channel focus & Wall-local anchor
  KILOSORT_NO_DD_REST_CHECK=1        skip waveform separability veto on dd unmatched remainder
  KILOSORT_NO_SAMESITE_OFFSET_MERGE=1 skip same-site trough-vs-rebound offset recovery
  KILOSORT_NO_FOLD_SUBSPACE_SEP=1    revert fold-split held-out separability test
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
from kilosort.swarmsplitter import (
    _HELDOUT_MIN_CLASS,
    _SPLIT_MIN_MINOR,
    _ridge_direction,
    _size_aware_split,
    heldout_projection,
)

logger = logging.getLogger(__name__)

# candidates
PITCHES = 2.0           # EI main channels at most this many electrode pitches apart
EI_COS = 0.85           # lag-aligned cosine of whitened EIs; data019 labelled pairs:
                        # 'two cells' max 0.845, 'same cell' passing trains min 0.858
EI_LAG_MS = 0.25        # largest EI lag searched
EI_TOP_CHANS = 16       # focus EI cosine on union of top-K channels per unit
# spike trains (ms)
SHADOW_MS = 0.5         # detection shadow; also the double-detection window
CORE_REF_MS = 1.0       # inner refractory window for near-identical split bridge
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
# Near-identical split bridge (strict inner-refractory check when waveforms match closely)
NEAR_ID_EI_COS = 0.94
NEAR_ID_NORM_RATIO = 0.80
NEAR_ID_MAX_RATIO = 0.70
DD_FRAC = 0.5
REST_MS = 0.75          # double detection: b's other spikes are tested from here to REF_MS
NO_EXCESS = 0.5         # "no excess": observed <= NO_EXCESS x expected
# separability test
SEP_SPIKES = 300        # spikes per unit
SEP_CHANS = 6           # top EI channels of each unit
SEP_PCS = 5             # reduced 6 -> 5 for fold-split held-out separability stability
# EI sampling: every unit gets up to ei_peel.MAX_SPIKES_PER_UNIT spikes from a
# subset of batches (all 3,700 batches of data019 took 107 s, file not in cache).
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
    na, nb = ta.size, tb.size
    lo = hi = obs = flank = 0
    for i in range(na):
        a = ta[i]
        a_lo, a_hi = a - fh, a + fh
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


def refractory_counts(ta, tb, fs, lo_ms=SHADOW_MS, hi_ms=REF_MS):
    """(observed, expected) cross pairs at lo_ms <= |dt| <= hi_ms vs FLANK_MS."""
    sh, rh = _samples(lo_ms, fs), _samples(hi_ms, fs)
    fl, fh = _samples(FLANK_MS[0], fs), _samples(FLANK_MS[1], fs)
    if rh < sh:
        return 0, 0.0
    ta64 = np.ascontiguousarray(ta, dtype=np.int64)
    tb64 = np.ascontiguousarray(tb, dtype=np.int64)
    obs, flank = _refractory_counts_nb(ta64, tb64, sh, rh, fl, fh)
    return int(obs), flank * (rh - sh + 1) / max(fh - fl, 1)


def no_excess(obs, exp):
    """Observed refractory pairs within single-neuron tolerance (<= NO_EXCESS * expected)."""
    return obs <= max(1.0, NO_EXCESS * exp)


def decide(ta, tb, fs, offset=0, sep=None, sep_rest=None, ei_cos=None,
           ei_norm_ratio=None, dist_um=None):
    """Test whether unit pair `(ta, tb)` (|ta| >= |tb|) comes from one neuron.

    `sep`: callable -> True/False/None testing out-of-sample waveform separability of `(A, B)`.
    `sep_rest`: optional callable -> True/False/None testing `(A, B_rest)` when `B` shares
                >= `DD_FRAC` coincident spikes with `A` (or same-site trigger split).
    """
    sh = _samples(SHADOW_MS, fs)
    st = dict(n_a=int(ta.size), n_b=int(tb.size), offset=int(offset))
    if abs(offset) >= sh:
        # Distant electrodes or pure delayed copies (share >= DD_FRAC) are axonal / shadow copies.
        # On the exact same soma electrode (dist_um == 0) with high EI cosine and mostly disjoint
        # spikes (share < DD_FRAC), |offset| >= sh can arise from trough-vs-rebound alignment.
        if (os.environ.get('KILOSORT_NO_SAMESITE_OFFSET_MERGE')
                or dist_um is None or dist_um > 1e-3
                or ei_cos is None or ei_cos < BORDER_EI_COS):
            return False, 'copy_offset', st
        tbc = tb - int(offset)
        shared = near(ta, tbc, sh)
        share = float(shared.mean()) if tb.size else 0.0
        if share >= DD_FRAC:
            return False, 'copy_offset', st
        rest = tbc[~shared]
        o2, e2 = refractory_counts(ta, rest, fs, lo_ms=REST_MS)
        st.update(share=round(share, 4), rest=int(rest.size), rest_obs=o2, rest_exp=round(e2, 2))
        if e2 >= MIN_EXP and o2 <= DIP_RATIO * e2 and poisson.cdf(o2, e2) <= DIP_P:
            if sep_rest is not None and rest.size >= _SPLIT_MIN_MINOR:
                sr = sep_rest()
                st['rest_separable'] = sr
                if sr is None:
                    return False, 'dd_rest_undecided', st
                if sr:
                    return False, 'copy_offset', st
            return True, 'dip', st
        return False, 'copy_offset', st

    tbc = tb - int(offset)
    obs, exp = refractory_counts(ta, tbc, fs)
    shared = near(ta, tbc, sh)
    share = float(shared.mean()) if tb.size else 0.0
    st.update(ref_obs=obs, ref_exp=round(exp, 2), share=round(share, 4))

    if share >= DD_FRAC:
        rest = tbc[~shared]
        o2, e2 = refractory_counts(ta, rest, fs, lo_ms=REST_MS)
        st.update(rest=int(rest.size), rest_obs=o2, rest_exp=round(e2, 2))
        if e2 >= MIN_EXP:
            ok = o2 <= DIP_RATIO * e2 and poisson.cdf(o2, e2) <= DIP_P
        else:
            ok = no_excess(o2, e2)
        if (ok and rest.size >= _SPLIT_MIN_MINOR and sep_rest is not None
                and not os.environ.get('KILOSORT_NO_DD_REST_CHECK')):
            sr = sep_rest()
            st['rest_separable'] = sr
            if sr is None:
                return False, 'dd_rest_undecided', st
            if sr:
                return False, 'dd_drop', st
        return bool(ok), 'double_detection' if ok else 'dd_drop', st

    if exp >= MIN_EXP:
        p = float(poisson.cdf(obs, exp))
        st['p'] = p
        ok = obs <= DIP_RATIO * exp and p <= DIP_P
        if ok:
            if (not os.environ.get('KILOSORT_NO_DIP_AMP_CHECK')
                    and ei_norm_ratio is not None
                    and ei_norm_ratio < BORDER_NORM_RATIO):
                s = sep() if sep is not None else None
                st['separable'] = s
                if s is None:
                    return False, 'dip_amp_undecided', st
                return (not s), ('dip' if not s else 'dip_amp_separable'), st
            return True, 'dip', st
        border_ok = (not os.environ.get('KILOSORT_NO_BORDERLINE_DIP')
                     and obs <= BORDER_DIP_RATIO * exp
                     and p <= BORDER_DIP_P
                     and (ei_cos is None or ei_cos >= BORDER_EI_COS)
                     and (ei_norm_ratio is None or ei_norm_ratio >= BORDER_NORM_RATIO))
        # Fast-spiking / slightly contaminated split bridge: near-identical EI + amplitude,
        # sub-chance [0.5, 1.5] ms, and clean [0.5, 1.0] ms inner refractory core.
        near_id_ok = False
        if (not border_ok and not os.environ.get('KILOSORT_NO_BORDERLINE_DIP')
                and ei_cos is not None and ei_cos >= NEAR_ID_EI_COS
                and ei_norm_ratio is not None and ei_norm_ratio >= NEAR_ID_NORM_RATIO
                and obs <= NEAR_ID_MAX_RATIO * exp):
            oc, ec = refractory_counts(ta, tbc, fs, lo_ms=SHADOW_MS, hi_ms=CORE_REF_MS)
            near_id_ok = no_excess(oc, ec)
        if border_ok or near_id_ok:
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
    """Batch subset for EI averaging: uniform coverage plus rare-unit batches."""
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


def _focus_ei_channels(E, k_top=EI_TOP_CHANS):
    """Keep at most the top `k_top` channels per unit so high-channel-count arrays
    do not attenuate small-unit cosines with baseline noise across hundreds of channels."""
    if E.shape[1] <= k_top or os.environ.get('KILOSORT_NO_LOCAL_EI_COS'):
        return E
    ch_e = E.pow(2).sum(2)
    top_idx = torch.topk(ch_e, k_top, dim=1).indices
    mask = torch.zeros_like(ch_e, dtype=torch.bool)
    mask.scatter_(1, top_idx, True)
    return E * mask.unsqueeze(2)


def ei_similarity(E, pairs, max_lag, chunk=512):
    """Lag-aligned cosine of active-support E[i], E[j] for each pair, |lag| <= max_lag."""
    Ef = _focus_ei_channels(E)
    _, _, T = Ef.shape
    nrm = Ef.pow(2).sum((1, 2)).sqrt()
    out = np.zeros(len(pairs))
    lags = np.zeros(len(pairs), np.int64)
    if len(pairs) == 0:
        return out, lags
    P = torch.as_tensor(np.asarray(pairs), device=Ef.device)
    L = list(range(-max_lag, max_lag + 1))
    for s in range(0, P.shape[0], chunk):
        i, j = P[s:s + chunk, 0], P[s:s + chunk, 1]
        A, B = Ef[i], Ef[j]
        r = torch.stack([
            (A[:, :, l:] * B[:, :, :T - l]).sum((1, 2)) if l >= 0 else
            (A[:, :, :T + l] * B[:, :, -l:]).sum((1, 2)) for l in L], 1)
        best, k = r.max(1)
        out[s:s + chunk] = (best / (nrm[i] * nrm[j] + 1e-12)).cpu().numpy()
        lags[s:s + chunk] = (k - max_lag).cpu().numpy()
    return out, lags


def _clips(ops, bfile, times, chans, device):
    """Whitened clips (n, len(chans), nt) for spikes at `times` across one sequential pass."""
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
        ib_ok, xy1_ok = ib[ok], xy1[ok]
        c_t = torch.as_tensor(np.asarray(c), device=device)
        reqs.append((ib_ok, xy1_ok, c_t))
        if ib_ok.size:
            b_ord = np.argsort(ib_ok, kind='stable')
            ib_s, xy_s = ib_ok[b_ord], xy1_ok[b_ord]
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
            # One copy back per batch, not one per request.
            parts = []
            for k, sel, c_t in by_batch[b]:
                t = torch.as_tensor(sel, device=device)
                parts.append(X[c_t[:, None, None], t[None, :, None] + tw].permute(1, 0, 2))
            flat = torch.cat([p.reshape(-1) for p in parts]).cpu().numpy()
            a0 = 0
            for (k, _, _), p in zip(by_batch[b], parts):
                out[k].append(flat[a0:a0 + p.numel()].reshape(tuple(p.shape)))
                a0 += p.numel()
    C = [len(r[2]) for r in reqs]
    return [np.concatenate(o) if o else np.zeros((0, C[k], nt), np.float32) for k, o in enumerate(out)]


def _features(Xa, Xb):
    """Legacy pooled-SVD feature helper kept for unit-test compatibility."""
    Z = np.concatenate([Xa.reshape(len(Xa), -1), Xb.reshape(len(Xb), -1)]).astype(np.float64)
    Z -= Z.mean(0)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    F = Z @ Vt[:6].T
    return np.concatenate([F, np.ones((F.shape[0], 1))], 1)


def _separable_clips(Xa, Xb):
    """Fold-isolated out-of-sample waveform separability test on clips `Xa`, `Xb`.

    Within each training fold, builds an orthonormal basis spanning the exact class-mean
    difference `mu_b - mu_a` plus the top `SEP_PCS` within-class residual PCs so small
    minor populations never fall below the high-dimensional PCA phase transition and test
    folds never leak into basis selection.
    """
    if min(len(Xa), len(Xb)) == 0:
        return None
    Za = Xa.reshape(len(Xa), -1).astype(np.float64)
    Zb = Xb.reshape(len(Xb), -1).astype(np.float64)
    Z = np.r_[Za, Zb]
    labels = np.r_[-np.ones(len(Za)), np.ones(len(Zb))]
    if labels.size < 2 * _SPLIT_MIN_MINOR:
        return None
    if os.environ.get('KILOSORT_NO_FOLD_SUBSPACE_SEP'):
        return _size_aware_split(heldout_projection(_features(Xa, Xb), labels), labels)

    pos, neg = labels > 0, labels < 0
    if min(pos.sum(), neg.sum()) < _HELDOUT_MIN_CLASS:
        F = _features(Xa, Xb)
        return _size_aware_split(F @ _ridge_direction(F, labels), labels)

    fold = np.zeros(labels.size, dtype=bool)
    for m in (pos, neg):
        fold[np.flatnonzero(m)[1::2]] = True
    xproj = np.empty(labels.size, dtype=np.float64)
    for f in (fold, ~fold):
        tr = ~f
        Z_tr, y_tr = Z[tr], labels[tr]
        ma = Z_tr[y_tr < 0].mean(0)
        mb = Z_tr[y_tr > 0].mean(0)
        diff = mb - ma
        dn = float(np.linalg.norm(diff))
        d_vec = (diff / dn)[None, :] if dn > 1e-12 else np.zeros((1, Z.shape[1]))
        W_tr = np.where((y_tr < 0)[:, None], Z_tr - ma, Z_tr - mb)
        if dn > 1e-12:
            W_tr = W_tr - (W_tr @ d_vec.T) @ d_vec
        _, _, Vt = np.linalg.svd(W_tr, full_matrices=False)
        B = np.vstack([d_vec, Vt[:min(SEP_PCS, Vt.shape[0])]])
        Q, _ = np.linalg.qr(B.T)
        Xs_tr = np.c_[Z_tr @ Q, np.ones(Z_tr.shape[0])]
        Xs_te = np.c_[Z[f] @ Q, np.ones(int(f.sum()))]
        xproj[f] = Xs_te @ _ridge_direction(Xs_tr, y_tr)
    return _size_aware_split(xproj, labels)


def _sample_rows(rows, k):
    if rows.size <= k:
        return rows
    return rows[np.linspace(0, rows.size - 1, k).round().astype(np.int64)]


def find_merges(ops, bfile, st, clu, n_units, device, E=None, cnt=None, shift=None,
                info=None, Wall=None, sel_batches=None):
    """Find same-neuron merges and duplicate drops across candidate EI pairs."""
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
        sel = (np.asarray(sel_batches, dtype=np.int64)
               if sel_batches is not None else np.arange(int(bfile.n_batches)))
    in_sel = np.zeros(int(bfile.n_batches), bool)
    in_sel[sel] = True
    E = E.float()
    cnt = torch.as_tensor(cnt).cpu().numpy()
    shift = torch.as_tensor(shift).cpu().numpy().astype(np.int64)
    xy = np.stack([np.asarray(ops['probe']['xc']), np.asarray(ops['probe']['yc'])], 1).astype(float)
    pitch = _pitch(xy)
    energy = E.pow(2).sum(2)
    alive = ((torch.as_tensor(cnt) >= ei_peel.MIN_SPIKES).numpy()
             & (energy.sum(1) > 0).cpu().numpy())
    # Local Wall-anchored main channel protects noisy units from far-channel hijacking.
    main_glob = energy.argmax(1).cpu().numpy()
    if Wall is not None and Wall.shape[0] == n_units and Wall.shape[1] == E.shape[1]:
        w_mask = (torch.as_tensor(Wall, device=E.device).float().pow(2).sum(2) > 0)
        e_masked = torch.where(w_mask, energy, torch.zeros_like(energy))
        has_local = e_masked.sum(1) > 0
        main = torch.where(has_local, e_masked.argmax(1), energy.argmax(1)).cpu().numpy()
    else:
        main = main_glob
    pos = xy[main]
    pos_glob = xy[main_glob]
    soma_dist = np.hypot(*(pos - pos_glob).T)
    idx = np.flatnonzero(alive)
    d = np.hypot(*(pos[idx][:, None, :] - pos[idx][None, :, :]).transpose(2, 0, 1))
    r_cand = PITCHES * pitch * (1 + 1e-6)
    ii, jj = np.nonzero(np.triu(d <= r_cand, 1))
    pairs = np.stack([idx[ii], idx[jj]], 1) if ii.size else np.zeros((0, 2), np.int64)
    pair_dist = np.asarray(d[ii, jj], dtype=float) if ii.size else np.zeros(0, dtype=float)
    max_lag = max(1, _samples(EI_LAG_MS, fs))
    cos, lag = ei_similarity(E, pairs, max_lag)
    if info is not None:
        info['main'] = np.where(alive, main, -1).astype(np.int64)
        info['cand'] = dict(pairs=np.asarray(pairs).copy(), dist=pair_dist.copy(),
                            cos=np.asarray(cos).copy())
        info['skipped'] = []
    keep = cos >= EI_COS
    pairs, pair_dist, cos, lag = pairs[keep], pair_dist[keep], cos[keep], lag[keep]
    logger.info(f'same-neuron candidates: {keep.size} unit pairs within {PITCHES:g} pitches '
                f'({pitch:.0f} um), {int(keep.sum())} with EI cosine >= {EI_COS}')

    by_unit = np.argsort(clu, kind='stable')
    edges = np.searchsorted(clu[by_unit], np.arange(n_units + 1))
    rows_of = lambda u: by_unit[edges[u]:edges[u + 1]]
    trains = {}
    group_trains = {}
    dropped = np.zeros(t_all.size, bool)
    sh = _samples(SHADOW_MS, fs)

    def live_rows(u):
        r = rows_of(u)
        return r[~dropped[r]]

    def train(u):
        if u not in trains:
            trains[u] = np.sort(t_all[live_rows(u)])
        return trains[u]

    n_sp = np.diff(edges)
    root = np.arange(n_units)
    off = np.zeros(n_units, np.int64)
    members = {u: [u] for u in range(n_units)}
    group_n = n_sp.copy()

    def group_train(r):
        if len(members[r]) == 1:
            return train(r)
        if r not in group_trains:
            group_trains[r] = np.sort(np.concatenate([train(m) - off[m] for m in members[r]]))
        return group_trains[r]

    def sep_rows(u, exclude_near=None, o_ab=0):
        r = live_rows(u)
        if exclude_near is not None and r.size:
            r = r[~near(exclude_near, t_all[r] - o_ab, sh)]
        r_sel = r[in_sel[np.clip(ib_all[r], 0, in_sel.size - 1)]]
        return r_sel if r_sel.size >= _SPLIT_MIN_MINOR else r

    def pair_offset(k):
        i, j = int(pairs[k, 0]), int(pairs[k, 1])
        return i, j, int(lag[k]) - int(shift[j]) + int(shift[i])

    Ef = _focus_ei_channels(E)
    ei_norm = Ef.pow(2).sum((1, 2)).sqrt().cpu().numpy()
    order = np.argsort(-cos, kind='stable')

    # Pre-fetch all initial waveform-test pairs (both full `sep` and `dd_rest`) in one batch pass
    UND_FULL = ('low_power_undecided', 'borderline_dip_undecided', 'dip_amp_undecided')
    need_reqs = []
    for k in order:
        i, j, o_ij = pair_offset(k)
        a, b, o_ab = (i, j, o_ij) if n_sp[i] >= n_sp[j] else (j, i, -o_ij)
        nr = float(min(ei_norm[i], ei_norm[j]) / max(ei_norm[i], ei_norm[j], 1e-12))
        _, r0, _ = decide(train(a), train(b), fs, offset=o_ab,
                          ei_cos=float(cos[k]), ei_norm_ratio=nr, dist_um=float(pair_dist[k]))
        if r0 in UND_FULL:
            need_reqs.append(('full', a, b, o_ab, None))
        elif r0 == 'dd_rest_undecided':
            need_reqs.append(('rest', a, b, o_ab, train(a)))

    tic = time.time()
    sep_cache = _separable_many(ops, bfile, E, need_reqs, sep_rows, t_all, ib_all, device)
    logger.info(f'same-neuron waveform test: {len(need_reqs)} pairs ({time.time() - tic:.1f}s)')

    log = []
    for pos_idx, k in enumerate(order):
        i, j, o_ij = pair_offset(k)
        ri, rj = root[i], root[j]
        if ri == rj:
            if info is not None:
                info['skipped'].append((i, j))
            continue
        O = off[i] + o_ij - off[j]
        if group_n[ri] >= group_n[rj]:
            A, B, O_ab = ri, rj, O
        else:
            A, B, O_ab = rj, ri, -O
        a_u, b_u = (i, j) if A == ri else (j, i)
        o_u = o_ij if a_u == i else -o_ij
        dist_k = float(pair_dist[k])
        nr = float(min(ei_norm[i], ei_norm[j]) / max(ei_norm[i], ei_norm[j], 1e-12))

        def _fetch_missing(mode_req, a_u=a_u, b_u=b_u, o_u=o_u, A=A, O_ab=O_ab, pos_idx=pos_idx):
            key = (mode_req, a_u, b_u)
            if key in sep_cache:
                return sep_cache[key]
            excl = group_train(A) if mode_req == 'rest' else None
            batch_reqs = [(mode_req, a_u, b_u, o_u, excl)]
            seen = {key}
            for k2 in order[pos_idx + 1:]:
                i2, j2, o_ij2 = pair_offset(k2)
                ri2, rj2 = root[i2], root[j2]
                if ri2 == rj2:
                    continue
                O2 = off[i2] + o_ij2 - off[j2]
                if group_n[ri2] >= group_n[rj2]:
                    A2, B2, O_ab2 = ri2, rj2, O2
                else:
                    A2, B2, O_ab2 = rj2, ri2, -O2
                a2, b2 = (i2, j2) if A2 == ri2 else (j2, i2)
                o2 = o_ij2 if a2 == i2 else -o_ij2
                nr2 = float(min(ei_norm[i2], ei_norm[j2]) / max(ei_norm[i2], ei_norm[j2], 1e-12))
                _, r2, _ = decide(group_train(A2), group_train(B2), fs, offset=O_ab2,
                                  ei_cos=float(cos[k2]), ei_norm_ratio=nr2, dist_um=float(pair_dist[k2]))
                if r2 in UND_FULL:
                    k_cand = ('full', a2, b2)
                    if k_cand not in sep_cache and k_cand not in seen:
                        seen.add(k_cand)
                        batch_reqs.append(('full', a2, b2, o2, None))
                elif r2 == 'dd_rest_undecided':
                    k_cand = ('rest', a2, b2)
                    if k_cand not in sep_cache and k_cand not in seen:
                        seen.add(k_cand)
                        batch_reqs.append(('rest', a2, b2, o2, group_train(A2)))
            sep_cache.update(_separable_many(ops, bfile, E, batch_reqs, sep_rows, t_all, ib_all, device))
            return sep_cache[key]

        sep_fn = lambda: _fetch_missing('full')
        sep_rest_fn = lambda: _fetch_missing('rest')

        ok, rule, stats = decide(group_train(A), group_train(B), fs, offset=O_ab,
                                 sep=sep_fn, sep_rest=sep_rest_fn,
                                 ei_cos=float(cos[k]), ei_norm_ratio=nr, dist_um=dist_k)
        stats.update(a=int(A), b=int(B), unit_a=int(a_u), unit_b=int(b_u),
                     ei_cos=round(float(cos[k]), 4), rule=rule, merged=bool(ok))
        log.append(stats)
        if rule == 'dd_drop' and len(members[B]) == 1:
            rb = live_rows(B)
            dup = near(group_train(A), t_all[rb] - O_ab, sh)
            dropped[rb[dup]] = True
            trains.pop(B, None)
            group_trains.pop(B, None)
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
        group_trains.pop(A, None)
        group_trains.pop(B, None)

    # Distal copy dedup: pairs whose local Wall peaks are > 2 pitches apart (e.g.
    # dendritic / proximal-axonal tails 100-160 um from soma on 30 um MEAs) yet whose
    # full-array global EI peaks match within 2 pitches with EI cosine >= 0.90.
    # Never union-merges (protects the soma from any second neuron at the distal site);
    # strictly strips coincident duplicate spikes from the distal unit only.
    if not os.environ.get('KILOSORT_NO_DISTAL_DD_DROP') and idx.size >= 2:
        d_glob = np.hypot(*(pos_glob[idx][:, None, :] - pos_glob[idx][None, :, :]).transpose(2, 0, 1))
        di, dj = np.nonzero(np.triu((d > r_cand) & (d_glob <= r_cand), 1))
        if di.size:
            dpairs = np.stack([idx[di], idx[dj]], 1)
            # Keep only unambiguous (soma, distal) pairs: one within r_cand of global EI peak, one beyond.
            sa = soma_dist[dpairs[:, 0]] <= r_cand
            sb = soma_dist[dpairs[:, 1]] <= r_cand
            one_soma = sa ^ sb
            dpairs = dpairs[one_soma]
            if dpairs.shape[0]:
                # Orient so col 0 = soma, col 1 = distal copy
                swap = soma_dist[dpairs[:, 1]] <= r_cand
                dpairs = np.where(swap[:, None], dpairs[:, ::-1], dpairs)
                dcos, dlag = ei_similarity(E, dpairs, max_lag)
                keep_d = dcos >= EI_COS
                dpairs, dcos, dlag = dpairs[keep_d], dcos[keep_d], dlag[keep_d]
                fl, fh = _samples(FLANK_MS[0], fs), _samples(FLANK_MS[1], fs)
                for k_d in np.argsort(-dcos, kind='stable'):
                    u_soma = int(dpairs[k_d, 0])
                    u_dist = int(dpairs[k_d, 1])
                    ra_root, rb_root = int(root[u_soma]), int(root[u_dist])
                    if ra_root == rb_root or group_n[ra_root] == 0 or group_n[rb_root] == 0:
                        continue
                    o_sd = int(dlag[k_d]) - int(shift[u_dist]) + int(shift[u_soma])
                    O_sd = int(off[u_soma]) + o_sd - int(off[u_dist])
                    ta_g = group_train(ra_root)
                    rb_rows = np.concatenate([live_rows(m) for m in members[rb_root]])
                    if ta_g.size == 0 or rb_rows.size == 0:
                        continue
                    tb_shifted = t_all[rb_rows] - (off[clu[rb_rows]] + O_sd)
                    dup = near(ta_g, tb_shifted, sh)
                    n_coinc = int(dup.sum())
                    if n_coinc < 20:
                        continue
                    frac = max(n_coinc / max(ta_g.size, 1), n_coinc / max(rb_rows.size, 1))
                    if frac < 0.30:
                        continue
                    # Chance coincidence in +-sh from FLANK_MS band
                    tb_sorted = np.sort(tb_shifted)
                    _, exp_ref = refractory_counts(ta_g, tb_sorted, fs)
                    w_ref = max(_samples(REF_MS, fs) - sh + 1, 1)
                    chance = exp_ref * (max(2 * sh - 1, 1) / (2.0 * w_ref))
                    if n_coinc < 5.0 * max(chance, 1.0):
                        continue
                    dropped[rb_rows[dup]] = True
                    for m in members[rb_root]:
                        trains.pop(m, None)
                    group_trains.pop(rb_root, None)
                    group_n[rb_root] -= n_coinc
                    log.append(dict(
                        a=ra_root, b=rb_root, unit_a=u_soma, unit_b=u_dist,
                        ei_cos=round(float(dcos[k_d]), 4), rule='distal_dd_drop',
                        merged=False, dropped=n_coinc, frac=round(float(frac), 3),
                    ))
    return root.copy(), off, dropped, log


def _separable_many(ops, bfile, E, reqs, sep_rows_fn, t_all, ib_all, device):
    """Evaluate out-of-sample waveform separability for `(mode, a, b, offset, excl)` requests."""
    if not reqs:
        return {}
    times, chans = [], []
    for mode, a, b, o, excl in reqs:
        k = min(SEP_CHANS, E.shape[1])
        ch = np.union1d(torch.topk(E[a].pow(2).sum(1), k).indices.cpu().numpy(),
                        torch.topk(E[b].pow(2).sum(1), k).indices.cpu().numpy())
        rb = _sample_rows(sep_rows_fn(b, exclude_near=excl, o_ab=o), SEP_SPIKES)
        ra = sep_rows_fn(a)
        if rb.size:
            ra_same_b = ra[np.isin(ib_all[ra], np.unique(ib_all[rb]))]
            if ra_same_b.size >= _SPLIT_MIN_MINOR:
                ra = ra_same_b
        ra = _sample_rows(ra, SEP_SPIKES)
        times += [np.sort(t_all[ra]), np.sort(t_all[rb]) - o]
        chans += [ch, ch]
    X = _clips(ops, bfile, times, chans, device)
    out = {}
    for idx, (mode, a, b, _, _) in enumerate(reqs):
        out[(mode, a, b)] = _separable_clips(X[2 * idx], X[2 * idx + 1])
    return out


PAIR_COLS = ('unit_a', 'unit_b', 'final_a', 'final_b', 'dist_um', 'ei_cos', 'outcome',
             'merged', 'same_final_unit')


def pairs_table(info, log, target):
    """Build diagnostic table of all candidate pairs within `PITCHES` pitches."""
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
    with open(os.path.join(str(results_dir), 'same_neuron_pairs.tsv'), 'w') as f:
        f.write('\t'.join(PAIR_COLS) + '\n')
        for r in rows:
            f.write('\t'.join(str(r[c]) for c in PAIR_COLS) + '\n')


def apply_merges(ops, st, clu, tF, Wall, target, off, shadow, dropped=None, inplace=False):
    """Remove dropped duplicates; align, relabel, deduplicate, and compact merged units."""
    from kilosort.template_matching import roll_features
    from kilosort.utils import permute_rows_inplace
    n_units = int(Wall.shape[0])
    clu = np.asarray(clu).astype(np.int64)
    moved = np.flatnonzero(target != np.arange(n_units))
    n_drop = int(dropped.sum()) if dropped is not None else 0
    if moved.size == 0 and n_drop == 0:
        return st, clu.astype('int32'), tF, Wall, 0

    orig = np.flatnonzero(~dropped) if n_drop else np.arange(clu.size, dtype=np.int64)
    st_live = st[orig].copy()
    clu_old = clu[orig]
    clu_live = clu_old.copy()
    if moved.size:
        is_moved = np.zeros(n_units, bool)
        is_moved[moved] = True
        m_rows = np.flatnonzero(is_moved[clu_old])
        if m_rows.size:
            st_live[m_rows, 0] -= off[clu_old[m_rows]]
            clu_live[m_rows] = target[clu_old[m_rows]]
    by_time = np.argsort(st_live[:, 0], kind='stable')
    st_live, clu_live, clu_old, orig = st_live[by_time], clu_live[by_time], clu_old[by_time], orig[by_time]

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
        st_live, clu_live, clu_old, orig = st_live[kk], clu_live[kk], clu_old[kk], orig[kk]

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
            for u, s0, s1 in zip(su, starts, np.r_[starts[1:], s_rows.size]):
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
    """Run post-peel impure-cluster resplit followed by same-neuron merge and dedup."""
    ops.pop('same_neuron_main', None)
    if disabled():
        logger.info('same-neuron merge skipped (KILOSORT_NO_SAME_NEURON_MERGE)')
        return st, clu, tF, Wall
    from kilosort import resplit
    clu, Wall, _ = resplit.run(ops, st, clu, tF, Wall)
    n_units_pre = int(Wall.shape[0])
    E_pre = cnt_pre = shift_pre = sel_pre = None
    if n_units_pre > 0:
        tic_ei = time.time()
        clu_pre = np.asarray(clu).astype(np.int64)
        ib_all, _ = ei_peel._batch_positions(ops, bfile, st, 'peel')
        sel_pre = ei_batches(ib_all, clu_pre, n_units_pre, bfile.n_batches)
        E_pre, cnt_pre, shift_pre = ei_peel.unit_eis(
            ops, bfile, st, clu_pre, n_units_pre, 'peel', device=device,
            return_shift=True, batches=sel_pre)
        logger.info(f'same-neuron EIs from {sel_pre.size} of {int(bfile.n_batches)} batches '
                    f'({time.time() - tic_ei:.1f}s)')
        clu, Wall, dist_info = resplit.run_distant(ops, bfile, st, clu, tF, Wall, device, E=E_pre)
        n_units = int(Wall.shape[0])
        if dist_info.get('n_splits', 0) > 0:
            changed = sorted({s['parent'] for s in dist_info['splits']}
                             | {s['new_unit'] for s in dist_info['splits']})
            clu_arr = np.asarray(clu).astype(np.int64)
            mask_ch = np.isin(clu_arr, changed)
            remap_ch = {u: idx for idx, u in enumerate(changed)}
            clu_sub = np.array([remap_ch[int(u)] for u in clu_arr[mask_ch]], dtype=np.int64)
            sel_upd = ei_batches(ib_all[mask_ch], clu_sub, len(changed), bfile.n_batches)
            E_upd, cnt_upd, shift_upd = ei_peel.unit_eis(
                ops, bfile, st[mask_ch], clu_sub, len(changed), 'peel',
                device=device, return_shift=True, batches=sel_upd)
            E_full = torch.zeros((n_units, E_pre.shape[1], E_pre.shape[2]),
                                 dtype=E_pre.dtype, device=E_pre.device)
            cnt_full = torch.zeros(n_units, dtype=cnt_pre.dtype, device=cnt_pre.device)
            shift_full = torch.zeros(n_units, dtype=shift_pre.dtype, device=shift_pre.device)
            E_full[:n_units_pre] = E_pre
            cnt_full[:n_units_pre] = cnt_pre
            shift_full[:n_units_pre] = shift_pre
            ch_t = torch.as_tensor(changed, dtype=torch.int64, device=E_pre.device)
            E_full[ch_t] = E_upd
            cnt_full[ch_t] = cnt_upd
            shift_full[ch_t] = shift_upd
            E_pre, cnt_pre, shift_pre = E_full, cnt_full, shift_full
            sel_pre = np.unique(np.concatenate([sel_pre, sel_upd]))
    tic = time.time()
    n_units = int(Wall.shape[0])
    info = {}
    target, off, dropped, log = find_merges(ops, bfile, st, clu, n_units, device,
                                            E=E_pre, cnt=cnt_pre, shift=shift_pre,
                                            info=info, Wall=Wall, sel_batches=sel_pre)
    fs = float(ops['fs'])
    st, clu, tF, Wall, n_dup = apply_merges(ops, st, clu, tF, Wall, target, off,
                                            _samples(SHADOW_MS, fs), dropped,
                                            inplace=True)
    from kilosort.template_matching import drop_spikes_outside_recording
    st, clu, tF = drop_spikes_outside_recording(st, clu, tF, bfile.n_samples, 'same-neuron merge')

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
