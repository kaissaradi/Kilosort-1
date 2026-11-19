"""Axonal-copy labelling: which unit repeats another unit's spikes at one lag?

Ported from MEA-fieldlab validation/sorter_qa/gtqc_report (axonal_copies.py
best_copy / copy_table and remove_axonal_copies.py --mode mark --direction
mutual), so the sorter writes the labels itself. No spike changes.

A pair (u, v) is a copy pair when >= COPY of u's spikes have a spike of v at
one lag (+-HALF samples, lag within +-MAXLAG, main template channels <= R_UM
apart; units with >= MIN_UNIT spikes). Every pair is listed in
cluster_axonal.tsv (cluster_id, partner, lag_samples, copy_frac, partner_frac,
velocity_m_s, action = 'marked'). The copy side of each pair is the less
negative-dominant unit (template polarity (max + min) / (max - min) on its main
channel); it gets the label 'axonal' in cluster_KSLabel.tsv and
cluster_group.tsv and a row in cluster_AxonalCopyOf.tsv (cluster_id,
AxonalCopyOf, KSLabel_before).

Sample constants are those of the script at 20 kHz and scale with fs.
KILOSORT_NO_AXONAL_LABEL=1 skips the labelling (a check switch, not a setting).
"""
import os

from numba import njit, prange
import numpy as np

R_UM, MAXLAG, HALF, COPY = 600.0, 50, 5, 0.5   # MAXLAG, HALF in samples at 20 kHz
PRUNE = 0.2
MIN_UNIT = 50
AXONAL = 'axonal'


def disabled():
    return bool(os.environ.get('KILOSORT_NO_AXONAL_LABEL'))


def _scaled(fs):
    k = float(fs) / 20000.0
    return int(round(MAXLAG * k)), int(round(HALF * k))


def best_copy(ta, tb, fs=20000):
    """Largest fraction of sorted train ta with a spike of sorted train tb inside one
    (2*HALF+1)-sample window, over lags -MAXLAG..MAXLAG (tb ~ ta + lag). Returns (frac, lag);
    lag is None when the pair is pruned (frac is then an upper bound < PRUNE)."""
    maxlag, half = _scaled(fs)
    ta = np.asarray(ta, np.int64)
    tb = np.asarray(tb, np.int64)
    lo, hi = np.searchsorted(tb, ta - maxlag - half), np.searchsorted(tb, ta + maxlag + half, 'right')
    lens = hi - lo
    tot = int(lens.sum())
    if tot < PRUNE * ta.size:
        return tot / max(ta.size, 1), None
    ends = np.cumsum(lens)
    idx = np.arange(tot) - np.repeat(ends - lens, lens) + np.repeat(lo, lens)
    dd = tb[idx] - np.repeat(ta, lens)
    h = np.bincount(dd + maxlag + half, minlength=2 * (maxlag + half) + 1)
    win = np.convolve(h, np.ones(2 * half + 1, int), 'valid')
    # A sharp peak fills every window that contains it: report the lag with the most exact-lag
    # pairs inside the best window (ties: nearest the window centre), not the plateau's left end.
    k = int(win.argmax())
    c = h[k:k + 2 * half + 1]
    offs = np.arange(-half, half + 1)
    best = int(offs[np.lexsort((np.abs(offs), -c))[0]])
    lags = np.arange(-maxlag, maxlag + 1)
    return float(win[k] / ta.size), int(np.clip(lags[k] + best, -maxlag, maxlag))


@njit(cache=True, parallel=True)
def _window_bounds(bins, units, by_unit, starts, n_units, K):
    """ub[u, v] = largest sum of three neighbouring bin-difference counts of the pairs
    (spike of u, spike of v), bin differences |q| <= K. bins: time-sorted spike bins,
    units: their units, by_unit: indices into bins grouped by unit (ascending inside a
    unit), starts: segment starts of by_unit (n_units + 1). One unit at a time, so the
    count table (n_units x (2K + 1)) stays in cache."""
    ub = np.zeros((n_units, n_units), np.int64)
    for u in prange(n_units):
        s0, s1 = starts[u], starts[u + 1]
        if s1 == s0:
            continue
        L = np.zeros((n_units, 2 * K + 1), np.int32)
        for k in range(s0, s1):
            b = bins[by_unit[k]]
            lo = np.searchsorted(bins, b - K)
            hi = np.searchsorted(bins, b + K, 'right')
            for j in range(lo, hi):
                L[units[j], bins[j] - b + K] += 1
        for v in range(n_units):
            m = 0
            for q in range(2 * K - 1):
                x = L[v, q] + L[v, q + 1] + L[v, q + 2]
                if x > m:
                    m = x
            ub[u, v] = m
    return ub


def pair_upper_bounds(st, cl, n_units, fs=20000):
    """ub[u, v] >= the largest count best_copy(train u, train v) finds in one lag window.

    Bins of w = 2 * HALF + 1 samples. A pair at lag d sits at bin difference floor(d / w)
    or floor(d / w) + 1, so the 2 * HALF + 1 lags of one window fall in at most three
    consecutive bin differences: the window count is <= the largest sum of three
    neighbouring bin-difference counts. copy_frac = window count / n_u <= ub[u, v] / n_u.
    One numba pass over the spikes; the script compared every pair of units within
    R_UM (7 min on a 1,138-unit, 15 M-spike sort).
    """
    maxlag, half = _scaled(fs)
    w = 2 * half + 1
    K = (maxlag + half) // w + 1
    st = np.asarray(st).astype(np.int64).ravel()
    o = np.argsort(st, kind='stable')
    bins = st[o] // w
    units = np.asarray(cl).astype(np.int32).ravel()[o]
    by_unit = np.argsort(units, kind='stable')
    starts = np.searchsorted(units[by_unit], np.arange(int(n_units) + 1))
    return _window_bounds(bins, units, by_unit, starts, int(n_units), K)


def copy_table(st, cl, T, cp, fs=20000):
    """Per unit (>= MIN_UNIT spikes): polarity, best copy partner, lag, distance,
    velocity. st, cl: spike times / clusters; T: templates (n_units, nt, n_chan);
    cp: channel positions (n_chan, 2). Returns (rows, trains, n_spikes).

    Only partners that can reach COPY (pair_upper_bounds) are compared. A row with
    copy_frac >= COPY is the script's row exactly (the skipped partners are below
    COPY, so they cannot be the first maximum); a row below COPY may name a
    different partner than the script's, and no output uses those rows.
    """
    st = np.asarray(st).astype(np.int64).ravel()
    cl = np.asarray(cl).astype(np.int64).ravel()
    nu = max(T.shape[0], int(cl.max()) + 1 if cl.size else 0)
    ptp = np.ptp(T, 1)
    mc = np.zeros(nu, int)
    mc[:T.shape[0]] = ptp.argmax(1)
    w = np.zeros((nu, T.shape[1]))
    w[:T.shape[0]] = T[np.arange(T.shape[0]), :, mc[:T.shape[0]]]
    mx, mn = w.max(1), w.min(1)
    pol = (mx + mn) / (mx - mn + 1e-9)
    o = np.argsort(cl, kind='stable')
    cls_sorted = cl[o]
    st_o = st[o]
    edges = np.searchsorted(cls_sorted, np.arange(nu + 1))
    trains = [np.sort(st_o[edges[u]:edges[u + 1]]) for u in range(nu)]
    n_sp = np.array([t.size for t in trains])
    live = np.flatnonzero(n_sp >= MIN_UNIT)
    pos = cp[mc]
    ub = pair_upper_bounds(st, cl, nu, fs) if cl.size else np.zeros((nu, nu), np.int64)
    rows = []
    for u in live:
        ta = trains[u]
        nb = live[(live != u) & (np.hypot(*(pos[live] - pos[u]).T) <= R_UM)]
        nb = nb[ub[u, nb] >= COPY * ta.size]
        best = (0.0, 0, -1)
        for v in nb:
            f, L = best_copy(ta, trains[v], fs)
            if L is not None and f > best[0]:
                best = (f, L, int(v))
        f, L, v = best
        dist = float(np.hypot(*(pos[u] - pos[v]))) if v >= 0 else np.nan
        vel = dist * 1e-6 / (abs(L) / float(fs)) if (v >= 0 and L != 0) else np.inf
        rows.append(dict(unit=int(u), n=int(ta.size), polarity=float(pol[u]), copy_frac=f,
                         partner=v, lag=L, dist_um=dist, velocity_m_s=vel))
    return rows, trains, n_sp


def copy_pairs(st, cl, T, cp, fs=20000):
    """The copy pairs and the copy side of each, as remove_axonal_copies.py --mode mark.

    Returns (table, copy_side): table = list of (u, v, lag, copy_frac, partner_frac,
    velocity) sorted by (min, max) unit; copy_side = {copy unit: partner}.
    """
    rows, trains, _ = copy_table(st, cl, T, cp, fs)
    pol = {r['unit']: r['polarity'] for r in rows}
    pairs = {}
    for r in rows:
        if r['copy_frac'] >= COPY and r['partner'] >= 0:
            key = tuple(sorted((r['unit'], r['partner'])))
            if key not in pairs or r['copy_frac'] > pairs[key]['copy_frac']:
                pairs[key] = r
    table = []
    for key, r in sorted(pairs.items()):
        u, v = r['unit'], r['partner']
        f_vu, _ = best_copy(trains[v], trains[u], fs)
        table.append((u, v, r['lag'], r['copy_frac'], f_vu, r['velocity_m_s']))
    copy_side = {}
    for key, r in pairs.items():
        u, v = r['unit'], r['partner']
        cs = u if pol.get(u, 0) > pol.get(v, 0) else v
        copy_side[cs] = v if cs == u else u
    return table, copy_side


def write_tables(results_dir, table, copy_side, ks_labels):
    """cluster_axonal.tsv and cluster_AxonalCopyOf.tsv, byte-for-byte as the script.
    ks_labels: list of KSLabel per unit before relabelling. Returns the new labels."""
    with open(os.path.join(results_dir, 'cluster_axonal.tsv'), 'w') as fo:
        fo.write('cluster_id\tpartner\tlag_samples\tcopy_frac\tpartner_frac\tvelocity_m_s\taction\n')
        for u, v, lag, f, f_vu, vel in table:
            fo.write(f"{u}\t{v}\t{lag}\t{f:.4f}\t{f_vu:.4f}\t{vel:.3f}\tmarked\n")
    with open(os.path.join(results_dir, 'cluster_AxonalCopyOf.tsv'), 'w') as fo:
        fo.write('cluster_id\tAxonalCopyOf\tKSLabel_before\n')
        for c in sorted(copy_side):
            before = ks_labels[c] if c < len(ks_labels) else ''
            fo.write(f"{c}\t{copy_side[c]}\t{before}\n")
    return [AXONAL if i in copy_side else lab for i, lab in enumerate(ks_labels)]
