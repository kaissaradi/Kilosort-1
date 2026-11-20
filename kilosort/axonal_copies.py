"""Axonal-copy labelling: which unit repeats another unit's spikes at one lag?

Started as a port of MEA-fieldlab validation/sorter_qa/gtqc_report
(axonal_copies.py best_copy / copy_table, remove_axonal_copies.py --mode mark);
the rule below follows the same-neuron step (kilosort.same_neuron) instead of the
script's. No spike changes.

Rule (units with >= MIN_UNIT spikes, main template channels <= R_UM apart)
--------------------------------------------------------------------------
Lag      the peak of the pair's cross-correlogram over -MAXLAG..MAXLAG: the lag
         with most pairs inside one (2*HALF+1)-sample window (best_copy).
         Candidates have >= CAND of the smaller unit's spikes in that window
         beyond chance (the two rates over the recording); each pair is
         searched once, from its smaller unit.
Shadow   the detection shadow exists only where one site sees both units:
         main channels within same_neuron's candidate range (PITCHES x
         same_neuron._pitch). There |lag| < SHADOW_MS is a double detection
         (same_neuron's business), never a copy. Farther apart any lag >= 1
         sample is propagation (data019 593/18: 0.2 ms at 250 um). Lag 0 is
         never a copy. Lag-matched pairs inside the shadow (1 sample when far)
         are not counted.
Shared   a unit's spikes with a partner spike at the lag (+-HALF, outside the
         shadow), minus the count the 10-30 ms flank of the same correlogram
         predicts by chance.
Rest     a unit's other spikes. Are they the shared neuron's events that the
         partner missed? The partner's spikes around the lag (HALF <
         |dt - lag| <= REF_MS) are then that neuron's own spikes inside its
         refractory period: absent. (Not from same_neuron's REST_MS: a copy is
         one event at one lag +-HALF; with the ring from REST_MS, data019 pairs
         with lags spread over +-0.75 ms passed, 3 of them CCG 'synchrony'.)
         The rest's share of the neuron is 1 - observed / expected (expected from the flank, as same_neuron.refractory_counts);
         no evidence (0) when expected < MIN_EXP. Two coupled neurons (gap
         junctions also give a sharp peak at a short lag) have no such dip.
Synchrony  either unit's rest holds MORE partner spikes around the lag than
         expected (Poisson upper tail <= DIP_P): the pair is two neurons firing
         together (or one neuron's burst), not one event seen twice; it fails,
         as in the same-neuron step.
Parent   the unit that holds the neuron more completely: more neuron events
         = shared + rest share x rest (point estimate; a rest with no power
         counts as the unit's own neuron). Not the template polarity: on data019
         that picked the big, complete unit as the copy.
Copy     the other unit, labelled when its neuron events are >= COPY of its
         spikes: shared + the rest's share at the lower bound of its one-sided
         (1 - DIP_P) Poisson interval. A copy with most spikes from another
         neuron (a mixture) is not labelled: a second neuron is never dropped.
         A unit that is the copy in several pairs takes the parent with the
         largest fraction.
Chains   a copy whose parent is itself a labelled copy points to the root
         parent; in a cycle the weakest label (lowest fraction) is dropped.

Every labelled pair is listed in cluster_axonal.tsv (cluster_id = copy,
partner = the parent it was measured against, lag_samples = copy time - parent time, copy_frac = the copy's
neuron-event fraction, partner_frac = the parent's shared fraction,
velocity_m_s, action = 'marked'). The copy gets the label 'axonal' in
cluster_KSLabel.tsv and cluster_group.tsv and a row in cluster_AxonalCopyOf.tsv
(cluster_id, AxonalCopyOf = root parent, KSLabel_before).

Sample constants are those of the script at 20 kHz and scale with fs.
KILOSORT_NO_AXONAL_LABEL=1 skips the labelling (a check switch, not a setting).
"""
import os

from numba import njit, prange
import numpy as np
from scipy.stats import chi2, poisson

from kilosort.same_neuron import (SHADOW_MS, REF_MS, FLANK_MS, MIN_EXP, DIP_P, PITCHES,
                                  pair_diffs, _samples, _pitch)

R_UM, MAXLAG, HALF, COPY = 600.0, 50, 5, 0.5   # MAXLAG, HALF in samples at 20 kHz
CAND = 0.1              # candidate pair: >= CAND of one unit's spikes in the lag window
PRUNE = CAND            # best_copy gives up below this many pairs per spike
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


def _shadow(fs, near):
    """Shadow in samples: SHADOW_MS for units at one site, else 1 (lag 0 only)."""
    return _samples(SHADOW_MS, fs) if near else 1


def lag_matched(ta, tb, lag, fs=20000, near=True):
    """Boolean per spike of sorted ta: a spike of sorted tb at tb - ta within lag +- HALF,
    pairs inside the shadow not counted (they are double detections)."""
    _, half = _scaled(fs)
    sh = _shadow(fs, near)
    lo, hi = lag - half, lag + half
    if lag > 0:
        lo = max(lo, sh)
    else:
        hi = min(hi, -sh)
    out = np.zeros(ta.size, bool)
    if tb.size == 0 or lo > hi:
        return out
    i = np.searchsorted(tb, ta + lo)
    ok = i < tb.size
    out[ok] = tb[i[ok]] <= ta[ok] + hi
    return out


def _counts_around(ta, tb, lag, fs):
    """(ref, flank, w_ref, w_flank, w_window): pairs (spike of ta, spike of tb) with
    e = tb - ta - lag in HALF < |e| <= REF_MS and FLANK_MS[0] < |e| <= FLANK_MS[1], and the
    samples spanned by those bands and by the lag window |e| <= HALF."""
    _, half = _scaled(fs)
    rl, rh = half, _samples(REF_MS, fs)
    fl, fh = _samples(FLANK_MS[0], fs), _samples(FLANK_MS[1], fs)
    ae = np.abs(pair_diffs(ta + lag, tb, fh))
    return (int(((ae > rl) & (ae <= rh)).sum()), int(((ae > fl) & (ae <= fh)).sum()),
            2 * (rh - rl), 2 * (fh - fl), 2 * half + 1)


def side_evidence(ta, tb, lag, fs=20000, near=True):
    """Unit a against partner b at lag (tb ~ ta + lag). Returns dict:
    n, shared (lag-matched spikes minus chance), rest, rest_share (point estimate, None
    without power), rest_low (lower bound, 0 without power), events (shared + point
    share x rest, rest counted fully without power), frac (shared + rest_low x rest) / n."""
    m = lag_matched(ta, tb, lag, fs, near)
    n, n_m = ta.size, int(m.sum())
    _, flank_all, _, w_fl, w_win = _counts_around(ta, tb, lag, fs)
    chance = flank_all * w_win / w_fl
    shared = max(n_m - chance, 0.0)
    rest = ta[~m]
    obs, flank, w_ref, w_fl, _ = _counts_around(rest, tb, lag, fs)
    exp = flank * w_ref / w_fl
    if exp >= MIN_EXP:
        share = float(np.clip(1.0 - obs / exp, 0.0, 1.0))
        upper = chi2.ppf(1.0 - DIP_P, 2 * (obs + 1)) / 2.0     # one-sided Poisson upper bound
        low = float(np.clip(1.0 - upper / exp, 0.0, 1.0))
    else:
        share, low = None, 0.0
    n_rest = rest.size
    events = shared + (1.0 if share is None else share) * n_rest
    excess = bool(obs > exp and poisson.sf(obs - 1, max(exp, 1e-9)) <= DIP_P)
    return dict(n=int(n), matched=n_m, shared=float(shared), rest=int(n_rest), obs=obs,
                exp=float(exp), rest_share=share, rest_low=low, events=float(events), excess=excess,
                frac=float((shared + low * n_rest) / max(n, 1)))


def judge_pair(ta, tb, lag, fs=20000, near=True):
    """A candidate pair (a, b) at lag (tb ~ ta + lag); near: main channels within
    same_neuron's candidate range. Returns dict kind ('double detection', 'synchrony' or
    'copy'), copy (0 = a, 1 = b), frac (the copy's neuron-event fraction), lag (copy time -
    parent time), ev_a, ev_b (side_evidence)."""
    if abs(lag) < _shadow(fs, near):
        return dict(kind='double detection', copy=None, frac=0.0, lag=lag, ev_a=None, ev_b=None)
    ea, eb = side_evidence(ta, tb, lag, fs, near), side_evidence(tb, ta, -lag, fs, near)
    # parent = more neuron events; equal (no power either side, same counts): more spikes
    copy = 0 if (ea['events'], ea['n']) < (eb['events'], eb['n']) else 1
    kind = 'synchrony' if (ea['excess'] or eb['excess']) else 'copy'
    return dict(kind=kind, copy=copy, frac=(ea, eb)[copy]['frac'],
                lag=(lag if copy == 1 else -lag), ev_a=ea, ev_b=eb)


def copy_table(st, cl, T, cp, fs=20000, main=None):
    """Candidate pairs and their judgement. st, cl: spike times / clusters; T: templates
    (n_units, nt, n_chan); cp: channel positions (n_chan, 2). Returns (rows, trains, n_spikes);
    one row per candidate pair (copy, parent, lag = copy - parent, frac, partner_frac,
    dist_um, velocity_m_s, polarity of both, evidence of both). main: per-unit main channel
    (same_neuron's EI energy argmax, -1 = none); else, and for -1, the template ptp argmax."""
    st = np.asarray(st).astype(np.int64).ravel()
    cl = np.asarray(cl).astype(np.int64).ravel()
    nu = max(T.shape[0], int(cl.max()) + 1 if cl.size else 0)
    ptp = np.ptp(T, 1)
    mc = np.zeros(nu, int)
    mc[:T.shape[0]] = ptp.argmax(1)
    if main is not None:
        main = np.asarray(main, np.int64).ravel()
        assert main.size == T.shape[0], 'one main channel per template'
        mc[:T.shape[0]] = np.where(main >= 0, main, mc[:T.shape[0]])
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
    _, half = _scaled(fs)
    w = 2 * half + 1
    dur = float(st.max() - st.min() + 1) if st.size else 1.0
    near_um = PITCHES * _pitch(np.asarray(cp, float)) * (1 + 1e-6)   # as same_neuron candidates
    cand = {}
    for u in live:
        nb = live[(live > u) & (np.hypot(*(pos[live] - pos[u]).T) <= R_UM)]
        n_min = np.minimum(n_sp[u], n_sp[nb])
        # ub counts three bins (3 w samples): chance there is n_u n_v 3 w / dur
        nb = nb[ub[u, nb] >= CAND * n_min + n_sp[u] * n_sp[nb] * 3 * w / dur]
        for v in nb:
            a, b = (u, v) if n_sp[u] <= n_sp[v] else (v, u)
            f, L = best_copy(trains[a], trains[b], fs)
            if L is not None and f - n_sp[b] * w / dur >= CAND:
                cand[(u, v)] = L if a == u else -L          # lag of v after u
    rows = []
    for (a, b), L in sorted(cand.items()):
        near = bool(np.hypot(*(pos[a] - pos[b])) <= near_um)
        j = judge_pair(trains[a], trains[b], L, fs, near)
        if j['kind'] == 'double detection':
            continue
        c, p = (a, b) if j['copy'] == 0 else (b, a)
        ec, ep = (j['ev_a'], j['ev_b']) if j['copy'] == 0 else (j['ev_b'], j['ev_a'])
        lag_cp, frac = j['lag'], j['frac']
        dist = float(np.hypot(*(pos[c] - pos[p])))
        vel = dist * 1e-6 / (abs(lag_cp) / float(fs))
        rows.append(dict(kind=j['kind'], near=near, copy=int(c), parent=int(p), lag=int(lag_cp), frac=frac,
                         partner_frac=ep['shared'] / max(ep['n'], 1), dist_um=dist,
                         velocity_m_s=vel, pol_copy=float(pol[c]), pol_parent=float(pol[p]),
                         ev_copy=ec, ev_parent=ep))
    return rows, trains, n_sp


def resolve_chains(best):
    """best = {copy: (parent, frac)} -> {copy: root parent}. A copy whose parent is itself
    a copy points to the root; in a cycle the weakest label (lowest frac) is dropped."""
    best = dict(best)
    while True:
        cycle = None
        for c in best:
            seen, x = [], c
            while x in best and x not in seen:
                seen.append(x)
                x = best[x][0]
            if x in seen:
                cycle = seen[seen.index(x):]
                break
        if cycle is None:
            break
        del best[min(cycle, key=lambda u: (best[u][1], u))]
    root = {}
    for c in best:
        x = c
        while x in best:
            x = best[x][0]
        root[c] = x
    return root


def copy_pairs(st, cl, T, cp, fs=20000, main=None):
    """The labelled pairs. Returns (table, copy_side): table = list of (copy, parent it was
    measured against, lag, copy_frac, partner_frac, velocity) sorted by copy; copy_side =
    {copy unit: root parent} (resolve_chains)."""
    rows, _, _ = copy_table(st, cl, T, cp, fs, main=main)
    best = {}
    for r in rows:
        if r['kind'] == 'copy' and r['frac'] >= COPY and (r['copy'] not in best or r['frac'] > best[r['copy']]['frac']):
            best[r['copy']] = r
    copy_side = resolve_chains({c: (r['parent'], r['frac']) for c, r in best.items()})
    table = [(c, r['parent'], r['lag'], r['frac'], r['partner_frac'], r['velocity_m_s'])
             for c, r in sorted(best.items()) if c in copy_side]
    return table, copy_side


def write_tables(results_dir, table, copy_side, ks_labels):
    """cluster_axonal.tsv and cluster_AxonalCopyOf.tsv, in the script's format.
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
