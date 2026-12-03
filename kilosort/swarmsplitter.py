import math
import os

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d
from scipy.stats import poisson

from kilosort.CCG import CCG_metrics, compute_CCG, use_pair_count

_BIMOD_EDGES = np.linspace(-2.0, 2.0, 400)


def labels_in(labels, members):
    """Boolean membership of integer `labels` in `members` via dense gather."""
    labels = np.asarray(labels)
    if labels.size == 0:
        return np.zeros(0, dtype=bool)
    members = np.asarray(members, dtype=np.int64).ravel()
    if members.size == 0:
        return np.zeros(labels.shape, dtype=bool)

    lo = int(min(labels.min(), members.min()))
    hi = int(max(labels.max(), members.max()))
    size = hi - lo + 1
    if size > max(2_000_000, 8 * (labels.size + members.size)):
        return np.isin(labels, members)

    table = np.zeros(size, dtype=bool)
    table[members - lo] = True
    return table[labels - lo]


def _member_bool_tables(my_clus, n_labels):
    """Dense boolean membership tables `table[node][label]` for `0..n_labels-1`."""
    tables = []
    for members in my_clus:
        t = np.zeros(int(n_labels), dtype=bool)
        if members:
            m = np.asarray(members, dtype=np.int64).ravel()
            if m.size:
                good = (m >= 0) & (m < n_labels)
                if np.any(good):
                    t[m[good]] = True
        tables.append(t)
    return tables


_HELDOUT_MIN_CLASS = 8
_SPLIT_MIN_MINOR = 15
_SPLIT_MIN_SEP = 2.0


def _ridge_direction(Xs, labels):
    """Class-balanced ridge discriminant direction."""
    pos = labels > 0
    n = float(labels.size)
    n_pos = float(pos.sum())
    n_neg = n - n_pos
    w = np.where(pos, n_neg / n, n_pos / n)[:, None]
    Xw = Xs * w
    CC = Xs.T @ Xw + 0.01 * np.eye(Xs.shape[1])
    return np.linalg.solve(CC, labels @ Xw)


@njit(cache=True, nogil=True)
def _gmm_split_nb(x, pos, iters=60):
    """1-D 1-vs-2 Gaussian EM initialized from `pos` boolean class labels."""
    n = x.size
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    s = 0.0
    for i in range(n):
        s += x[i]
    m_all = s / n
    v = 0.0
    for i in range(n):
        d = x[i] - m_all
        v += d * d
    sd_all = math.sqrt(v / n)
    if sd_all < 1e-6:
        sd_all = 1e-6
    inv_sd_all = 1.0 / sd_all
    norm_all = inv_sd_all * inv_sqrt_2pi
    ll1 = 0.0
    for i in range(n):
        z = (x[i] - m_all) * inv_sd_all
        p = math.exp(-0.5 * z * z) * norm_all
        if p < 1e-300:
            p = 1e-300
        ll1 += math.log(p)

    n0 = 0
    n1 = 0
    s0 = 0.0
    s1 = 0.0
    for i in range(n):
        if pos[i]:
            n0 += 1
            s0 += x[i]
        else:
            n1 += 1
            s1 += x[i]
    w0 = n0 / n
    w1 = 1.0 - w0
    mu0 = s0 / n0
    mu1 = s1 / n1
    v0 = 0.0
    v1 = 0.0
    for i in range(n):
        if pos[i]:
            d = x[i] - mu0
            v0 += d * d
        else:
            d = x[i] - mu1
            v1 += d * d
    sd0 = math.sqrt(v0 / n0)
    sd1 = math.sqrt(v1 / n1)
    if sd0 < 1e-3:
        sd0 = 1e-3
    if sd1 < 1e-3:
        sd1 = 1e-3

    for _ in range(iters):
        inv0 = 1.0 / sd0
        inv1 = 1.0 / sd1
        c0 = w0 * inv0
        c1 = w1 * inv1
        old_mu0 = mu0
        old_mu1 = mu1
        nk0 = 0.0
        nk1 = 0.0
        dm0 = 0.0
        dm1 = 0.0
        dq0 = 0.0
        dq1 = 0.0
        for i in range(n):
            xi = x[i]
            d0 = xi - old_mu0
            d1 = xi - old_mu1
            z0 = d0 * inv0
            z1 = d1 * inv1
            p0 = c0 * math.exp(-0.5 * z0 * z0) + 1e-300
            p1 = c1 * math.exp(-0.5 * z1 * z1) + 1e-300
            inv_ps = 1.0 / (p0 + p1)
            r0 = p0 * inv_ps
            r1 = p1 * inv_ps
            nk0 += r0
            nk1 += r1
            dm0 += r0 * d0
            dm1 += r1 * d1
            dq0 += r0 * d0 * d0
            dq1 += r1 * d1 * d1
        w0 = nk0 / n
        w1 = nk1 / n
        shift0 = dm0 / nk0
        shift1 = dm1 / nk1
        mu0 = old_mu0 + shift0
        mu1 = old_mu1 + shift1
        var0 = dq0 / nk0 - shift0 * shift0
        var1 = dq1 / nk1 - shift1 * shift1
        if var0 < 1e-6:
            var0 = 1e-6
        if var1 < 1e-6:
            var1 = 1e-6
        sd0 = math.sqrt(var0)
        sd1 = math.sqrt(var1)

    inv0 = 1.0 / sd0
    inv1 = 1.0 / sd1
    c0 = w0 * inv0 * inv_sqrt_2pi
    c1 = w1 * inv1 * inv_sqrt_2pi
    ll2 = 0.0
    for i in range(n):
        xi = x[i]
        z0 = (xi - mu0) * inv0
        z1 = (xi - mu1) * inv1
        p = c0 * math.exp(-0.5 * z0 * z0) + c1 * math.exp(-0.5 * z1 * z1)
        if p < 1e-300:
            p = 1e-300
        ll2 += math.log(p)
    min_sd = sd0 if sd0 < sd1 else sd1
    if min_sd < 1e-6:
        min_sd = 1e-6
    sep = abs(mu0 - mu1) / min_sd
    min_w = w0 if w0 < w1 else w1
    return 2.0 * (ll2 - ll1) - 3.0 * math.log(n), min_w * n, sep


def _gmm_split(x, labels, iters=60):
    """Return `(dBIC, n_minor, sep)` for 1 vs 2 Gaussians on 1-D projection `x`."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    pos = np.ascontiguousarray(np.asarray(labels) > 0, dtype=np.bool_)
    n = x.size
    n_pos = int(pos.sum())
    if n == 0 or n_pos == 0 or n_pos == n:
        return -np.inf, 0.0, 0.0
    dbic, n_minor, sep = _gmm_split_nb(x, pos, int(iters))
    return float(dbic), float(n_minor), float(sep)


def _size_aware_split(xproj, labels):
    """Do two components of at least `_SPLIT_MIN_MINOR` spikes explain `xproj`?"""
    dbic, n_minor, sep = _gmm_split(xproj, labels)
    return bool(dbic > 0 and n_minor >= _SPLIT_MIN_MINOR and sep >= _SPLIT_MIN_SEP)


def heldout_projection(Xs, labels):
    """Stratified 2-fold out-of-sample ridge discriminant projection."""
    pos = labels > 0
    neg = labels < 0
    if min(pos.sum(), neg.sum()) < _HELDOUT_MIN_CLASS:
        return Xs @ _ridge_direction(Xs, labels)
    fold = np.zeros(labels.size, dtype=bool)
    for m in (pos, neg):
        fold[np.flatnonzero(m)[1::2]] = True
    xproj = np.empty(labels.size)
    for f in (fold, ~fold):
        xproj[f] = Xs[f] @ _ridge_direction(Xs[~f], labels[~f])
    return xproj


def separable(Xs, labels):
    """Held-out test: are the two labelled groups two distinct populations?"""
    if labels.size < 2 * _SPLIT_MIN_MINOR:
        return None
    return _size_aware_split(heldout_projection(Xs, labels), labels)


def check_split(Xd, kk, xtree, iclust, my_clus, member_tables=None):
    """Split score for tree node `kk` (`>= 0.6` means split)."""
    if member_tables is not None:
        ixy = member_tables[int(xtree[kk, 2])][iclust]
    else:
        ixy = labels_in(iclust, my_clus[xtree[kk, 2]])
    if not np.any(ixy):
        return np.zeros(0, dtype=np.float64), 0.0

    iclu = iclust[ixy]
    if member_tables is not None:
        side = member_tables[int(xtree[kk, 0])][iclu]
    else:
        side = labels_in(iclu, my_clus[xtree[kk, 0]])
    labels = (2 * side - 1).astype(np.float64)

    Xs = np.array(Xd[ixy], dtype=np.float64)
    Xs[:, -1] = 1
    pos = labels > 0
    neg = labels < 0
    if not np.any(pos) or not np.any(neg):
        return np.zeros(Xs.shape[0], dtype=np.float64), 0.0

    xproj = heldout_projection(Xs, labels)
    if xproj.size >= 2 * _SPLIT_MIN_MINOR:
        return xproj, 1.0 if _size_aware_split(xproj, labels) else 0.0
    return xproj, bimod_score(xproj)


def _parent_edge_lists(xtree):
    """Map parent node id (`xtree[:, 2]`) to edge indices into `xtree`."""
    n_edges = int(xtree.shape[0])
    if n_edges == 0:
        return []
    max_node = int(xtree[:, 2].max())
    buckets = [[] for _ in range(max_node + 1)]
    for i in range(n_edges):
        buckets[int(xtree[i, 2])].append(i)
    return buckets


def clean_tree(valid_merge, xtree, inode, parent_edges=None):
    stack = [int(inode)]
    while stack:
        node = stack.pop()
        if parent_edges is not None:
            if node < 0 or node >= len(parent_edges):
                continue
            for i in parent_edges[node]:
                valid_merge[i] = 0
                stack.append(int(xtree[i, 0]))
                stack.append(int(xtree[i, 1]))
        else:
            ix = (xtree[:, 2] == node).nonzero()[0]
            if ix.size == 0:
                continue
            valid_merge[ix] = 0
            for i in ix:
                stack.append(int(xtree[i, 0]))
                stack.append(int(xtree[i, 1]))


def bimod_score(xproj):
    """Smoothed histogram valley score of a small-sample 1-D projection."""
    xbin, _ = np.histogram(xproj, _BIMOD_EDGES)
    xbin = gaussian_filter1d(xbin.astype('float32'), 4)
    imin = np.argmin(xbin[175:225])
    xmin = np.min(xbin[175:225])
    xm1 = np.max(xbin[:imin + 175])
    xm2 = np.max(xbin[imin + 175:])
    if xm1 <= 0 or xm2 <= 0:
        return 0.0
    return float(1 - np.maximum(xmin / xm1, xmin / xm2))


SPLIT_CCG_THRESHOLD = 0.25
REFRAC_VETO = True
REFRAC_VETO_RATIO = 0.35
REFRAC_VETO_ALPHA = 0.01
REFRAC_VETO_DUP = 0.00025


def _impossible(obs, exp, ratio=REFRAC_VETO_RATIO, alpha=REFRAC_VETO_ALPHA):
    if exp <= 0:
        return False
    return obs >= ratio * exp and poisson.sf(obs - 1, exp) < alpha


def _rvi(st, refrac=0.0015, dup=0.0):
    st = np.asarray(st)
    if st.size < 50:
        return int(st.size), 0, 0.0
    st = np.sort(st)
    if dup > 0:
        st = st[np.concatenate(([True], np.diff(st) >= dup))]
    n = int(st.size)
    if n < 50:
        return n, 0, 0.0
    T = float(st[-1] - st[0])
    if T <= 0:
        return n, 0, 0.0
    obs = int(np.count_nonzero(np.diff(st) < refrac))
    return n, obs, (n - 1) * (n / T) * refrac


def check_CCG(st1, st2=None, nbins=500, tbin=1 / 1000, assume_sorted=False,
              split_ccg_threshold=SPLIT_CCG_THRESHOLD, pair_count=False,
              info=None):
    cross = use_pair_count(st2 is not None, pair_count)
    if st2 is None:
        st2 = st1
    st1 = np.asarray(st1)
    st2 = np.asarray(st2)
    if st1.size == 0 or st2.size == 0:
        return False, False
    K, T = compute_CCG(st1, st2, nbins=nbins, tbin=tbin, assume_sorted=assume_sorted)
    if T == 0:
        return False, False
    R12, Q12, Q00 = CCG_metrics(st1, st2, K, T, nbins=nbins, tbin=tbin, cross=cross)
    is_refractory = R12 < 0.1 and (Q12 < 0.2 or Q00 < 0.25)
    cross_refractory = R12 < split_ccg_threshold and (Q12 < 0.05 or Q00 < 0.25)
    if info is not None:
        info['R12'], info['Q12'], info['Q00'] = R12, Q12, Q00
        info['n1'], info['n2'] = int(st1.size), int(st2.size)
    return is_refractory, cross_refractory


def refractoriness(st1, st2, assume_sorted=False,
                   split_ccg_threshold=SPLIT_CCG_THRESHOLD, info=None):
    is_refractory = check_CCG(
        st1, st2, assume_sorted=assume_sorted,
        split_ccg_threshold=split_ccg_threshold, info=info
    )[1]
    return 1 if is_refractory else 0


_AMP_GATE_DPRIME = 2.0


def _amp_dprime(a, b):
    return abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2 + 1e-12)


def split(Xd, xtree, tstat, iclust, my_clus, verbose=False, meta=None,
          meta_sorted=True, split_ccg_threshold=SPLIT_CCG_THRESHOLD,
          refrac_veto=REFRAC_VETO, refrac_veto_ratio=REFRAC_VETO_RATIO,
          refrac_veto_alpha=REFRAC_VETO_ALPHA,
          refrac_veto_dup=REFRAC_VETO_DUP):
    xtree = np.array(xtree)
    iclust = np.asarray(iclust)

    nc = xtree.shape[0] + 1
    valid_merge = np.ones((nc - 1,), 'bool')

    n_labels = 0
    for members in my_clus:
        if members:
            n_labels = max(n_labels, int(max(members)) + 1)
    if iclust.size:
        n_labels = max(n_labels, int(iclust.max()) + 1)
    member_tables = _member_bool_tables(my_clus, max(n_labels, 1))
    parent_edges = _parent_edge_lists(xtree)

    amp_gate = not os.environ.get('KILOSORT_NO_AMP_GATE')
    nrm = None

    for kk in range(nc - 2, -1, -1):
        if not valid_merge[kk]:
            continue

        ix1 = ix2 = None
        ccg_info = {}
        if tstat[kk, 0] < 0.2:
            criterion = -1
        else:
            criterion = 0
            left = int(xtree[kk, 0])
            right = int(xtree[kk, 1])
            ix1 = member_tables[left][iclust]
            ix2 = member_tables[right][iclust]

            if meta is not None:
                criterion = refractoriness(
                    meta[ix1], meta[ix2], assume_sorted=meta_sorted,
                    split_ccg_threshold=split_ccg_threshold, info=ccg_info
                )
                if (criterion == 1 and amp_gate
                        and not ccg_info.get('Q12', np.nan) < 0.05):
                    if nrm is None:
                        nrm = np.linalg.norm(np.asarray(Xd)[:, :-1], axis=1)
                    if not _amp_dprime(nrm[ix1], nrm[ix2]) < _AMP_GATE_DPRIME:
                        criterion = 0

            if criterion == 0:
                _, score = check_split(
                    Xd, kk, xtree, iclust, my_clus, member_tables=member_tables
                )
                criterion = 2 * (score < 0.6) - 1

        if (refrac_veto and criterion == 1 and meta is not None
                and ix1 is not None):
            _, _uo, _ue = _rvi(meta[ix1 | ix2], dup=refrac_veto_dup)
            if _impossible(_uo, _ue, refrac_veto_ratio, refrac_veto_alpha):
                criterion = -1

        if criterion == 0:
            criterion = tstat[kk, -1] > 0.15

        if criterion == 1:
            valid_merge[kk] = 0
            clean_tree(valid_merge, xtree, xtree[kk, 0], parent_edges)
            clean_tree(valid_merge, xtree, xtree[kk, 1], parent_edges)

    return xtree[valid_merge], tstat[valid_merge]


def new_clusters(iclust, my_clus, xtree, tstat):
    if len(xtree) == 0:
        return np.zeros_like(np.asarray(iclust))

    nc = xtree.max() + 1
    isleaf = np.zeros(2 * nc - 1)
    isleaf[xtree[:, 0]] = 1
    isleaf[xtree[:, 1]] = 1
    isleaf[xtree[:, 2]] = 0

    ind = np.nonzero(isleaf)[0]
    iclust_arr = np.asarray(iclust)
    if ind.size == 0:
        return iclust_arr.copy()

    max_label = -1
    for leaf in ind:
        members = my_clus[leaf]
        if members:
            m = max(members)
            if m > max_label:
                max_label = m
    if max_label < 0:
        return iclust_arr.copy()

    remap = np.full(max_label + 1, -1, dtype=np.int64)
    max_node = int(max(ind.max(), xtree.max()))
    node_remap = np.arange(max_node + 1, dtype=np.int64)
    for j, leaf in enumerate(ind):
        leaf = int(leaf)
        for orig in my_clus[leaf]:
            remap[orig] = j
        node_remap[leaf] = j

    xtree[:, 0] = node_remap[xtree[:, 0]]
    xtree[:, 1] = node_remap[xtree[:, 1]]

    iclust1 = iclust_arr.copy()
    known = (iclust_arr >= 0) & (iclust_arr <= max_label)
    if np.any(known):
        mapped = remap[iclust_arr[known]]
        take = mapped >= 0
        idx = np.flatnonzero(known)
        iclust1[idx[take]] = mapped[take]
    return iclust1
