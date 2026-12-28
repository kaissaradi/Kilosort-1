"""Unsupervised impure-cluster re-splitter.

Why
---
Kilosort4's graph clustering (`clustering_qr.run`) operates on a fixed-size
random subsample (`Xsub`) per spatial centre after unit-norm feature
normalisation, and `swarmsplitter` only tests splits across boundaries that
Leiden leaves already proposed. When a small neuron (e.g. ~80-150 spikes in a
50,000-spike centre, <1 expected node in `Xsub`) or a neighbouring amplitude-
distinct neuron lands inside one Leiden leaf, no boundary exists for the tree
to test and two distinct neurons survive as one impure unit.

Rule
----
For each unit `u` (recursively up to `MAX_DEPTH = 2`), align its `tF` features
onto the *intersection* of channels covered by every major peel template in
`u` (no zero-padding across mismatched channel sets, so multi-template units
on drifting probes are never split at template boundaries). Project onto the
top 4 PCs of the aligned unnormalised features, fit a 2-component Gaussian
mixture, and accept the binary split `(A, B)` only when ALL safety guards and
at least one positive separation rule hold:

  Safety guards (never over-split one clean neuron):
    1. Both halves have at least `MIN_MINOR` spikes.
    2. Temporal overlap: 10-bin time histograms of A and B have cosine
       similarity >= `MIN_TIME_COS` (rejects slow drift changeovers).
    3. Held-out 2-fold ridge projection (`swarmsplitter._size_aware_split`)
       passes BIC + size + separation.
    4. No cross-refractory dip: vetoed if `exp >= DIP_VETO_MIN_EXP` and
       `obs <= DIP_RATIO * exp` and `Poisson(X <= obs | exp) <= DIP_VETO_P`.

  Positive split rules (at least one must hold):
    * Rule 1 (distinct waveform): held-out d' >= `RULE1_DP` and lag-aligned
      waveform cosine (reconstructed via `wPCA`, |lag| <= `MAX_LAG`) <
      `RULE1_MAX_COS` (same 0.85 threshold as `same_neuron.EI_COS`).
    * Rule 2 (refractory-proven mixture): held-out d' >= `RULE2_DP` and
      `exp >= same_neuron.MIN_EXP` and `obs > RULE2_MIN_RATIO * exp` (the two
      halves fire into each other's refractory period).

Runs immediately before `same_neuron.find_merges`, so any split whose true
full-array whitened EIs match (`EI_COS >= 0.85`) is automatically checked and
re-merged by `same_neuron`.

Check-only switch: `KILOSORT_NO_RESPLIT=1` skips this step.
"""
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.stats import poisson
from sklearn.mixture import GaussianMixture

from kilosort import same_neuron
from kilosort.swarmsplitter import heldout_projection, _size_aware_split

logger = logging.getLogger(__name__)

MIN_CLUSTER = 60
MIN_MINOR = 25
MAX_DEPTH = 2
SUBSAMPLE_FIT = 2000
SUBSAMPLE_EVAL = 2000
SCREEN_MAX = 4000
PREDICT_CHUNK = 16384
K_PCS = 4
MAX_LAG = 4
MIN_COMMON_CHANS = 4
MIN_TEMPLATE_FRAC = 0.02
MIN_TIME_COS = 0.30
DIP_VETO_MIN_EXP = 4.0
DIP_VETO_P = 0.01
RULE1_DP = 3.0
RULE1_MAX_COS = 0.85
RULE2_DP = 2.0
RULE2_MIN_RATIO = 0.50


def disabled():
    return bool(os.environ.get('KILOSORT_NO_RESPLIT'))


def _fit_gmm2(Z, max_iter=80):
    """Deterministic 2-component full-covariance Gaussian mixture on Z (n, d)."""
    Z = np.asarray(Z, dtype=np.float64)
    try:
        gm = GaussianMixture(
            n_components=2, covariance_type='full',
            n_init=2, max_iter=max_iter, random_state=42,
        )
        gm.fit(Z)
        return gm
    except Exception:
        return None


def _predict_gmm2(Z, gm):
    """Hard cluster assignment (0/1) under fitted 2-component GMM."""
    return gm.predict(np.asarray(Z, dtype=np.float64)).astype(np.int64)


def _lag_aligned_wcos(m0_pc, m1_pc, wPCA, max_lag=MAX_LAG):
    """Max cosine similarity between reconstructed (nC, nt) waveforms over |lag|<=max_lag."""
    w0 = m0_pc @ wPCA
    w1 = m1_pc @ wPCA
    denom = float(np.linalg.norm(w0) * np.linalg.norm(w1))
    if denom <= 1e-12:
        return 1.0
    T = w0.shape[1]
    best = -1.0
    for l in range(-max_lag, max_lag + 1):
        if l >= 0:
            c = float((w0[:, l:] * w1[:, :T - l]).sum()) / denom
        else:
            c = float((w0[:, :T + l] * w1[:, -l:]).sum()) / denom
        if c > best:
            best = c
    return best


def _common_channel_plan(chs_u, iCC, nC):
    """Build channel-alignment plan purely from `chs_u` without reading `tF`.

    Returns None if fewer than MIN_COMMON_CHANS overlap across major templates,
    else (plan_dict, covered_mask). `plan_dict` is None when all spikes share
    one template channel (direct pass-through with zero scatter).
    """
    n = chs_u.size
    uc, cc = np.unique(chs_u, return_counts=True)
    if uc.size == 1:
        return None, np.ones(n, dtype=bool)
    min_cnt = max(10, int(MIN_TEMPLATE_FRAC * n))
    major = uc[cc >= min_cnt]
    if major.size == 0:
        major = uc[np.argmax(cc):np.argmax(cc) + 1]
    common = set(iCC[:, int(major[0])].tolist())
    for c_id in major[1:]:
        common.intersection_update(iCC[:, int(c_id)].tolist())
    if len(common) < min(MIN_COMMON_CHANS, nC):
        return None
    maj_ch = int(uc[np.argmax(cc)])
    target_ch = np.array([ch for ch in iCC[:, maj_ch].tolist() if ch in common], dtype=np.int64)
    k_ch = int(target_ch.size)
    ch_to_slot = np.full(int(iCC.shape[1]), -1, dtype=np.int64)
    ch_to_slot[target_ch] = np.arange(k_ch, dtype=np.int64)
    per_cid = {}
    covered = np.zeros(n, dtype=bool)
    for c_id in uc:
        cid_i = int(c_id)
        slots = ch_to_slot[iCC[:, cid_i]]
        valid = np.flatnonzero(slots >= 0)
        dst = slots[valid]
        is_cov = (valid.size == k_ch)
        per_cid[cid_i] = (valid, dst)
        if is_cov:
            covered[chs_u == c_id] = True
    return {'k_ch': k_ch, 'per_cid': per_cid}, covered


def _align_rows(Xu_sub, chs_sub, plan):
    """Align (m, nC, nPC) spike features using a precomputed `_common_channel_plan`."""
    if plan is None:
        return Xu_sub
    m, _, nPC = Xu_sub.shape
    k_ch = plan['k_ch']
    per_cid = plan['per_cid']
    Xa = np.zeros((m, k_ch, nPC), dtype=np.float32)
    for c_id in np.unique(chs_sub):
        valid, dst = per_cid[int(c_id)]
        if valid.size == 0:
            continue
        cm = (chs_sub == c_id)
        Xa[np.ix_(cm, dst, np.arange(nPC))] = Xu_sub[cm][:, valid, :]
    return Xa


def _try_split_cluster_indexed(tF_cpu, idx_u, chs_u, tu, iCC, wPCA, fs, rng):
    """Test whether one cluster should split into two without copying full `tF_cpu[idx_u]`.

    For clusters with <= SCREEN_MAX covered spikes, behaviour matches full
    materialisation. For large clusters (> SCREEN_MAX spikes), fits PCA+GMM and
    runs the held-out ridge screen on a uniform SCREEN_MAX subsample (~1.8 MB),
    rejecting ~85% of clean clusters with O(1) memory traffic; only passing
    candidates are chunk-predicted across all `n` spikes to compute exact
    full-cluster refractory counts, temporal overlap, and waveform means.
    """
    n = int(idx_u.size)
    if n < MIN_CLUSTER:
        return None, None
    nC = int(tF_cpu.shape[1])
    nPC = int(tF_cpu.shape[2])
    plan_res = _common_channel_plan(chs_u, iCC, nC)
    if plan_res is None:
        return None, None
    plan, covered = plan_res
    cov_idx = np.flatnonzero(covered)
    if cov_idx.size < MIN_CLUSTER:
        return None, None
    k_ch = nC if plan is None else plan['k_ch']

    full_in_mem = (cov_idx.size <= SCREEN_MAX and n <= SCREEN_MAX)
    if full_in_mem:
        Xu_all = np.asarray(tF_cpu[idx_u], dtype=np.float32)
        Xa_3d = _align_rows(Xu_all, chs_u, plan)
        Xa_scr = Xa_3d[cov_idx].reshape(cov_idx.size, -1)
    else:
        if cov_idx.size > SCREEN_MAX:
            scr_pos = np.sort(rng.choice(cov_idx.size, SCREEN_MAX, replace=False))
            scr_local = cov_idx[scr_pos]
        else:
            scr_local = cov_idx
        Xu_scr = np.asarray(tF_cpu[idx_u[scr_local]], dtype=np.float32)
        Xa_scr = _align_rows(Xu_scr, chs_u[scr_local], plan).reshape(scr_local.size, -1)

    m_scr = Xa_scr.shape[0]
    if m_scr > SUBSAMPLE_FIT:
        fit_sel = rng.choice(m_scr, SUBSAMPLE_FIT, replace=False)
    else:
        fit_sel = np.arange(m_scr)
    X_fit = Xa_scr[fit_sel]
    mu = X_fit.mean(0)
    Xc = X_fit - mu
    if float((Xc * Xc).sum()) <= 1e-12:
        return None, None
    # Gram eigendecomposition (d x d, d <= 150) is ~100x faster than full SVD.
    gram = (Xc.T @ Xc).astype(np.float64)
    _, evecs = np.linalg.eigh(gram)
    k_pc = min(K_PCS, evecs.shape[1])
    V = evecs[:, -k_pc:][:, ::-1].T.astype(np.float32)
    Z_fit = Xc @ V.T
    params = _fit_gmm2(Z_fit)
    if params is None:
        return None, None

    lab_scr = _predict_gmm2((Xa_scr - mu) @ V.T, params)
    n0_s = int((lab_scr == 0).sum())
    n1_s = int((lab_scr == 1).sum())
    if full_in_mem:
        if min(n0_s, n1_s) < MIN_MINOR:
            return None, None
    else:
        min_scr = max(5, int(MIN_MINOR * m_scr / cov_idx.size * 0.5))
        if min(n0_s, n1_s) < min_scr:
            return None, None

    # Held-out 2-fold ridge projection on screened covered spikes
    i0 = np.flatnonzero(lab_scr == 0)
    i1 = np.flatnonzero(lab_scr == 1)
    if i0.size > SUBSAMPLE_EVAL:
        i0 = rng.choice(i0, SUBSAMPLE_EVAL, replace=False)
    if i1.size > SUBSAMPLE_EVAL:
        i1 = rng.choice(i1, SUBSAMPLE_EVAL, replace=False)
    sel = np.concatenate([i0, i1])
    y = np.r_[-np.ones(i0.size, dtype=np.float64), np.ones(i1.size, dtype=np.float64)]
    Xs = np.empty((sel.size, Xa_scr.shape[1] + 1), dtype=np.float64)
    Xs[:, :-1] = Xa_scr[sel]
    Xs[:, -1] = 1.0
    xp = heldout_projection(Xs, y)
    if not _size_aware_split(xp, y):
        return None, None
    p0, p1 = xp[y < 0], xp[y > 0]
    dp = float(abs(p1.mean() - p0.mean()) / np.sqrt(0.5 * (p0.var() + p1.var()) + 1e-12))
    if dp < min(RULE1_DP, RULE2_DP):
        return None, None

    # Assign labels to ALL `n` spikes and compute exact full-cluster waveform means
    if full_in_mem:
        if cov_idx.size == n:
            lab = lab_scr
        else:
            lab = np.empty(n, dtype=np.int64)
            lab[cov_idx] = lab_scr
            m0_flat = Xa_scr[lab_scr == 0].mean(0)
            m1_flat = Xa_scr[lab_scr == 1].mean(0)
            uncov = np.flatnonzero(~covered)
            X_un = Xa_3d[uncov].reshape(uncov.size, -1)
            d0 = ((X_un - m0_flat) ** 2).sum(1)
            d1 = ((X_un - m1_flat) ** 2).sum(1)
            lab[uncov] = (d1 < d0).astype(np.int64)
        m0_3d = Xa_3d[cov_idx[lab_scr == 0]].mean(0)
        m1_3d = Xa_3d[cov_idx[lab_scr == 1]].mean(0)
    else:
        m0_flat = Xa_scr[lab_scr == 0].mean(0)
        m1_flat = Xa_scr[lab_scr == 1].mean(0)
        lab = np.empty(n, dtype=np.int64)
        sum0 = np.zeros((k_ch, nPC), dtype=np.float64)
        sum1 = np.zeros((k_ch, nPC), dtype=np.float64)
        cnt0 = 0
        cnt1 = 0
        for a in range(0, n, PREDICT_CHUNK):
            b = min(a + PREDICT_CHUNK, n)
            Xu_c = np.asarray(tF_cpu[idx_u[a:b]], dtype=np.float32)
            Xa_c = _align_rows(Xu_c, chs_u[a:b], plan)
            Xf_c = Xa_c.reshape(b - a, -1)
            cov_c = covered[a:b]
            if cov_c.all():
                lc = _predict_gmm2((Xf_c - mu) @ V.T, params)
                lab[a:b] = lc
                m0c = (lc == 0)
                m1c = ~m0c
                if m0c.any():
                    sum0 += Xa_c[m0c].sum(0, dtype=np.float64)
                    cnt0 += int(m0c.sum())
                if m1c.any():
                    sum1 += Xa_c[m1c].sum(0, dtype=np.float64)
                    cnt1 += int(m1c.sum())
            else:
                lc = np.empty(b - a, dtype=np.int64)
                if cov_c.any():
                    l_cov = _predict_gmm2((Xf_c[cov_c] - mu) @ V.T, params)
                    lc[cov_c] = l_cov
                    Xa_cov_c = Xa_c[cov_c]
                    m0c = (l_cov == 0)
                    m1c = ~m0c
                    if m0c.any():
                        sum0 += Xa_cov_c[m0c].sum(0, dtype=np.float64)
                        cnt0 += int(m0c.sum())
                    if m1c.any():
                        sum1 += Xa_cov_c[m1c].sum(0, dtype=np.float64)
                        cnt1 += int(m1c.sum())
                unc_c = ~cov_c
                if unc_c.any():
                    X_un = Xf_c[unc_c]
                    d0 = ((X_un - m0_flat) ** 2).sum(1)
                    d1 = ((X_un - m1_flat) ** 2).sum(1)
                    lc[unc_c] = (d1 < d0).astype(np.int64)
                lab[a:b] = lc
        if min(cnt0, cnt1) < MIN_MINOR:
            return None, None
        m0_3d = (sum0 / cnt0).astype(np.float32)
        m1_3d = (sum1 / cnt1).astype(np.float32)

    t0 = np.sort(tu[lab == 0])
    t1 = np.sort(tu[lab == 1])
    if min(t0.size, t1.size) < MIN_MINOR:
        return None, None
    # Guard 2: temporal overlap (reject slow drift changeovers)
    tmin, tmax = int(tu.min()), int(tu.max())
    if tmax > tmin:
        bins = np.linspace(tmin, tmax + 1, 11)
        h0 = np.histogram(t0, bins)[0].astype(np.float64)
        h1 = np.histogram(t1, bins)[0].astype(np.float64)
        t_cos = float((h0 @ h1) / (np.linalg.norm(h0) * np.linalg.norm(h1) + 1e-12))
        if t_cos < MIN_TIME_COS:
            return None, None
    else:
        t_cos = 1.0

    # Guard 4: refractory-dip veto (strong evidence of one refractory neuron)
    obs, exp = same_neuron.refractory_counts(t0, t1, fs)
    if (exp >= DIP_VETO_MIN_EXP
            and obs <= same_neuron.DIP_RATIO * exp
            and float(poisson.cdf(obs, exp)) <= DIP_VETO_P):
        return None, None

    # Positive rule 1 (distinct lag-aligned waveform) or rule 2 (refractory-proven mixture)
    lwcos = _lag_aligned_wcos(m0_3d, m1_3d, wPCA, max_lag=MAX_LAG)
    r1 = (dp >= RULE1_DP and lwcos < RULE1_MAX_COS)
    r2 = (dp >= RULE2_DP and exp >= same_neuron.MIN_EXP and obs > RULE2_MIN_RATIO * exp)
    if not (r1 or r2):
        return None, None

    # Keep larger half as label 0 (original unit id) and smaller as label 1 (new unit)
    if (lab == 1).sum() > (lab == 0).sum():
        lab = 1 - lab
    return lab, dict(
        rule='waveform' if r1 else 'refractory',
        n0=int((lab == 0).sum()), n1=int((lab == 1).sum()),
        dp=round(dp, 2), lwcos=round(lwcos, 3),
        obs=int(obs), exp=round(float(exp), 2), t_cos=round(t_cos, 2),
    )


def _mean_wall_row_indexed(tF_cpu, idx_h, chs_h, iCC, n_chan, n_pcs, chunk=PREDICT_CHUNK):
    """Chunked (n_chan, n_pcs) Wall row directly from tF_cpu[idx_h] (O(1) temp RAM)."""
    W = np.zeros((n_chan, n_pcs), dtype=np.float64)
    n = int(idx_h.size)
    if n == 0:
        return W.astype(np.float32)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        Xc = np.asarray(tF_cpu[idx_h[a:b]], dtype=np.float32)
        cc = chs_h[a:b]
        for c_id in np.unique(cc):
            cm = (cc == c_id)
            W[iCC[:, int(c_id)]] += Xc[cm].sum(0, dtype=np.float64)
    return (W / float(n)).astype(np.float32)


def run(ops, st, clu, tF, Wall):
    """Re-split demonstrably impure clusters before same_neuron.find_merges.

    Returns (clu_new, Wall_new, stats). Does not mutate caller's arrays in place.
    """
    if disabled():
        logger.info('impure-cluster resplit skipped (KILOSORT_NO_RESPLIT)')
        return clu, Wall, {'done': False, 'skipped': True}
    if (tF is None or Wall is None or len(st) == 0
            or 'iCC' not in ops or 'iU' not in ops or 'wPCA' not in ops or 'fs' not in ops):
        return clu, Wall, {'done': False, 'reason': 'missing_inputs'}
    st_arr = np.asarray(st)
    if st_arr.ndim != 2 or st_arr.shape[1] < 2 or tF.ndim != 3:
        return clu, Wall, {'done': False, 'reason': 'bad_shapes'}

    tic = time.time()
    iCC = ops['iCC'].detach().cpu().numpy() if hasattr(ops['iCC'], 'detach') else np.asarray(ops['iCC'])
    iU = ops['iU'].detach().cpu().numpy() if hasattr(ops['iU'], 'detach') else np.asarray(ops['iU'])
    wPCA = ops['wPCA'].detach().cpu().numpy() if hasattr(ops['wPCA'], 'detach') else np.asarray(ops['wPCA'])
    fs = float(ops['fs'])
    n_units = int(Wall.shape[0])
    n_chan, n_pcs = int(Wall.shape[1]), int(Wall.shape[2])

    st0 = st_arr[:, 0].astype(np.int64, copy=False)
    tps_all = st_arr[:, 1].astype(np.int64, copy=False)
    if tps_all.size and (int(tps_all.min()) < 0 or int(tps_all.max()) >= iU.size):
        return clu, Wall, {'done': False, 'reason': 'template_oob'}
    if int(tF.shape[1]) != int(iCC.shape[0]) or int(tF.shape[2]) != int(wPCA.shape[0]):
        return clu, Wall, {'done': False, 'reason': 'feature_dim_mismatch'}

    clu_np = np.asarray(clu, dtype=np.int64)
    # Single O(N) grouping of spikes by cluster id
    order = np.argsort(clu_np, kind='stable')
    clu_s = clu_np[order]
    uniq_u, starts = np.unique(clu_s, return_index=True)
    ends = np.r_[starts[1:], clu_s.size]

    tF_cpu = tF.detach().cpu().numpy() if hasattr(tF, 'detach') else np.asarray(tF)

    def _process_unit(args):
        u, s, e = args
        idx_u = order[s:e]
        chs_root = iU[tps_all[idx_u]]
        tu_root = st0[idx_u]
        rng_u = np.random.default_rng(42 + u)
        local_clu = np.zeros(idx_u.size, dtype=np.int64)
        queue = [(0, np.arange(idx_u.size, dtype=np.int64), 0)]
        local_splits = []
        next_local = 1
        while queue:
            cur_lid, loc, depth = queue.pop(0)
            if depth >= MAX_DEPTH or loc.size < MIN_CLUSTER:
                continue
            lab, info = _try_split_cluster_indexed(
                tF_cpu, idx_u[loc], chs_root[loc], tu_root[loc], iCC, wPCA, fs, rng_u)
            if lab is None:
                continue
            loc0 = loc[lab == 0]
            loc1 = loc[lab == 1]
            new_lid = next_local
            next_local += 1
            local_clu[loc1] = new_lid
            info['local_parent'] = cur_lid
            info['local_child'] = new_lid
            local_splits.append(info)
            queue.append((cur_lid, loc0, depth + 1))
            queue.append((new_lid, loc1, depth + 1))
        if not local_splits:
            return None
        w_rows = {}
        for lid in range(next_local):
            sm = (local_clu == lid)
            w_rows[lid] = _mean_wall_row_indexed(
                tF_cpu, idx_u[sm], chs_root[sm], iCC, n_chan, n_pcs)
        return u, idx_u, local_clu, local_splits, w_rows

    work = [(int(u), int(s), int(e)) for u, s, e in zip(uniq_u, starts, ends)
            if 0 <= int(u) < n_units and (int(e) - int(s)) >= MIN_CLUSTER]

    workers = min(8, os.cpu_count() or 1, max(1, len(work)))
    if workers > 1 and len(work) >= 16:
        try:
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=1):
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    results = list(ex.map(_process_unit, work))
        except ImportError:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_process_unit, work))
    else:
        results = [_process_unit(item) for item in work]

    splits = []
    new_clu = None
    wall_updates = {}
    wall_appends = []
    next_id = n_units
    for res in results:
        if res is None:
            continue
        u, idx_u, local_clu, local_splits, w_rows = res
        if new_clu is None:
            new_clu = clu_np.copy()
        lid_to_uid = {0: u}
        for lid in range(1, len(w_rows)):
            lid_to_uid[lid] = next_id
            next_id += 1
        for lid, uid in lid_to_uid.items():
            if lid > 0:
                new_clu[idx_u[local_clu == lid]] = uid
            if uid < n_units:
                wall_updates[uid] = w_rows[lid]
            else:
                wall_appends.append((uid, w_rows[lid]))
        for info in local_splits:
            rec = dict(info)
            rec['parent'] = lid_to_uid[rec.pop('local_parent')]
            rec['new_unit'] = lid_to_uid[rec.pop('local_child')]
            splits.append(rec)

    elapsed = time.time() - tic
    if not splits:
        logger.info(f'impure-cluster resplit: 0 splits across {n_units} units ({elapsed:.2f}s)')
        return clu, Wall, {'done': True, 'n_splits': 0, 'runtime': elapsed}

    wall_appends.sort(key=lambda x: x[0])
    W_new = Wall.clone()
    dev, dt = W_new.device, W_new.dtype
    for sid, w_row in wall_updates.items():
        W_new[sid] = torch.as_tensor(w_row, device=dev, dtype=dt)
    if wall_appends:
        extra = torch.as_tensor(np.stack([w for _, w in wall_appends], 0), device=dev, dtype=dt)
        W_new = torch.cat([W_new, extra], dim=0)

    rules = {}
    for sp in splits:
        rules[sp['rule']] = rules.get(sp['rule'], 0) + 1
    stats = dict(
        done=True, n_units_before=n_units, n_units_after=int(W_new.shape[0]),
        n_splits=len(splits), rules=rules, runtime=elapsed, splits=splits,
    )
    ops['resplit'] = stats
    logger.info(f'impure-cluster resplit: {len(splits)} splits {rules}; '
                f'{n_units} -> {int(W_new.shape[0])} units ({elapsed:.2f}s)')
    return new_clu.astype(np.asarray(clu).dtype), W_new, stats


DISTANT_MIN_CLUSTER = 200
DISTANT_MIN_EXP = 15.0
DISTANT_MIN_RVI = 0.25
DISTANT_RVI_P = 1e-3
DISTANT_MIN_UM = 90.0
DISTANT_MIN_PITCHES = 3.0
DISTANT_TOP_CHANS = 16
DISTANT_MIN_VAR_RATIO = 2.0
DISTANT_FIT_BATCHES = 150
DISTANT_FIT_SPIKES = 600
DISTANT_MIN_DP = 3.0
DISTANT_DRIFT_DP_MAX = 1.25
DISTANT_CROSS_MIN_EXP = 5.0
DISTANT_CROSS_MIN_RATIO = 0.50
DISTANT_CLEAN_RVI_MAX = 0.20


def _drift_dp(t0, t1, ops):
    """Standardized drift difference (d') between two spike trains when dshift exists."""
    dshift = ops.get('dshift')
    if dshift is None:
        return 0.0
    ds = np.asarray(dshift, dtype=np.float64)
    if ds.ndim == 2:
        ds = ds.mean(axis=1)
    if ds.size < 2 or float(np.std(ds)) < 1e-6:
        return 0.0
    bs = float(ops.get('batch_size', 60000))
    b0 = np.clip((t0 // bs).astype(np.int64), 0, ds.size - 1)
    b1 = np.clip((t1 // bs).astype(np.int64), 0, ds.size - 1)
    v0, v1 = ds[b0], ds[b1]
    denom = float(np.sqrt(0.5 * (v0.var() + v1.var()) + 1e-12))
    return float(abs(v1.mean() - v0.mean()) / denom)


def _own_rvi(t_sorted, fs):
    """Undirected own-ACG refractory violation ratio and (obs_u, exp_u)."""
    if t_sorted.size < 2:
        return 0.0, 0, 0.0
    obs, exp = same_neuron.refractory_counts(t_sorted, t_sorted, fs)
    obs_u, exp_u = obs // 2, exp / 2.0
    return (obs_u / exp_u if exp_u > 1e-9 else 0.0), int(obs_u), float(exp_u)


def _iter_bfile_batches(bfile, ops, batch_ids):
    """Yield (b, X) over `batch_ids` using async prefetch when `bfile` supports it."""
    if not len(batch_ids):
        return
    if getattr(bfile, '_iter_batches_supports_ids', False):
        yield from zip(batch_ids, bfile.iter_batches(ops, batch_ids=batch_ids))
    else:
        for b in batch_ids:
            yield int(b), bfile.padded_batch_to_torch(int(b), ops)


def run_distant(ops, bfile, st, clu, tF, Wall, device, E=None):
    """YASS-inspired distant/axonal EI-channel resplit for proven high-RVI units.

    Only inspects units whose own-ACG refractory rate already proves a multi-unit
    mixture (typically 1-4% of units), leaving clean single units completely untouched.
    When precomputed global whitened EIs `E` are provided (reused from `same_neuron`),
    units with zero significant EI energy beyond `r_far` are skipped without reading
    raw clips, keeping overhead minimal on 1D probes.

    Check-only switch: `KILOSORT_NO_DISTANT_RESPLIT=1` skips this step.
    """
    if disabled() or os.environ.get('KILOSORT_NO_DISTANT_RESPLIT'):
        logger.info('distant-channel resplit skipped')
        return clu, Wall, {'done': False, 'skipped': True}
    if (bfile is None or tF is None or Wall is None or len(st) == 0
            or 'iCC' not in ops or 'iU' not in ops or 'wPCA' not in ops
            or 'fs' not in ops or 'probe' not in ops):
        return clu, Wall, {'done': False, 'reason': 'missing_inputs'}
    if not hasattr(bfile, 'padded_batch_to_torch'):
        return clu, Wall, {'done': False, 'reason': 'no_bfile_reader'}

    tic = time.time()
    from kilosort import ei_peel
    fs = float(ops['fs'])
    nt = int(ops['nt'])
    n_units = int(Wall.shape[0])
    n_chan, n_pcs = int(Wall.shape[1]), int(Wall.shape[2])
    if n_chan < DISTANT_TOP_CHANS * 2:
        return clu, Wall, {'done': True, 'n_splits': 0, 'reason': 'few_channels'}

    xy = np.stack([np.asarray(ops['probe']['xc']), np.asarray(ops['probe']['yc'])], 1).astype(np.float64)
    if xy.shape[0] != n_chan:
        return clu, Wall, {'done': False, 'reason': 'probe_mismatch'}
    pitch = same_neuron._pitch(xy)
    r_far = max(DISTANT_MIN_PITCHES * pitch, DISTANT_MIN_UM)

    st_arr = np.asarray(st)
    st0 = st_arr[:, 0].astype(np.int64, copy=False)
    tps_all = st_arr[:, 1].astype(np.int64, copy=False)
    clu_np = np.asarray(clu, dtype=np.int64)
    iCC = ops['iCC'].detach().cpu().numpy() if hasattr(ops['iCC'], 'detach') else np.asarray(ops['iCC'])
    iU = ops['iU'].detach().cpu().numpy() if hasattr(ops['iU'], 'detach') else np.asarray(ops['iU'])
    wPCA = ops['wPCA'].detach().cpu().numpy() if hasattr(ops['wPCA'], 'detach') else np.asarray(ops['wPCA'])
    wPCA_T = torch.as_tensor(wPCA.T.copy(), dtype=torch.float32, device=device)
    tw = torch.arange(-(nt // 2), nt // 2 + 1, device=device)

    order = np.argsort(clu_np, kind='stable')
    clu_s = clu_np[order]
    uniq_u, starts = np.unique(clu_s, return_index=True)
    ends = np.r_[starts[1:], clu_s.size]

    # Step 1: Identify proven high-RVI impure units (strictly skips clean units)
    Wall_e = (Wall.detach().cpu().float().pow(2).sum(2).numpy()
              if torch.is_tensor(Wall) else (np.asarray(Wall, dtype=np.float32) ** 2).sum(2))
    E_ch_e = None
    if E is not None and E.shape[0] == n_units and E.shape[1] == n_chan:
        E_ch_e = E.detach().cpu().float().pow(2).sum(2).numpy()
    cands = []
    n_high_rvi = 0
    for u, s, e in zip(uniq_u, starts, ends):
        u_i = int(u)
        n_u = int(e - s)
        if u_i < 0 or u_i >= n_units or n_u < DISTANT_MIN_CLUSTER:
            continue
        idx_u = order[s:e]
        tu = np.sort(st0[idx_u])
        rvi, obs_u, exp_u = _own_rvi(tu, fs)
        if (exp_u >= DISTANT_MIN_EXP
                and obs_u > DISTANT_MIN_RVI * exp_u
                and float(poisson.sf(obs_u - 1, 0.15 * exp_u)) <= DISTANT_RVI_P):
            n_high_rvi += 1
            mc = int(np.argmax(Wall_e[u_i]))
            far_ch = np.flatnonzero(np.hypot(*(xy - xy[mc]).T) > r_far)
            if far_ch.size < DISTANT_TOP_CHANS:
                continue
            # EI pre-screen: skip units with zero significant global EI energy beyond r_far
            if E_ch_e is not None and not (E_ch_e[u_i, far_ch] > 0.0).any():
                continue
            cands.append((u_i, idx_u, rvi, mc, far_ch))

    if not cands:
        elapsed = time.time() - tic
        logger.info(f'distant-channel resplit: 0/{n_high_rvi} high-RVI units have distant EI energy ({elapsed:.2f}s)')
        return clu, Wall, {'done': True, 'n_high_rvi': n_high_rvi, 'n_candidates': 0, 'n_splits': 0, 'runtime': elapsed}

    # Step 2: One async-prefetched pass over <= DISTANT_FIT_BATCHES uniform batches
    ib_all, xy1_all = ei_peel._batch_positions(ops, bfile, st_arr, 'peel')
    NTpad = int(bfile.NT) + 2 * int(bfile.nt)
    n_batches = int(bfile.n_batches)
    in_fit = np.zeros(n_batches, dtype=bool)
    in_fit[np.linspace(0, n_batches - 1, min(DISTANT_FIT_BATCHES, n_batches), dtype=int)] = True

    by_b_fit = {}
    for u_i, idx_u, _, _, _ in cands:
        ib_u = ib_all[idx_u]
        xy_u = xy1_all[idx_u]
        ok = in_fit[ib_u] & (xy_u - nt // 2 >= 0) & (xy_u + nt // 2 < NTpad)
        sel = idx_u[ok]
        if sel.size < 2 * MIN_MINOR:
            continue
        if sel.size > DISTANT_FIT_SPIKES:
            sel = sel[np.linspace(0, sel.size - 1, DISTANT_FIT_SPIKES, dtype=int)]
        for row in sel:
            by_b_fit.setdefault(int(ib_all[row]), []).append((u_i, int(xy1_all[row]), int(st0[row])))

    fit_feats = {u_i: [] for u_i, *_ in cands}
    fit_times = {u_i: [] for u_i, *_ in cands}
    fit_b_ids = np.array(sorted(by_b_fit), dtype=np.int64)
    for b, X in _iter_bfile_batches(bfile, ops, fit_b_ids):
        items = by_b_fit[int(b)]
        pos = torch.tensor([x[1] for x in items], dtype=torch.int64, device=device)
        clips = X[:, pos[:, None] + tw]  # (n_chan, M, nt)
        proj = torch.einsum('cmt,tp->mcp', clips, wPCA_T).cpu().numpy().astype(np.float32)
        for k, (u_i, _, t_abs) in enumerate(items):
            fit_feats[u_i].append(proj[k])
            fit_times[u_i].append(t_abs)

    # Step 3: Screen candidates on distant-channel variance, 2-GMM, held-out ridge, time & drift
    models = {}
    for u_i, idx_u, rvi_orig, mc, far_ch in cands:
        if len(fit_feats[u_i]) < 2 * MIN_MINOR:
            continue
        F = np.stack(fit_feats[u_i], axis=0)  # (M, n_chan, n_pcs)
        ts_fit = np.asarray(fit_times[u_i], dtype=np.int64)
        F_far = F[:, far_ch, :]
        ch_var = F_far.var(axis=0).sum(axis=1)
        med_v = float(np.median(ch_var))
        top_idx = np.argsort(ch_var)[-DISTANT_TOP_CHANS:]
        var_ratio = float(ch_var[top_idx[-1]] / (med_v + 1e-9))
        if var_ratio < DISTANT_MIN_VAR_RATIO:
            continue
        ch_sel = far_ch[top_idx]
        X_far = F[:, ch_sel, :].reshape(len(F), -1)
        mu = X_far.mean(0)
        Xc = X_far - mu
        if float((Xc * Xc).sum()) <= 1e-12:
            continue
        _, evecs = np.linalg.eigh((Xc.T @ Xc).astype(np.float64))
        k_pc = min(K_PCS, evecs.shape[1])
        V = evecs[:, -k_pc:][:, ::-1].T.astype(np.float32)
        gm = _fit_gmm2(Xc @ V.T)
        if gm is None:
            continue
        lab = _predict_gmm2(Xc @ V.T, gm)
        n0, n1 = int((lab == 0).sum()), int((lab == 1).sum())
        if min(n0, n1) < MIN_MINOR:
            continue
        y = np.where(lab == 0, -1.0, 1.0)
        Xs = np.column_stack([X_far.astype(np.float64), np.ones(len(X_far))])
        xp = heldout_projection(Xs, y)
        if not _size_aware_split(xp, y):
            continue
        p0, p1 = xp[y < 0], xp[y > 0]
        dp = float(abs(p1.mean() - p0.mean()) / np.sqrt(0.5 * (p0.var() + p1.var()) + 1e-12))
        if dp < DISTANT_MIN_DP:
            continue
        t0_f, t1_f = np.sort(ts_fit[lab == 0]), np.sort(ts_fit[lab == 1])
        tmin, tmax = int(ts_fit.min()), int(ts_fit.max())
        if tmax > tmin:
            bins = np.linspace(tmin, tmax + 1, 11)
            h0 = np.histogram(t0_f, bins)[0].astype(np.float64)
            h1 = np.histogram(t1_f, bins)[0].astype(np.float64)
            tcos = float((h0 @ h1) / (np.linalg.norm(h0) * np.linalg.norm(h1) + 1e-12))
            if tcos < MIN_TIME_COS:
                continue
        if _drift_dp(t0_f, t1_f, ops) > DISTANT_DRIFT_DP_MAX:
            continue
        models[u_i] = dict(idx_u=idx_u, rvi_orig=rvi_orig, ch_sel=ch_sel,
                           mu=mu, V=V, gm=gm, dp=dp, var_ratio=var_ratio)

    if not models:
        elapsed = time.time() - tic
        logger.info(f'distant-channel resplit: 0 splits from {len(cands)} high-RVI candidates ({elapsed:.2f}s)')
        return clu, Wall, {'done': True, 'n_candidates': len(cands), 'n_splits': 0, 'runtime': elapsed}

    # Step 4: Full-recording classification for passing models (only their 16 channels!)
    by_b_all = {}
    full_lab = {}
    for u_i, md in models.items():
        idx_u = md['idx_u']
        full_lab[u_i] = np.full(idx_u.size, -1, dtype=np.int64)
        ok = (xy1_all[idx_u] - nt // 2 >= 0) & (xy1_all[idx_u] + nt // 2 < NTpad)
        for loc_k in np.flatnonzero(ok):
            row = int(idx_u[loc_k])
            by_b_all.setdefault(int(ib_all[row]), []).append((u_i, int(loc_k), int(xy1_all[row])))

    pred_b_ids = np.array(sorted(by_b_all), dtype=np.int64)
    # All candidate spikes of a batch go through one gather and one PCA projection
    # on the GPU, with one copy back; each model then predicts once.
    m_ids = list(models)
    m_pos = {u_i: k for k, u_i in enumerate(m_ids)}
    ch_all = torch.as_tensor(np.stack([models[u]['ch_sel'] for u in m_ids]),
                             dtype=torch.int64, device=device)
    Z_full = {u: np.empty((full_lab[u].size, models[u]['V'].shape[0]), np.float32) for u in m_ids}
    got = {u: np.zeros(full_lab[u].size, dtype=bool) for u in m_ids}
    for b, X in _iter_bfile_batches(bfile, ops, pred_b_ids):
        pts = by_b_all[int(b)]
        k_np = np.array([m_pos[u_i] for u_i, _, _ in pts], dtype=np.int64)
        loc_np = np.array([lk for _, lk, _ in pts], dtype=np.int64)
        k_t = torch.as_tensor(k_np, device=device)
        pos = torch.tensor([p for _, _, p in pts], dtype=torch.int64, device=device)
        feats = []
        for a0 in range(0, len(pts), 4096):
            sl = slice(a0, a0 + 4096)
            clips = X[ch_all[k_t[sl]][:, :, None], pos[sl][:, None, None] + tw[None, None, :]]
            feats.append(clips @ wPCA_T)
        Xf = torch.cat(feats).cpu().numpy().reshape(len(pts), -1)
        for k in np.unique(k_np):
            u_i, sel = m_ids[k], k_np == k
            md = models[u_i]
            Z_full[u_i][loc_np[sel]] = (Xf[sel] - md['mu']) @ md['V'].T
            got[u_i][loc_np[sel]] = True
    for u_i in m_ids:
        if got[u_i].any():
            full_lab[u_i][got[u_i]] = _predict_gmm2(Z_full[u_i][got[u_i]], models[u_i]['gm'])

    # Step 5: Exact biological verification gate on full-recording trains
    tF_cpu = tF.detach().cpu().numpy() if hasattr(tF, 'detach') else np.asarray(tF)
    new_clu = None
    wall_updates = {}
    wall_appends = []
    splits = []
    next_id = n_units

    for u_i in sorted(models.keys()):
        md = models[u_i]
        idx_u = md['idx_u']
        lab = full_lab[u_i]
        # Assign any rare batch-edge spikes to the majority half
        maj = 0 if (lab == 0).sum() >= (lab == 1).sum() else 1
        lab[lab < 0] = maj
        if (lab == 1).sum() > (lab == 0).sum():
            lab = 1 - lab
        n0, n1 = int((lab == 0).sum()), int((lab == 1).sum())
        if min(n0, n1) < MIN_MINOR:
            continue
        tu = st0[idx_u]
        t0 = np.sort(tu[lab == 0])
        t1 = np.sort(tu[lab == 1])
        tmin, tmax = int(tu.min()), int(tu.max())
        if tmax > tmin:
            bins = np.linspace(tmin, tmax + 1, 11)
            h0 = np.histogram(t0, bins)[0].astype(np.float64)
            h1 = np.histogram(t1, bins)[0].astype(np.float64)
            tcos = float((h0 @ h1) / (np.linalg.norm(h0) * np.linalg.norm(h1) + 1e-12))
            if tcos < MIN_TIME_COS:
                continue
        else:
            tcos = 1.0
        if _drift_dp(t0, t1, ops) > DISTANT_DRIFT_DP_MAX:
            continue
        obs_c, exp_c = same_neuron.refractory_counts(t0, t1, fs)
        if exp_c < DISTANT_CROSS_MIN_EXP or obs_c <= DISTANT_CROSS_MIN_RATIO * exp_c:
            continue
        rvi0, _, _ = _own_rvi(t0, fs)
        rvi1, _, _ = _own_rvi(t1, fs)
        best_rvi = min(rvi0, rvi1)
        if best_rvi >= DISTANT_CLEAN_RVI_MAX or best_rvi >= 0.5 * md['rvi_orig']:
            continue

        if new_clu is None:
            new_clu = clu_np.copy()
        uid_new = next_id
        next_id += 1
        new_clu[idx_u[lab == 1]] = uid_new
        chs_u = iU[tps_all[idx_u]]
        wall_updates[u_i] = _mean_wall_row_indexed(tF_cpu, idx_u[lab == 0], chs_u[lab == 0], iCC, n_chan, n_pcs)
        wall_appends.append((uid_new, _mean_wall_row_indexed(tF_cpu, idx_u[lab == 1], chs_u[lab == 1], iCC, n_chan, n_pcs)))
        splits.append(dict(
            parent=u_i, new_unit=uid_new, n0=n0, n1=n1,
            rvi_orig=round(float(md['rvi_orig']), 3),
            rvi0=round(float(rvi0), 3), rvi1=round(float(rvi1), 3),
            cross_obs=int(obs_c), cross_exp=round(float(exp_c), 1),
            dp=round(float(md['dp']), 2), var_ratio=round(float(md['var_ratio']), 1),
            t_cos=round(float(tcos), 2),
        ))

    elapsed = time.time() - tic
    if not splits:
        logger.info(f'distant-channel resplit: 0 verified splits from {len(cands)} high-RVI candidates ({elapsed:.2f}s)')
        return clu, Wall, {'done': True, 'n_candidates': len(cands), 'n_splits': 0, 'runtime': elapsed}

    wall_appends.sort(key=lambda x: x[0])
    W_new = Wall.clone()
    dev_w, dt_w = W_new.device, W_new.dtype
    for sid, w_row in wall_updates.items():
        W_new[sid] = torch.as_tensor(w_row, device=dev_w, dtype=dt_w)
    extra = torch.as_tensor(np.stack([w for _, w in wall_appends], 0), device=dev_w, dtype=dt_w)
    W_new = torch.cat([W_new, extra], dim=0)

    stats = dict(
        done=True, n_candidates=len(cands), n_units_before=n_units,
        n_units_after=int(W_new.shape[0]), n_splits=len(splits),
        runtime=elapsed, splits=splits,
    )
    ops['distant_resplit'] = stats
    logger.info(f'distant-channel resplit: {len(splits)} splits from {len(cands)} high-RVI units; '
                f'{n_units} -> {int(W_new.shape[0])} units ({elapsed:.2f}s)')
    return new_clu.astype(np.asarray(clu).dtype), W_new, stats
