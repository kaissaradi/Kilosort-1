"""Unsupervised impure-cluster re-splitter using disjoint sample-split inference."""
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.stats import poisson
from sklearn.mixture import GaussianMixture

from kilosort import same_neuron
from kilosort.swarmsplitter import _gmm_split, _ridge_direction, _SPLIT_MIN_SEP

logger = logging.getLogger(__name__)

MIN_CLUSTER = 60
MIN_MINOR = 25
MAX_DEPTH = 2
SUBSAMPLE_FIT = 2000
SUBSAMPLE_EVAL = 2000
SCREEN_MAX = 4000
PREDICT_CHUNK = 16384
K_PCS = 4
RIDGE_PCS = 16
MAX_LAG = 4
MIN_COMMON_CHANS = 4
MIN_TEMPLATE_FRAC = 0.02
MIN_TIME_COS = 0.30
DRIFT_DP_MAX = 1.25
DIP_VETO_MIN_EXP = 4.0
DIP_VETO_P = 0.01
RULE1_DP = 3.0
RULE1_MAX_COS = 0.85
RULE2_DP = 2.0
RULE2_MIN_RATIO = 0.50
RULE2_REFRAC_ALPHA = 0.005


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
        c = float((w0[:, l:] * w1[:, :T - l]).sum() if l >= 0 else (w0[:, :T + l] * w1[:, -l:]).sum()) / denom
        if c > best:
            best = c
    return best


def _common_channel_plan(chs_u, iCC, nC):
    """Build channel-alignment plan purely from `chs_u` without reading `tF`."""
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
        per_cid[cid_i] = (valid, dst)
        if valid.size == k_ch:
            covered[chs_u == c_id] = True
    return {'k_ch': k_ch, 'per_cid': per_cid}, covered


def _align_rows(Xu_sub, chs_sub, plan):
    """Align (m, nC, nPC) spike features using a precomputed `_common_channel_plan`."""
    if plan is None:
        return Xu_sub
    m, _, nPC = Xu_sub.shape
    Xa = np.zeros((m, plan['k_ch'], nPC), dtype=np.float32)
    per_cid = plan['per_cid']
    for c_id in np.unique(chs_sub):
        valid, dst = per_cid[int(c_id)]
        if valid.size == 0:
            continue
        cm = (chs_sub == c_id)
        Xa[np.ix_(cm, dst, np.arange(nPC))] = Xu_sub[cm][:, valid, :]
    return Xa


def _assign_uncovered(Xa_un, chs_un, plan, m0_3d, m1_3d):
    """Assign uncovered spikes using Euclidean distance on their observed slots only."""
    out = np.zeros(len(Xa_un), dtype=np.int64)
    per_cid = plan['per_cid']
    for c_id in np.unique(chs_un):
        _, dst = per_cid[int(c_id)]
        cm = (chs_un == c_id)
        if dst.size == 0:
            continue
        sub = Xa_un[cm][:, dst, :]
        d0 = ((sub - m0_3d[dst]) ** 2).sum((1, 2))
        d1 = ((sub - m1_3d[dst]) ** 2).sum((1, 2))
        out[cm] = (d1 < d0).astype(np.int64)
    return out


def _time_hist_cos(t0, t1, tmin, tmax, n_bins):
    bins = np.linspace(tmin, tmax + 1, n_bins + 1)
    h0 = np.histogram(t0, bins)[0].astype(np.float64)
    h1 = np.histogram(t1, bins)[0].astype(np.float64)
    return float((h0 @ h1) / (np.linalg.norm(h0) * np.linalg.norm(h1) + 1e-12))


def _try_split_cluster_indexed(tF_cpu, idx_u, chs_u, tu, dshift_u, iCC, wPCA, fs, rng):
    """Test whether one cluster is a genuine two-neuron mixture on strictly disjoint folds."""
    n = int(idx_u.size)
    if n < MIN_CLUSTER:
        return None, None
    nC, nPC = int(tF_cpu.shape[1]), int(tF_cpu.shape[2])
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
            scr_local = cov_idx[np.sort(rng.choice(cov_idx.size, SCREEN_MAX, replace=False))]
        else:
            scr_local = cov_idx
        Xu_scr = np.asarray(tF_cpu[idx_u[scr_local]], dtype=np.float32)
        Xa_scr = _align_rows(Xu_scr, chs_u[scr_local], plan).reshape(scr_local.size, -1)

    # Symmetric 2-fold strictly out-of-sample evaluation:
    # Fit PCA + 2-GMM + low-D ridge discriminant (top RIDGE_PCS PCs) on fold a,
    # score fold b strictly out-of-sample, and vice versa. Every spike's
    # projection is unseen by its own model (zero post-selection bias on
    # unimodal Gaussians), while keeping full N power and avoiding high-D
    # (e.g. 192-D) ridge overfitting on small minorities.
    n_scr = Xa_scr.shape[0]
    xp_oof = np.empty(n_scr, dtype=np.float64)
    y_oof = np.empty(n_scr, dtype=np.float64)
    ref_diff = None
    for fold in (0, 1):
        fa_all = Xa_scr[fold::2]
        fb = Xa_scr[1 - fold::2]
        if fa_all.shape[0] > SUBSAMPLE_FIT:
            fa = fa_all[np.sort(rng.choice(fa_all.shape[0], SUBSAMPLE_FIT, replace=False))]
        else:
            fa = fa_all
        mu_f = fa.mean(0)
        Xc_f = fa - mu_f
        if float((Xc_f * Xc_f).sum()) <= 1e-12:
            return None, None
        _, evecs_f = np.linalg.eigh((Xc_f.T @ Xc_f).astype(np.float64))
        k_pc = min(K_PCS, evecs_f.shape[1])
        k_rg = min(RIDGE_PCS, evecs_f.shape[1])
        V_gmm = evecs_f[:, -k_pc:][:, ::-1].T.astype(np.float32)
        V_rg = evecs_f[:, -k_rg:][:, ::-1].T.astype(np.float32)
        gm_f = _fit_gmm2(Xc_f @ V_gmm.T)
        if gm_f is None:
            return None, None
        lab_a = _predict_gmm2(Xc_f @ V_gmm.T, gm_f)
        if min(int((lab_a == 0).sum()), int((lab_a == 1).sum())) < 8:
            return None, None
        y_a = np.where(lab_a == 1, 1.0, -1.0)
        Za = (Xc_f @ V_rg.T).astype(np.float64)
        Zb = ((fb - mu_f) @ V_rg.T).astype(np.float64)
        w_f = _ridge_direction(np.c_[Za, np.ones(Za.shape[0], dtype=np.float64)], y_a)
        mean_diff = fa[lab_a == 1].mean(0) - fa[lab_a == 0].mean(0)
        if ref_diff is None:
            ref_diff = mean_diff
            sgn = 1.0
        else:
            sgn = 1.0 if float(mean_diff @ ref_diff) >= 0.0 else -1.0
        xp_oof[1 - fold::2] = sgn * (np.c_[Zb, np.ones(Zb.shape[0], dtype=np.float64)] @ w_f)
        lab_b = _predict_gmm2((fb - mu_f) @ V_gmm.T, gm_f)
        y_oof[1 - fold::2] = sgn * np.where(lab_b == 1, 1.0, -1.0)

    n0_e, n1_e = int((y_oof < 0).sum()), int((y_oof > 0).sum())
    min_eval = max(12, int(MIN_MINOR * n_scr / max(cov_idx.size, 1) * 0.7))
    if min(n0_e, n1_e) < min_eval:
        return None, None
    dbic, n_minor_gmm, sep_gmm = _gmm_split(xp_oof, y_oof)
    if not (dbic > 0.0 and n_minor_gmm >= min_eval and sep_gmm >= _SPLIT_MIN_SEP):
        return None, None

    p0, p1 = xp_oof[y_oof < 0], xp_oof[y_oof > 0]
    dp = float(abs(p1.mean() - p0.mean()) / np.sqrt(0.5 * (p0.var() + p1.var()) + 1e-12))
    if dp < min(RULE1_DP, RULE2_DP):
        return None, None

    # Refit PCA + 2-GMM on the full screening sample for maximum assignment precision
    if n_scr > SUBSAMPLE_FIT:
        X_final = Xa_scr[np.sort(rng.choice(n_scr, SUBSAMPLE_FIT, replace=False))]
    else:
        X_final = Xa_scr
    mu = X_final.mean(0)
    Xc = X_final - mu
    if float((Xc * Xc).sum()) <= 1e-12:
        return None, None
    _, evecs = np.linalg.eigh((Xc.T @ Xc).astype(np.float64))
    k_pc = min(K_PCS, evecs.shape[1])
    V = evecs[:, -k_pc:][:, ::-1].T.astype(np.float32)
    gm = _fit_gmm2(Xc @ V.T)
    if gm is None:
        return None, None

    # Predict labels across all `n` spikes and compute exact full-cluster waveform means
    if full_in_mem:
        lab_cov = _predict_gmm2((Xa_scr - mu) @ V.T, gm)
        if min(int((lab_cov == 0).sum()), int((lab_cov == 1).sum())) < MIN_MINOR:
            return None, None
        m0_3d = Xa_3d[cov_idx[lab_cov == 0]].mean(0)
        m1_3d = Xa_3d[cov_idx[lab_cov == 1]].mean(0)
        if cov_idx.size == n:
            lab = lab_cov
        else:
            lab = np.empty(n, dtype=np.int64)
            lab[cov_idx] = lab_cov
            uncov = np.flatnonzero(~covered)
            lab[uncov] = _assign_uncovered(Xa_3d[uncov], chs_u[uncov], plan, m0_3d, m1_3d)
    else:
        lab = np.empty(n, dtype=np.int64)
        sum0 = np.zeros((k_ch, nPC), dtype=np.float64)
        sum1 = np.zeros((k_ch, nPC), dtype=np.float64)
        cnt0 = cnt1 = 0
        uncov_chunks = []
        for a in range(0, n, PREDICT_CHUNK):
            b = min(a + PREDICT_CHUNK, n)
            Xu_c = np.asarray(tF_cpu[idx_u[a:b]], dtype=np.float32)
            Xa_c = _align_rows(Xu_c, chs_u[a:b], plan)
            cov_c = covered[a:b]
            if cov_c.any():
                Xa_cov = Xa_c[cov_c]
                l_cov = _predict_gmm2((Xa_cov.reshape(len(Xa_cov), -1) - mu) @ V.T, gm)
                m0c = (l_cov == 0)
                if m0c.any():
                    sum0 += Xa_cov[m0c].sum(0, dtype=np.float64)
                    cnt0 += int(m0c.sum())
                if (~m0c).any():
                    sum1 += Xa_cov[~m0c].sum(0, dtype=np.float64)
                    cnt1 += int((~m0c).sum())
                if cov_c.all():
                    lab[a:b] = l_cov
                else:
                    lc = np.zeros(b - a, dtype=np.int64)
                    lc[cov_c] = l_cov
                    lab[a:b] = lc
                    unc = np.flatnonzero(~cov_c)
                    uncov_chunks.append((a + unc, Xa_c[unc], chs_u[a:b][unc]))
            else:
                unc = np.arange(b - a)
                uncov_chunks.append((a + unc, Xa_c, chs_u[a:b]))
        if min(cnt0, cnt1) < MIN_MINOR:
            return None, None
        m0_3d = (sum0 / cnt0).astype(np.float32)
        m1_3d = (sum1 / cnt1).astype(np.float32)
        for idx_un, Xa_un, ch_un in uncov_chunks:
            lab[idx_un] = _assign_uncovered(Xa_un, ch_un, plan, m0_3d, m1_3d)

    t0 = np.sort(tu[lab == 0])
    t1 = np.sort(tu[lab == 1])
    if min(t0.size, t1.size) < MIN_MINOR:
        return None, None

    # Temporal overlap guards (both coarse 10-bin and 20s fine-bin for periodic drift)
    tmin, tmax = int(tu.min()), int(tu.max())
    if tmax > tmin:
        t_cos = _time_hist_cos(t0, t1, tmin, tmax, 10)
        if t_cos < MIN_TIME_COS:
            return None, None
        dur_s = (tmax - tmin) / max(fs, 1.0)
        if dur_s >= 200.0:
            n_fine = min(80, max(12, int(dur_s / 20.0)))
            if _time_hist_cos(t0, t1, tmin, tmax, n_fine) < 0.25:
                return None, None
    else:
        t_cos = 1.0

    # Cross-refractory dip veto
    obs, exp = same_neuron.refractory_counts(t0, t1, fs)
    if (exp >= DIP_VETO_MIN_EXP
            and obs <= same_neuron.DIP_RATIO * exp
            and float(poisson.cdf(obs, exp)) <= DIP_VETO_P):
        return None, None

    # Positive split rules:
    # Rule 1: distinct lag-aligned waveform (and not a probe-drift epoch split)
    # Rule 2: statistically significant cross-refractory violation above the 0.25x null
    lwcos = _lag_aligned_wcos(m0_3d, m1_3d, wPCA, max_lag=MAX_LAG)
    r2 = (dp >= RULE2_DP and exp >= DIP_VETO_MIN_EXP
          and obs > RULE2_MIN_RATIO * exp
          and float(poisson.sf(obs - 1, same_neuron.DIP_RATIO * exp)) <= RULE2_REFRAC_ALPHA)
    r1 = (dp >= RULE1_DP and lwcos < RULE1_MAX_COS)
    if r1 and not r2 and dshift_u is not None and float(dshift_u.std()) >= 2.0:
        ds0, ds1 = dshift_u[lab == 0], dshift_u[lab == 1]
        dp_drift = abs(float(ds1.mean() - ds0.mean())) / np.sqrt(0.5 * (float(ds0.var()) + float(ds1.var())) + 1e-12)
        if dp_drift >= DRIFT_DP_MAX:
            r1 = False
    if not (r1 or r2):
        return None, None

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


def _spike_drift_trace(ops, st0):
    """1-D batch drift trace (um) per spike if probe drift (`dshift`) is present, else None."""
    dshift = ops.get('dshift')
    if dshift is None:
        return None
    ds = dshift.detach().cpu().numpy() if hasattr(dshift, 'detach') else np.asarray(dshift, dtype=np.float64)
    if ds.size == 0:
        return None
    ds_1d = ds.mean(axis=1) if ds.ndim > 1 else ds.ravel()
    if float(np.std(ds_1d)) < 2.0:
        return None
    bs = int(ops.get('batch_size') or ops.get('settings', {}).get('batch_size', 60000))
    ib = np.clip(st0 // max(bs, 1), 0, ds_1d.size - 1)
    return ds_1d[ib]


def run(ops, st, clu, tF, Wall):
    """Re-split demonstrably impure clusters before same_neuron.find_merges."""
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

    dshift_all = _spike_drift_trace(ops, st0)
    clu_np = np.asarray(clu, dtype=np.int64)
    order = np.argsort(clu_np, kind='stable')
    clu_s = clu_np[order]
    uniq_u, starts = np.unique(clu_s, return_index=True)
    ends = np.r_[starts[1:], clu_s.size]
    tF_cpu = tF.detach().cpu().numpy() if hasattr(tF, 'detach') else np.asarray(tF)

    def _process_unit(args):
        u, s, e = args
        idx_u = order[s:e]
        # Ensure ascending timestamp order inside each unit so 0::2 / 1::2 interleaves time
        if idx_u.size > 1 and np.any(np.diff(st0[idx_u]) < 0):
            idx_u = idx_u[np.argsort(st0[idx_u], kind='stable')]
        chs_root = iU[tps_all[idx_u]]
        tu_root = st0[idx_u]
        ds_root = dshift_all[idx_u] if dshift_all is not None else None
        rng_u = np.random.default_rng(42 + u)
        local_clu = np.zeros(idx_u.size, dtype=np.int64)
        queue = [(0, np.arange(idx_u.size, dtype=np.int64), 0)]
        local_splits = []
        next_local = 1
        while queue:
            cur_lid, loc, depth = queue.pop(0)
            if depth >= MAX_DEPTH or loc.size < MIN_CLUSTER:
                continue
            ds_loc = ds_root[loc] if ds_root is not None else None
            lab, info = _try_split_cluster_indexed(
                tF_cpu, idx_u[loc], chs_root[loc], tu_root[loc], ds_loc, iCC, wPCA, fs, rng_u)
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
        w_rows = {
            lid: _mean_wall_row_indexed(tF_cpu, idx_u[local_clu == lid], chs_root[local_clu == lid], iCC, n_chan, n_pcs)
            for lid in range(next_local)
        }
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
