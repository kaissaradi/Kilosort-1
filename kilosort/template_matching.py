import contextlib
import logging
import os

import numpy as np
import torch
from torch.nn.functional import conv1d, max_pool1d
from tqdm import tqdm

from kilosort import CCG, fused_conv, fused_peel, fused_peel_cond, fused_peel_max, fused_peel_store, graph_peel
from kilosort.utils import (
    get_spike_buffer_capacity,
    grow_spike_buffer_capacity,
    group_indices_by_label,
    log_performance,
    permute_rows_inplace,
)

logger = logging.getLogger(__name__)


def prepare_extract(xc, yc, U, nC, position_limit, device=torch.device('cuda')):
    """Identify nearest channels and spatial PC features for each template."""
    ds = (xc - xc[:, np.newaxis]) ** 2 + (yc - yc[:, np.newaxis]) ** 2
    n_src = ds.shape[0]
    nC = int(min(nC, n_src))
    if nC >= n_src:
        iCC = np.argsort(ds, 0)
    else:
        part = np.argpartition(ds, nC - 1, axis=0)[:nC]
        ds_part = np.take_along_axis(ds, part, axis=0)
        order = np.argsort(ds_part, axis=0)
        iCC = np.take_along_axis(part, order, axis=0)
    iCC_mask = np.take_along_axis(ds, iCC, axis=0) < position_limit ** 2
    iCC = torch.from_numpy(iCC).to(device)
    iCC_mask = torch.from_numpy(iCC_mask).to(device)
    Unorm = (U ** 2).sum(1)
    if not torch.isfinite(Unorm).all():
        Unorm = torch.nan_to_num(Unorm, nan=0.0, posinf=0.0, neginf=0.0)
    iU = torch.argmax(Unorm, -1)
    Ucc = U[torch.arange(U.shape[0]), :, iCC[:, iU]]
    return iCC, iCC_mask, iU, Ucc


def extract(ops, bfile, U, device=torch.device('cuda'), progress_bar=None,
            spike_capacity_hint=None):
    """Extract spikes across all batches via iterative template matching (peeling)."""
    nC = ops['settings']['nearest_chans']
    position_limit = ops['settings']['position_limit']
    iCC, iCC_mask, iU, Ucc = prepare_extract(
        ops['xc'], ops['yc'], U, nC, position_limit, device=device
    )
    ops['iCC'] = iCC
    ops['iCC_mask'] = iCC_mask
    ops['iU'] = iU
    nt = ops['nt']

    tiwave = torch.arange(-(nt // 2), nt // 2 + 1, device=device)
    wPCA_T = ops['wPCA'].T.contiguous()
    ctc, match_cache = prepare_matching(ops, U, return_cache=True)

    spike_capacity = get_spike_buffer_capacity(bfile.n_batches)
    if spike_capacity_hint is not None:
        spike_capacity = max(spike_capacity, int(spike_capacity_hint))
    st = np.empty((spike_capacity, 3), 'float64')
    tF = torch.empty((spike_capacity, nC, ops['settings']['n_pcs']))
    k = 0
    prog = tqdm(
        np.arange(bfile.n_batches, dtype=np.int64),
        miniters=200 if progress_bar else None,
        mininterval=60 if progress_bar else None,
    )
    batches = bfile.iter_batches(ops)

    n_batches = int(bfile.n_batches)
    side = None
    if (device.type == 'cuda' and torch.cuda.is_available()
            and not os.environ.get('KILOSORT_NO_SIDE_PROJECTION')):
        side = torch.cuda.Stream(device=device)
        main = torch.cuda.Stream(device=device, priority=-1)
        caller_stream = torch.cuda.current_stream(device)
        main.wait_stream(caller_stream)
        side.wait_stream(caller_stream)
        stream_ctx = torch.cuda.stream(main)
    else:
        stream_ctx = contextlib.nullcontext()

    def _prepare():
        if side is None:
            return next(batches), None, None
        with torch.cuda.stream(side):
            Xn = next(batches)
            Bn = matching_projection(Xn, match_cache, nt)
        ev = torch.cuda.Event()
        ev.record(side)
        return Xn, Bn, ev

    nxt = _prepare() if n_batches > 0 else None
    ibatch = -1
    if match_cache is not None:
        match_cache['n_max_peels'] = 0
    stream_ctx.__enter__()
    try:
        for ibatch in prog:
            if ibatch % 100 == 0:
                log_performance(logger, 'debug', f'Batch {ibatch}')

            X, Bpre, ev = nxt
            nxt = None
            if ev is not None:
                main.wait_event(ev)
                X.record_stream(main)
                Bpre.record_stream(main)
            if ibatch + 1 < n_batches:
                nxt = _prepare()

            stt, amps, th_amps, Xres = run_matching(
                ops, X, U, ctc, device=device, unit_cache=match_cache, B=Bpre
            )
            Bpre = None
            nsp = len(stt)
            if nsp == 0:
                if progress_bar is not None:
                    progress_bar.emit(int((ibatch + 1) / bfile.n_batches * 100))
                continue

            xfeat = Xres[iCC[:, iU[stt[:, 1:2]]], stt[:, :1] + tiwave] @ wPCA_T
            xfeat += amps * Ucc[:, stt[:, 1]]

            t_shift = ibatch * bfile.batch_downsampling * ops['batch_size']
            t_lo = -nt - nt // 2 + ops['nt0min'] + t_shift
            t_hi = t_lo + Xres.shape[-1] - 1
            if t_lo >= 0 and t_hi < bfile.n_samples:
                outside = None
            else:
                t_abs = stt[:, 0] - nt - nt // 2 + ops['nt0min'] + t_shift
                outside = (t_abs < 0) | (t_abs >= bfile.n_samples)
            if outside is not None and bool(outside.any()):
                stt = stt[~outside, :]
                xfeat = xfeat[:, ~outside, :]
                amps = amps[~outside, :]
                th_amps = th_amps[~outside, :]
                nsp = len(stt)
                if nsp == 0:
                    if progress_bar is not None:
                        progress_bar.emit(int((ibatch + 1) / bfile.n_batches * 100))
                    continue

            if k + nsp > st.shape[0]:
                new_cap = grow_spike_buffer_capacity(
                    st.shape[0], k, nsp, ibatch, n_batches)
                st2 = np.empty((new_cap, st.shape[1]), dtype=st.dtype)
                st2[:k] = st[:k]
                st = st2
                tF2 = torch.empty((new_cap,) + tF.shape[1:], dtype=tF.dtype)
                tF2[:k] = tF[:k]
                tF = tF2

            col0 = (stt[:, 0].double() - nt) + t_shift - nt // 2 + ops['nt0min']
            col1 = stt[:, 1].double()
            col2 = th_amps.squeeze(-1).double()
            st[k:k + nsp] = torch.stack((col0, col1, col2), dim=1).cpu().numpy()
            tF[k:k + nsp] = xfeat.transpose(0, 1).cpu()
            k += nsp

            if progress_bar is not None:
                progress_bar.emit(int((ibatch + 1) / bfile.n_batches * 100))
    except Exception:
        logger.exception(f'Error in template_matching.extract on batch {ibatch}')
        raise
    finally:
        stream_ctx.__exit__(None, None, None)
        if side is not None:
            caller_stream.wait_stream(main)
            caller_stream.wait_stream(side)

    if ibatch >= 0:
        log_performance(logger, 'debug', f'Batch {ibatch}')
    if (match_cache or {}).get('graph_peel'):
        logger.info(f"graph peel: {match_cache.get('n_graph_ties', 0)} of {n_batches} "
                    'batches redone by the loop for tied peaks')
    ops['n_batches_max_peels'] = int((match_cache or {}).get('n_max_peels', 0))

    isort = np.argsort(st[:k, 0])
    st = st[:k][isort]
    tF = permute_rows_inplace(tF[:k], isort)
    return st, tF, ops


def align_U(U, ops, device=torch.device('cuda')):
    U = U.to(device)
    if not torch.isfinite(U).all():
        U = torch.nan_to_num(U, nan=0.0, posinf=0.0, neginf=0.0)
    Uex = torch.einsum('xyz, zt -> xty', U, ops['wPCA'])
    X = Uex.reshape(-1, ops['Nchan']).T
    X = conv1d(X.unsqueeze(1), ops['wTEMP'].unsqueeze(1), padding=ops['nt'] // 2)
    Xmax = torch.maximum(X.amax((0, 1)), -X.amin((0, 1))).reshape(-1, ops['nt'])
    del X
    imax = torch.argmax(Xmax, 1)

    Unew = Uex.clone()
    for j in torch.unique(imax).tolist():
        j = int(j)
        ix = imax == j
        Unew[ix] = torch.roll(Unew[ix], ops['nt'] // 2 - j, -2)
    Unew = torch.einsum('xty, zt -> xzy', Unew, ops['wPCA'])
    return Unew, imax


def postprocess_templates(Wall, ops, clu, st, tF, device=torch.device('cuda')):
    Wall2, _ = align_U(Wall, ops, device=device)
    Wall3, _, _, _, _ = merging_function(
        ops, Wall2.transpose(1, 2), clu, st, tF,
        0.9, 'mu', check_dt=False, device=device
    )
    return Wall3.transpose(1, 2).to(device)


def prepare_matching(ops, U, return_cache=False):
    """Build scaled cross-template filter bank (and optional unit_cache)."""
    nt = ops['nt']
    W = ops['wPCA'].contiguous()
    WtW = conv1d(W.reshape(-1, 1, nt), W.reshape(-1, 1, nt), padding=nt)
    WtW = torch.flip(WtW, [2])

    if not torch.isfinite(U).all():
        U = torch.nan_to_num(U, nan=0.0, posinf=0.0, neginf=0.0)
    M, K, L = U.shape
    T = WtW.shape[-1]
    ctc = torch.empty((M, M, T), device=U.device, dtype=U.dtype)
    Ut = U.reshape(M * K, L)
    WtW_f = WtW.reshape(K * K, T)
    chunk = 256
    for i0 in range(0, M, chunk):
        i1 = min(i0 + chunk, M)
        g = (U[i0:i1].reshape(-1, L) @ Ut.T).view(i1 - i0, K, M, K)
        g = g.permute(0, 2, 1, 3).reshape(-1, K * K)
        ctc[i0:i1] = (g @ WtW_f).view(i1 - i0, M, T)

    nm = (U ** 2).sum(-1).sum(-1)
    s = nm.clamp_min(1e-30).rsqrt()
    ctc.mul_(s.view(-1, 1, 1))

    if not return_cache:
        return ctc

    Us = U * s.view(-1, 1, 1)
    U_time = torch.einsum('ijk, jl -> ikl', U, W)
    device = U.device
    trange = torch.arange(-nt, nt + 1, device=device)
    tiwave = torch.arange(-(nt // 2), nt // 2 + 1, device=device)
    return ctc, {
        's': s, 'Us': Us, 'U_time': U_time, 'W': W,
        'trange': trange, 'tiwave': tiwave,
    }


def matching_projection(X, unit_cache, nt):
    """Initial template projection B (n_units, NT) for one batch X."""
    W = unit_cache['W']
    if W.shape[-1] == nt:
        B = fused_conv.conv1d_same(X, W)
    else:
        B = conv1d(X.unsqueeze(1), W.unsqueeze(1), padding=nt // 2)
    return torch.einsum('ijk, kjl -> il', unit_cache.get('Us'), B)


def run_matching(ops, X, U, ctc, device=torch.device('cuda'), unit_cache=None,
                 B=None):
    """Iterative greedy pursuit (peeling) + pairwise correlated-template refit."""
    Th = ops['Th_learned']
    nt = ops['nt']
    max_peels = ops['max_peels']
    if unit_cache is None:
        _, unit_cache = prepare_matching(ops, U, return_cache=True)
    s = unit_cache['s']
    U_time = unit_cache['U_time']
    trange = unit_cache.get('trange')
    tiwave = unit_cache.get('tiwave')
    if trange is None or tiwave is None:
        trange = torch.arange(-nt, nt + 1, device=device)
        tiwave = torch.arange(-(nt // 2), nt // 2 + 1, device=device)
        unit_cache['trange'] = trange
        unit_cache['tiwave'] = tiwave

    if B is None:
        B = matching_projection(X, unit_cache, nt)

    out = graph_peel.run(unit_cache, X, B, ctc, nt, Th, max_peels)
    if out is not None and graph_peel.trusted(unit_cache):
        st, amps, th_amps, Xres, B, capped = out
        k = len(st)
        if capped:
            unit_cache['n_max_peels'] = unit_cache.get('n_max_peels', 0) + 1
        if k > 0 and not os.environ.get('KILOSORT_NO_PAIR_REFIT'):
            st, amps, th_amps, k = _pair_refit(
                Xres, B, st, amps, th_amps, k, ctc, s, U_time, unit_cache,
                tiwave, trange, nt, Th * Th
            )
        return st[:k], amps[:k], th_amps[:k], Xres

    NT = int(X.shape[-1])
    peel_cap = min(100000, max(2048, NT // 8))
    st = torch.zeros((peel_cap, 2), dtype=torch.int64, device=device)
    amps = torch.zeros((peel_cap, 1), dtype=torch.float, device=device)
    th_amps = torch.zeros((peel_cap, 1), dtype=torch.float, device=device)
    k = 0

    Xres = X
    Th2 = Th * Th
    ctc_p = ctc.permute(1, 0, 2)
    colmax = fused_peel_max.start(B, ctc_p)

    for _ in range(max_peels):
        if colmax is not None:
            Cfmax, imax = colmax.get(B)
        else:
            Cfmax, imax = torch.max(B, 0)
        cmax, cnd = fused_peel_cond.peak_condition(Cfmax, nt, Th2)
        xs = torch.nonzero(cnd)
        if len(xs) == 0:
            break

        iX = xs[:, :1]
        nsp = len(iX)
        need = k + nsp
        if need > st.shape[0]:
            new_cap = max(need, st.shape[0] * 2)
            extra = new_cap - st.shape[0]
            st = torch.cat((st, st.new_zeros((extra, 2))), 0)
            amps = torch.cat((amps, amps.new_zeros((extra, 1))), 0)
            th_amps = torch.cat((th_amps, th_amps.new_zeros((extra, 1))), 0)

        iY = fused_peel_store.store_spikes(
            st, amps, th_amps, k, iX, imax, B, s, cmax
        )
        amp = amps[k:k + nsp]
        k += nsp

        only_live = fused_peel.peel_subtract(
            Xres, B, iX, iY, amp, U_time, ctc, ctc_p, tiwave, trange, nt, 2
        )
        if colmax is not None:
            colmax.update(B, iX, iY, only_live, nt)
    else:
        unit_cache['n_max_peels'] = unit_cache.get('n_max_peels', 0) + 1

    if out is not None:
        graph_peel.check(unit_cache, out, (st[:k], amps[:k], th_amps[:k], Xres, B))

    if k > 0 and not os.environ.get('KILOSORT_NO_PAIR_REFIT'):
        st, amps, th_amps, k = _pair_refit(
            Xres, B, st, amps, th_amps, k, ctc, s, U_time, unit_cache,
            tiwave, trange, nt, Th2
        )

    return st[:k], amps[:k], th_amps[:k], Xres


PAIR_C_MIN = 0.3
PAIR_C_MAX = 0.9
PAIR_NEAR = 16


def _pair_cache(ctc, s, chunk=64):
    """Packed table of top correlated (template j, lag) entries per template."""
    n = ctc.shape[0]
    K = min(PAIR_NEAR, max(n - 1, 1))
    near = torch.zeros((n, K), dtype=torch.int64, device=ctc.device)
    cn = torch.zeros((n, K, ctc.shape[2]), dtype=ctc.dtype, device=ctc.device)
    ar = torch.arange(n, device=ctc.device)
    for a in range(0, n, chunk):
        ys = ar[a:a + chunk]
        cc = ctc[:, ys, :] * s[ys].view(1, -1, 1)
        peak = cc.amax(2)
        peak[ys, ar[:len(ys)]] = 0
        peak = torch.where((peak >= PAIR_C_MIN) & (peak <= PAIR_C_MAX),
                           peak, torch.zeros_like(peak))
        top, idx = torch.topk(peak, K, dim=0)
        c_sel = cc[idx, ar[:len(ys)].view(1, -1), :]
        c_sel = torch.where((c_sel >= PAIR_C_MIN) & (top > 0).unsqueeze(-1),
                            c_sel, torch.zeros_like(c_sel))
        near[ys] = idx.T
        cn[ys] = c_sel.transpose(0, 1)
    n_lag = ctc.shape[2]
    flat = cn.reshape(n, K * n_lag)
    used = flat > 0
    P = max(int(used.sum(1).max()), 1)
    pos = torch.argsort((~used).to(torch.uint8), dim=1, stable=True)[:, :P]
    return {
        'pair_j': near.gather(1, pos // n_lag),
        'pair_lag': pos % n_lag - n_lag // 2,
        'pair_c': flat.gather(1, pos),
    }


def _disjoint_groups(times, width):
    """Split spike rows into groups whose members are >= `width` samples apart."""
    t = times.cpu().numpy()
    order = np.argsort(t, kind='stable')
    last, groups = [], []
    for i in order:
        for g in range(len(groups)):
            if t[i] - last[g] >= width:
                groups[g].append(i)
                last[g] = t[i]
                break
        else:
            groups.append([i])
            last.append(t[i])
    return [torch.as_tensor(g, dtype=torch.int64, device=times.device) for g in groups]


def _pair_refit(Xres, B, st, amps, th_amps, k, ctc, s, U_time, unit_cache,
                tiwave, trange, nt, Th2):
    if 'pair_j' not in unit_cache:
        unit_cache.update(_pair_cache(ctc, s))
    ent_j, ent_lag, ent_c = (
        unit_cache['pair_j'], unit_cache['pair_lag'], unit_cache['pair_c']
    )
    NT = B.shape[1]
    px, py = st[:k, 0], st[:k, 1]
    tt = px.view(-1, 1) + ent_lag[py]
    c = ent_c[py]
    r = B[ent_j[py], tt.clamp(0, NT - 1)]
    stat = torch.clamp(r, min=0) ** 2 / (1 - c * c)
    stat = torch.where((c > 0) & (tt >= nt) & (tt < NT - nt), stat,
                       torch.zeros_like(stat))
    stat_best, arg_best = stat.max(1)
    par = torch.nonzero(stat_best > Th2)[:, 0]
    if len(par) == 0:
        return st, amps, th_amps, k
    j = ent_j[py[par], arg_best[par]]
    tj = tt[par, arg_best[par]]
    c = c[par, arg_best[par]]
    sj = stat_best[par]

    best_at = torch.zeros(NT, device=B.device)
    best_at.scatter_reduce_(0, tj, sj, reduce='amax')
    pooled = max_pool1d(best_at.view(1, 1, -1), 2 * nt + 1, stride=1, padding=nt)[0, 0]
    keep = sj >= pooled[tj]
    row = torch.arange(len(par), device=B.device)
    first = torch.full((NT,), len(par), dtype=torch.int64, device=B.device)
    first.scatter_reduce_(0, tj[keep], row[keep], reduce='amin')
    keep &= first[tj] == row
    par, j, tj, c, sj = par[keep], j[keep], tj[keep], c[keep], sj[keep]
    m = len(par)

    beta_j = B[j, tj] / (1 - c * c)
    amp_j = (beta_j * s[j]).view(-1, 1)
    d_amp_y = (-c * beta_j * s[py[par]]).view(-1, 1)
    # Only the residual is needed from here on (features are read from Xres);
    # B is not used after the refit, so it is not brought up to date.
    for units, times, amp in ((j, tj, amp_j), (py[par], px[par], d_amp_y)):
        for g in _disjoint_groups(times, 2 * nt + 1):
            waves = U_time[units[g]].permute(1, 0, 2)
            Xres[:, times[g].view(-1, 1) + tiwave] -= amp[g] * waves
    amps[par] += d_amp_y
    need = k + m
    if need > st.shape[0]:
        extra = need - st.shape[0]
        st = torch.cat((st, st.new_zeros((extra, 2))), 0)
        amps = torch.cat((amps, amps.new_zeros((extra, 1))), 0)
        th_amps = torch.cat((th_amps, th_amps.new_zeros((extra, 1))), 0)
    st[k:need, 0] = tj
    st[k:need, 1] = j
    amps[k:need] = amp_j
    th_amps[k:need, 0] = sj.sqrt()
    return st, amps, th_amps, need


NEAR_IDENTICAL_SIM = 0.9
TIME_SPLIT_COACTIVITY = 0.25
TIME_SPLIT_MIN_EXPECTED = 50


def merging_function(ops, Wall, clu, st, tF, r_thresh=0.5, mode='ccg',
                     check_dt=True, device=torch.device('cuda'), max_sweeps=None):
    """Fixpoint sweep merging templates by similarity and CCG / amplitude criteria."""
    clu2 = clu.copy()
    time_split_merge = (mode == 'ccg'
                        and not os.environ.get('KILOSORT_NO_TIME_SPLIT_MERGE'))

    Ww = Wall.to(device)
    NN = len(Ww)

    clu2_i = clu2.astype(np.int64, copy=False)
    if clu2_i.size and (clu2_i.min() < 0 or clu2_i.max() >= NN):
        raise ValueError(
            f'merging_function: cluster labels must be in [0, {NN}), '
            f'got min={int(clu2_i.min())} max={int(clu2_i.max())}'
        )
    ns = np.bincount(clu2_i, minlength=NN).astype(np.float64, copy=False)
    isort = np.argsort(ns)[::-1]

    is_merged = np.zeros(NN, 'bool')
    acg_threshold = ops['settings']['acg_threshold']
    ccg_threshold = ops['settings']['ccg_threshold']
    if mode == 'ccg':
        is_ref, _ = CCG.refract(
            clu, st[:, 0] / ops['fs'],
            acg_threshold=acg_threshold, ccg_threshold=ccg_threshold,
        )
        if len(is_ref) < NN:
            is_ref = np.concatenate([is_ref, np.zeros(NN - len(is_ref), dtype=is_ref.dtype)])
        else:
            is_ref = is_ref[:NN]
    else:
        is_ref = None

    nt = ops['nt']
    W = ops['wPCA'].contiguous()
    WtW = conv1d(W.reshape(-1, 1, nt), W.reshape(-1, 1, nt), padding=nt)
    WtW = torch.flip(WtW, [2])

    spike_idx = group_indices_by_label(clu2)
    renorm = True
    mu = None
    Wnorm = None

    st_sec = (st[:, 0] / ops['fs']) if mode == 'ccg' else None
    times_sorted = True

    if max_sweeps is None:
        try:
            max_sweeps = int(ops['settings'].get('max_merge_sweeps', 10))
        except (KeyError, TypeError, AttributeError):
            max_sweeps = 10
    no_merge = int(max_sweeps) < 0
    max_sweeps = max(1, int(max_sweeps))

    t = 0 if not no_merge else NN
    nmerge = 0
    time_split_count = 0
    pair_count_merges = 0

    def merge_union_seconds(kk, idx, dt):
        st1_union = np.array(st[idx, 0], copy=True)
        if dt != 0 and check_dt and idx.size:
            st1_union -= dt
        return np.sort(np.concatenate((
            st[spike_idx[kk], 0] / ops['fs'], st1_union / ops['fs']
        )))

    sweep_merges = 0
    sweeps_done = 0
    while True:
        if t >= NN or ns[int(isort[t])] == 0:
            sweeps_done += 1
            if no_merge or sweep_merges == 0 or sweeps_done >= max_sweeps:
                break
            sweep_merges = 0
            isort = np.argsort(ns)[::-1]
            t = 0
            continue

        kk = int(isort[t])
        if (mode == 'ccg' and is_ref[kk] == 0) or is_merged[kk]:
            t += 1
            continue

        if renorm:
            mu = (Ww ** 2).sum((1, 2), keepdims=True) ** 0.5
            Wnorm = Ww / (1e-6 + mu)
            renorm = False

        UtU = torch.einsum('lk, jlm -> jkm', Wnorm[kk], Wnorm)
        ctc = torch.einsum('jkm, kml -> jl', UtU, WtW)
        cmax, imax = ctc.max(1)
        cmax[kk] = 0
        jsort = np.argsort(cmax.cpu().numpy())[::-1]

        if mode == 'ccg':
            st0 = st_sec[spike_idx[kk]]

        is_ccg = 0
        for j in range(NN):
            jj = jsort[j]
            if cmax[jj] < r_thresh:
                break
            pair_count_only = False
            if mode == 'ccg':
                if jj not in spike_idx:
                    continue
                idx = spike_idx[jj]
                st1 = st_sec[idx]
                near_identical = bool(cmax[jj] >= NEAR_IDENTICAL_SIM)
                _, is_ccg, _ = CCG.check_CCG(
                    st0, st1,
                    acg_threshold=acg_threshold,
                    ccg_threshold=ccg_threshold,
                    assume_sorted=times_sorted,
                    pair_count=near_identical,
                )
                if is_ccg and near_identical:
                    pair_count_only = not CCG.check_CCG(
                        st0, st1,
                        acg_threshold=acg_threshold,
                        ccg_threshold=ccg_threshold,
                        assume_sorted=times_sorted,
                    )[1]
                    if pair_count_only:
                        st_union = merge_union_seconds(
                            kk, idx, (imax[kk] - imax[jj]).item()
                        )
                        if not CCG.check_CCG(
                            st_union,
                            acg_threshold=acg_threshold,
                            ccg_threshold=ccg_threshold,
                            assume_sorted=True,
                        )[0]:
                            is_ccg = False
                            pair_count_only = False

                if (not is_ccg and time_split_merge
                        and cmax[jj] >= NEAR_IDENTICAL_SIM):
                    denom_ts = mu[kk] + mu[jj]
                    amp_ok = False
                    if float(denom_ts.abs().min()) > 0:
                        dmu_ts = 2 * (mu[kk] - mu[jj]) / denom_ts
                        amp_ok = bool(dmu_ts.abs() < 0.2)
                    if amp_ok:
                        ratio_ts, expected_ts = CCG.coactivity(
                            st0, st1, assume_sorted=times_sorted
                        )
                        if (expected_ts >= TIME_SPLIT_MIN_EXPECTED
                                and ratio_ts < TIME_SPLIT_COACTIVITY):
                            dt_ts = (imax[kk] - imax[jj]).item()
                            st_union = merge_union_seconds(kk, idx, dt_ts)
                            if CCG.check_CCG(
                                st_union,
                                acg_threshold=acg_threshold,
                                ccg_threshold=ccg_threshold,
                                assume_sorted=True,
                            )[0]:
                                is_ccg = True
                                time_split_count += 1
            else:
                denom = mu[kk] + mu[jj]
                if float(denom.abs().min()) <= 0:
                    is_ccg = False
                else:
                    dmu = 2 * (mu[kk] - mu[jj]) / denom
                    is_ccg = dmu.abs() < 0.2

            if is_ccg:
                dt = (imax[kk] - imax[jj]).item()
                idx = spike_idx.get(jj, np.zeros(0, dtype=np.int64))
                is_merged[jj] = 1
                if pair_count_only:
                    pair_count_merges += 1
                if dt != 0 and check_dt and idx.size:
                    tF, Wall = roll_features(W, tF, Ww, idx, jj, dt)
                    st[idx, 0] -= dt
                    if st_sec is not None:
                        st_sec[idx] = st[idx, 0] / ops['fs']
                    times_sorted = False

                denom = ns[kk] + ns[jj]
                if denom > 0:
                    Ww[kk] = (ns[kk] / denom) * Ww[kk] + (ns[jj] / denom) * Ww[jj]
                Ww[jj] = 0
                ns[kk] += ns[jj]
                ns[jj] = 0
                if idx.size:
                    clu2[idx] = kk
                    prev = spike_idx.get(kk, np.zeros(0, dtype=np.int64))
                    spike_idx[kk] = np.sort(np.concatenate((prev, idx)))
                    spike_idx.pop(jj, None)
                renorm = True
                break

        if is_ccg == 0:
            t += 1
        else:
            nmerge += 1
            sweep_merges += 1

    if mode == 'ccg':
        ops['final_merge_count'] = int(nmerge)
        ops['final_merge_sweeps'] = int(sweeps_done)
        ops['final_merge_sweep_cap_hit'] = bool(
            not no_merge and sweep_merges > 0 and sweeps_done >= max_sweeps
        )
        ops['final_merge_time_split_count'] = int(time_split_count)
        logger.info(f'time-split merges: {time_split_count}')
        ops['final_merge_pair_count_merges'] = int(pair_count_merges)
        logger.info(f'pair-count merges: {pair_count_merges}')

    imap = np.cumsum((~is_merged).astype('int32')) - 1
    if imap.size > 0:
        clu2 = imap[clu2]
    Ww = Ww[~is_merged]
    if mode == 'ccg':
        is_ref = is_ref[~is_merged]

    if st.shape[0] > 1 and not np.all(st[:-1, 0] <= st[1:, 0]):
        sorted_idx = np.argsort(st[:, 0])
        st = np.take_along_axis(st, sorted_idx[..., np.newaxis], axis=0)
        clu2 = clu2[sorted_idx]
        tF = permute_rows_inplace(tF, sorted_idx)

    return Ww.cpu(), clu2, is_ref, st, tF


def drop_spikes_outside_recording(st, clu, tF, n_samples, stage):
    """Remove any spike whose shifted sample index falls outside [0, n_samples)."""
    t = np.asarray(st)[:, 0]
    keep = (t >= 0) & (t < n_samples)
    n_out = int(keep.size - np.count_nonzero(keep))
    if n_out == 0:
        return st, clu, tF
    logger.info(
        f'{stage}: dropped {n_out} spikes whose shifted time is '
        f'outside the recording [0, {int(n_samples)})'
    )
    idx = np.flatnonzero(keep)
    st = st[idx]
    if clu is not None:
        clu = clu[idx]
    if isinstance(tF, torch.Tensor):
        tF = tF[torch.as_tensor(idx, device=tF.device)]
    elif tF is not None:
        tF = tF[idx]
    return st, clu, tF


def roll_features(wPCA, tF, Wall, spike_idx, clust_idx, dt):
    """Shift PC features and cluster template by `dt` samples with edge clamping."""
    W_host = wPCA if wPCA.device.type == 'cpu' else wPCA.cpu()
    W_wall = wPCA if Wall.device == wPCA.device else wPCA.to(Wall.device)

    feats = torch.roll(tF[spike_idx] @ W_host, shifts=dt, dims=2)
    temps = torch.roll(Wall[clust_idx:clust_idx + 1] @ W_wall, shifts=dt, dims=2)

    T = feats.shape[-1]
    if dt > 0 and T > 0:
        d = min(int(dt), T - 1)
        if d > 0:
            feats[:, :, :d] = feats[:, :, d].unsqueeze(-1)
            temps[:, :, :d] = temps[:, :, d].unsqueeze(-1)
    elif dt < 0 and T > 0:
        d = max(int(dt), 1 - T)
        if d < 0:
            feats[:, :, d:] = feats[:, :, d - 1].unsqueeze(-1)
            temps[:, :, d:] = temps[:, :, d - 1].unsqueeze(-1)

    tF[spike_idx] = feats @ W_host.transpose(-2, -1)
    Wall[clust_idx] = temps @ W_wall.transpose(-2, -1)
    return tF, Wall
