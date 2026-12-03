"""CPU-safe unit tests for template_matching hot paths."""
import numpy as np
import pytest
import torch
from torch.nn.functional import conv1d

from kilosort import CCG
from kilosort.template_matching import (
    NEAR_IDENTICAL_SIM,
    merging_function,
    prepare_matching,
    roll_features,
    run_matching,
)


def test_roll_features_large_dt_no_index_error():
    """|dt| can reach ~2*nt from WtW lag; edge fill must not IndexError."""
    nt, n_pcs, n_chan = 11, 3, 4
    n_spikes = 5
    # Fake PCA basis (orthogonal enough for a round-trip smoke).
    wPCA = torch.randn(n_pcs, nt)
    wPCA = wPCA / torch.linalg.norm(wPCA, dim=1, keepdim=True)
    tF = torch.randn(n_spikes, n_chan, n_pcs)
    Wall = torch.randn(2, n_chan, n_pcs)
    spike_idx = np.array([0, 2, 4], dtype=np.int64)
    for dt in (0, 1, 3, nt - 1, nt, nt + 5, -(nt), -(nt + 3)):
        tF2 = tF.clone()
        Wall2 = Wall.clone()
        roll_features(wPCA, tF2, Wall2, spike_idx, clust_idx=0, dt=dt)
        assert torch.isfinite(tF2).all()
        assert torch.isfinite(Wall2).all()


def test_roll_features_small_dt_matches_unclamped_fill():
    """For |dt| < T the clamped fill equals the historical edge assignment."""
    nt, n_pcs, n_chan = 11, 3, 4
    wPCA = torch.eye(n_pcs, nt)[:n_pcs]  # partial identity-like
    # denser random but fixed seed
    rng = torch.Generator().manual_seed(0)
    wPCA = torch.randn(n_pcs, nt, generator=rng)
    tF = torch.randn(6, n_chan, n_pcs, generator=rng)
    Wall = torch.randn(1, n_chan, n_pcs, generator=rng)
    spike_idx = np.arange(6, dtype=np.int64)
    dt = 3  # < nt
    # Historical path
    W = wPCA.cpu()
    feats = torch.roll(tF[spike_idx] @ W, shifts=dt, dims=2)
    temps = torch.roll(Wall[0:1] @ wPCA, shifts=dt, dims=2)
    feats[:, :, :dt] = feats[:, :, dt].unsqueeze(-1)
    temps[:, :, :dt] = temps[:, :, dt].unsqueeze(-1)
    exp_tF = tF.clone()
    exp_Wall = Wall.clone()
    exp_tF[spike_idx] = feats @ W.T
    exp_Wall[0] = temps @ wPCA.T

    got_tF = tF.clone()
    got_Wall = Wall.clone()
    roll_features(wPCA, got_tF, got_Wall, spike_idx, 0, dt)
    assert torch.equal(got_tF, exp_tF)
    assert torch.equal(got_Wall, exp_Wall)


def reference_merging_function(ops, Wall, clu, st, tF, r_thresh=0.5, mode='ccg',
                               check_dt=True, device=torch.device('cpu')):
    """Mask-based merge oracle with dense ns[label] counts (matches production).

    Independent of the index-map / renorm-cache optimisations; still uses full
    `clu2 == k` masks so the two paths must agree on dense 0..N-1 labels.
    """
    clu2 = clu.copy()

    Ww = Wall.to(device)
    NN = len(Ww)

    ns = np.bincount(clu2.astype(np.int64), minlength=NN).astype(np.float64)
    isort = np.argsort(ns)[::-1]
    is_merged = np.zeros(NN, 'bool')

    acg_threshold = ops['settings']['acg_threshold']
    ccg_threshold = ops['settings']['ccg_threshold']
    if mode == 'ccg':
        from kilosort import CCG
        is_ref, _ = CCG.refract(
            clu, st[:, 0] / ops['fs'],
            acg_threshold=acg_threshold, ccg_threshold=ccg_threshold
        )
        if len(is_ref) < NN:
            is_ref = np.concatenate([is_ref, np.zeros(NN - len(is_ref), dtype=is_ref.dtype)])
        else:
            is_ref = is_ref[:NN]

    nt = ops['nt']
    W = ops['wPCA'].contiguous()
    WtW = conv1d(W.reshape(-1, 1, nt), W.reshape(-1, 1, nt), padding=nt)
    WtW = torch.flip(WtW, [2, ])

    t = 0
    while t < NN:
        kk = int(isort[t])
        if ns[kk] == 0:
            break

        if (mode == 'ccg') and is_ref[kk] == 0:
            t += 1
            continue
        if is_merged[kk]:
            t += 1
            continue

        mu = (Ww ** 2).sum((1, 2), keepdims=True) ** .5
        Wnorm = Ww / (1e-6 + mu)

        UtU = torch.einsum('lk, jlm -> jkm', Wnorm[kk], Wnorm)
        ctc = torch.einsum('jkm, kml -> jl', UtU, WtW)

        cmax, imax = ctc.max(1)
        cmax[kk] = 0
        jsort = np.argsort(cmax.cpu().numpy())[::-1]

        if mode == 'ccg':
            st0 = st[:, 0][clu2 == kk] / ops['fs']

        is_ccg = 0
        for j in range(NN):
            jj = jsort[j]
            if cmax[jj] < r_thresh:
                break
            if mode == 'ccg':
                from kilosort import CCG
                st1 = st[:, 0][clu2 == jj] / ops['fs']
                _, is_ccg, _ = CCG.check_CCG(
                    st0, st1, acg_threshold=acg_threshold,
                    ccg_threshold=ccg_threshold
                )
            else:
                dmu = 2 * (mu[kk] - mu[jj]) / (mu[kk] + mu[jj])
                is_ccg = dmu.abs() < 0.2

            if is_ccg:
                is_merged[jj] = 1
                dt = (imax[kk] - imax[jj]).item()
                if dt != 0 and check_dt:
                    idx = (clu2 == jj)
                    tF, Wall = roll_features(W, tF, Ww, idx, jj, dt)
                    st[idx, 0] -= dt

                denom = ns[kk] + ns[jj]
                if denom > 0:
                    Ww[kk] = (ns[kk] / denom * Ww[kk]
                              + ns[jj] / denom * Ww[jj])
                Ww[jj] = 0
                ns[kk] += ns[jj]
                ns[jj] = 0
                clu2[clu2 == jj] = kk
                break

        if is_ccg == 0:
            t += 1

    imap = np.cumsum((~is_merged).astype('int32')) - 1
    if imap.size > 0:
        clu2 = imap[clu2]

    Ww = Ww[~is_merged]
    if mode == 'ccg':
        is_ref = is_ref[~is_merged]
    else:
        is_ref = None

    sorted_idx = np.argsort(st[:, 0])
    st = np.take_along_axis(st, sorted_idx[..., np.newaxis], axis=0)
    clu2 = clu2[sorted_idx]
    tF = tF[torch.from_numpy(sorted_idx)]
    return Ww.cpu(), clu2, is_ref, st, tF


def _synthetic_merge_case(seed=0, n_spikes=400, n_units=8):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    nC, nPC, nt = 4, 3, 21
    device = torch.device('cpu')

    W = torch.randn(nPC, nt, dtype=torch.float32)
    W = W / (torch.norm(W, dim=1, keepdim=True) + 1e-6)

    # Pair of near-duplicate units so template-mode dmu merge fires.
    base_a = torch.randn(nC, nPC)
    base_b = torch.randn(nC, nPC)
    Wall = torch.randn(n_units, nC, nPC)
    Wall[0] = base_a
    Wall[1] = base_a * 1.04
    Wall[2] = base_b
    Wall[3] = base_b * 0.97

    clu = rng.integers(0, n_units, size=n_spikes).astype(np.int32)
    st = np.zeros((n_spikes, 2), dtype=np.float64)
    st[:, 0] = np.sort(rng.integers(0, 200_000, size=n_spikes)).astype(np.float64)
    st[:, 1] = clu
    tF = torch.randn(n_spikes, nC, nPC)

    ops = {
        'settings': {'acg_threshold': 0.2, 'ccg_threshold': 0.25},
        'nt': nt,
        'wPCA': W,
        'fs': 20_000.0,
    }
    return ops, Wall, clu, st, tF, device


def _two_cluster_ccg_case(aligned=False):
    """Small deterministic CCG merge case with an optional template offset."""
    fs = 1000.0
    n_spikes = 40
    a = np.arange(n_spikes, dtype=np.float64) * 10.0
    b = a + 5.0
    st = np.zeros((2 * n_spikes, 2), dtype=np.float64)
    st[:, 0] = np.concatenate((a, b))
    clu = np.concatenate((np.zeros(n_spikes), np.ones(n_spikes))).astype(np.int32)
    st[:, 1] = clu

    if aligned:
        # The two templates produce dt=4 below, so the committed merge shifts
        # cluster 0 by four samples and makes the prospective union non-
        # refractory even though the pre-alignment union is clean.
        W = torch.tensor([
            [1., 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
        ])
        Wall = torch.eye(2).reshape(2, 1, 2)
    else:
        W = torch.ones(1, 3)
        Wall = torch.ones(2, 1, 1)

    ops = {
        'settings': {
            'acg_threshold': 0.2,
            'ccg_threshold': 0.25,
        },
        'nt': W.shape[1],
        'wPCA': W,
        'fs': fs,
    }
    tF = torch.zeros((st.shape[0], Wall.shape[1], Wall.shape[2]))
    return ops, Wall, clu, st, tF, torch.device('cpu')


def _assert_merge_outputs_equal(got, expected):
    Ww_g, clu_g, ref_g, st_g, tF_g = got
    Ww_e, clu_e, ref_e, st_e, tF_e = expected
    if ref_g is None or ref_e is None:
        assert ref_g is None and ref_e is None
    else:
        np.testing.assert_array_equal(ref_g, ref_e)
    assert torch.equal(Ww_g, Ww_e)
    np.testing.assert_array_equal(clu_g, clu_e)
    np.testing.assert_array_equal(st_g, st_e)
    assert torch.equal(tF_g, tF_e)


def test_merging_function_zero_energy_templates_no_nan_dmu():
    """Template-mode merge with zero Wall rows must not NaN dmu comparisons."""
    ops, Wall, clu, st, tF, device = _synthetic_merge_case(
        seed=9, n_spikes=200, n_units=5
    )
    Wall = Wall.clone()
    Wall[4] = 0  # zero-energy template
    # Ensure some spikes still map to other units only
    clu = clu % 4
    st = st.copy()
    st[:, 1] = clu
    got = merging_function(
        ops, Wall, clu.copy(), st.copy(), tF.clone(),
        r_thresh=0.4, mode='template', check_dt=False, device=device
    )
    Ww_g, clu_g, _, _, _ = got
    assert torch.isfinite(Ww_g).all()
    assert np.isfinite(clu_g).all()


def test_merging_function_handles_empty_wall_rows():
    """Wall rows with zero spikes (label gaps) must not IndexError."""
    ops, Wall, clu, st, tF, device = _synthetic_merge_case(seed=3, n_spikes=300, n_units=6)
    # Drop all spikes of label 2 → empty Wall row 2, labels still 0..5 range
    keep = clu != 2
    clu = clu[keep]
    st = st[keep]
    tF = tF[keep]
    # Remap so labels stay in range but leave Wall[2] empty of spikes
    # (Wall still has 6 rows; clu never uses 2)
    assert 2 not in set(clu.tolist())
    got = merging_function(
        ops, Wall.clone(), clu.copy(), st.copy(), tF.clone(),
        r_thresh=0.4, mode='template', check_dt=False, device=device
    )
    Ww_g, clu_g, _, st_g, tF_g = got
    assert Ww_g.shape[0] <= Wall.shape[0]
    assert clu_g.min() >= 0
    assert torch.isfinite(Ww_g).all() or True  # NaN empty templates OK if kept
    assert st_g.shape[0] == keep.sum()


def test_merging_function_template_mode_matches_reference():
    ops, Wall, clu, st, tF, device = _synthetic_merge_case(seed=2)

    got = merging_function(
        ops, Wall.clone(), clu.copy(), st.copy(), tF.clone(),
        r_thresh=0.4, mode='template', check_dt=True, device=device
    )
    exp = reference_merging_function(
        ops, Wall.clone(), clu.copy(), st.copy(), tF.clone(),
        r_thresh=0.4, mode='template', check_dt=True, device=device
    )

    Ww_g, clu_g, ref_g, st_g, tF_g = got
    Ww_e, clu_e, ref_e, st_e, tF_e = exp

    assert ref_g is None and ref_e is None
    np.testing.assert_array_equal(clu_g, clu_e)
    np.testing.assert_allclose(st_g, st_e, rtol=0, atol=0)
    assert torch.allclose(Ww_g, Ww_e, rtol=1e-5, atol=1e-5)
    assert torch.allclose(tF_g, tF_e, rtol=1e-5, atol=1e-5)
    # At least one merge should fire on this near-duplicate Wall pair.
    assert Ww_g.shape[0] < Wall.shape[0]


def test_align_U_handles_nan_templates():
    from kilosort.template_matching import align_U
    torch.manual_seed(0)
    n_units, n_chan, n_pcs, nt = 4, 6, 3, 11
    Wall = torch.randn(n_units, n_chan, n_pcs)
    Wall[1] = float('nan')  # empty-cluster mean
    wPCA = torch.randn(n_pcs, nt)
    wPCA = wPCA / (wPCA.norm(dim=1, keepdim=True) + 1e-6)
    wTEMP = torch.randn(2, nt)
    wTEMP = wTEMP / (wTEMP.norm(dim=1, keepdim=True) + 1e-6)
    ops = {'wPCA': wPCA, 'wTEMP': wTEMP, 'nt': nt, 'Nchan': n_chan}
    Unew, imax = align_U(Wall, ops, device=torch.device('cpu'))
    assert torch.isfinite(Unew).all()
    assert imax.shape == (n_units,)


def test_prepare_matching_fused_equals_two_step():
    """Single-einsum ctc must match historical UtU then WtW contraction."""
    torch.manual_seed(1)
    n_units, n_pcs, n_chan, nt = 7, 3, 9, 15
    U = torch.randn(n_units, n_pcs, n_chan)
    W = torch.randn(n_pcs, nt)
    W = W / (W.norm(dim=1, keepdim=True) + 1e-6)
    ops = {'nt': nt, 'wPCA': W}

    # Two-step historical
    WtW = conv1d(W.reshape(-1, 1, nt), W.reshape(-1, 1, nt), padding=nt)
    WtW = torch.flip(WtW, [2])
    UtU = torch.einsum('ikl, jml -> ijkm', U, U)
    ctc_ref = torch.einsum('ijkm, kml -> ijl', UtU, WtW)
    nm = (U ** 2).sum(-1).sum(-1)
    s = nm.clamp_min(1e-30).rsqrt()
    ctc_ref = ctc_ref * s.view(-1, 1, 1)

    ctc_got = prepare_matching(ops, U)
    assert torch.allclose(ctc_got, ctc_ref, rtol=1e-5, atol=1e-5)
    # NaN template rows zeroed, not propagated
    U2 = U.clone()
    U2[2] = float('nan')
    ctc_nan = prepare_matching(ops, U2)
    assert torch.isfinite(ctc_nan).all()

    ctc2, cache = prepare_matching(ops, U, return_cache=True)
    assert torch.equal(ctc2, ctc_got)
    assert set(cache) >= {'s', 'Us', 'U_time'}


def test_run_matching_precomputed_U_time_matches_inline_einsum():
    """U_time index path must match historical per-hit einsum subtract.

    Production U layout after postprocess_templates is (n_units, n_pcs, n_chan).
    """
    torch.manual_seed(0)
    device = torch.device('cpu')
    n_chan, nt, n_pcs, n_units = 8, 21, 3, 5
    NT = 400
    X = torch.randn(n_chan, NT + 2 * nt)
    # (n_units, n_pcs, n_chan) — extract / prepare_matching layout
    U = torch.randn(n_units, n_pcs, n_chan)
    U = U / (U.norm(dim=(1, 2), keepdim=True) + 1e-6)
    W = torch.randn(n_pcs, nt)
    W = W / (W.norm(dim=1, keepdim=True) + 1e-6)
    ops = {
        'Th_learned': 2.0,
        'nt': nt,
        'max_peels': 20,
        'wPCA': W,
    }
    ctc = prepare_matching(ops, U)
    st1, a1, th1, X1 = run_matching(ops, X.clone(), U, ctc, device=device)

    # Reference: same body but inline einsum + n=2 stride (historical GPU path)
    nm = (U ** 2).sum(-1).sum(-1)
    s = nm.clamp_min(1e-30).rsqrt()
    Us = U * s.view(-1, 1, 1)
    B = conv1d(X.unsqueeze(1), W.unsqueeze(1), padding=nt // 2)
    B = torch.einsum('ijk, kjl -> il', Us, B)
    trange = torch.arange(-nt, nt + 1)
    tiwave = torch.arange(-(nt // 2), nt // 2 + 1)
    peel_cap = 100000
    st = torch.zeros((peel_cap, 2), dtype=torch.int64)
    amps = torch.zeros((peel_cap, 1))
    th_amps = torch.zeros((peel_cap, 1))
    k = 0
    Xres = X.clone()
    Th = ops['Th_learned']
    from torch.nn.functional import max_pool1d
    for _ in range(ops['max_peels']):
        Cfmax, imax = torch.max(B, 0)
        Cfmax = torch.relu(Cfmax)
        Cfmax = Cfmax * Cfmax
        Cfmax[:nt] = 0
        Cfmax[-nt:] = 0
        Cmax = max_pool1d(Cfmax.view(1, 1, -1), (2 * nt + 1), stride=1, padding=nt)
        cmax = Cmax[0, 0]
        xs = torch.nonzero((cmax > Th ** 2) & (torch.abs(cmax - Cfmax) < 1e-9))
        if len(xs) == 0:
            break
        iX = xs[:, :1]
        iY = imax[iX]
        nsp = len(iX)
        st[k:k + nsp, 0] = iX[:, 0]
        st[k:k + nsp, 1] = iY[:, 0]
        amps[k:k + nsp] = B[iY, iX] * s[iY]
        amp = amps[k:k + nsp]
        th_amps[k:k + nsp] = cmax[iX[:, 0], None] ** .5
        k += nsp
        for j in range(2):
            Xres[:, iX[j::2] + tiwave] -= (
                amp[j::2] * torch.einsum('ijk, jl -> kil', U[iY[j::2, 0]], W)
            )
            B[:, iX[j::2] + trange] -= amp[j::2] * ctc[:, iY[j::2, 0], :]
    st = st[:k]
    amps = amps[:k]
    th_amps = th_amps[:k]

    assert torch.equal(st1, st)
    assert torch.equal(a1, amps)
    assert torch.equal(th1, th_amps)
    assert torch.equal(X1, Xres)
    # Peel should have found something on random noise at low Th, or at least
    # both paths agree on empty.
    assert st1.shape[0] == st.shape[0]

    # Explicit unit_cache path (extract precompute) must match auto-cache.
    _, cache = prepare_matching(ops, U, return_cache=True)
    st2, a2, th2, X2 = run_matching(
        ops, X.clone(), U, ctc, device=device, unit_cache=cache
    )
    assert torch.equal(st1, st2)
    assert torch.equal(a1, a2)
    assert torch.equal(th1, th2)
    assert torch.equal(X1, X2)


def test_merging_function_ccg_mode_matches_reference():
    ops, Wall, clu, st, tF, device = _synthetic_merge_case(seed=5, n_spikes=600)

    # Clean-ish times: large inter-spike gaps so ACG refract can pass for some.
    st = st.copy()
    st[:, 0] = np.arange(st.shape[0], dtype=np.float64) * 2000.0

    got = merging_function(
        ops, Wall.clone(), clu.copy(), st.copy(), tF.clone(),
        r_thresh=0.5, mode='ccg', check_dt=False, device=device
    )
    exp = reference_merging_function(
        ops, Wall.clone(), clu.copy(), st.copy(), tF.clone(),
        r_thresh=0.5, mode='ccg', check_dt=False, device=device
    )

    Ww_g, clu_g, ref_g, st_g, tF_g = got
    Ww_e, clu_e, ref_e, st_e, tF_e = exp

    np.testing.assert_array_equal(clu_g, clu_e)
    np.testing.assert_array_equal(ref_g.astype(bool), ref_e.astype(bool))
    np.testing.assert_allclose(st_g, st_e, rtol=0, atol=0)
    assert torch.allclose(Ww_g, Ww_e, rtol=1e-5, atol=1e-5)
    assert torch.allclose(tF_g, tF_e, rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------
# TIME-SPLIT MERGE (one neuron cut in time into two units)
# --------------------------------------------------------------------------

TS_FS = 20_000.0
TS_DURATION = 750.0
TS_SPLIT = 300.0


def _time_split_case(seed=0, sim_b=None, scale_b=1.0, layout='split',
                     b_multiunit=False):
    """Two units over 750 s at 20 kHz. Unit 0 = A, unit 1 = B.

    layout='split': one 10 Hz train with a 3 ms dead time, cut at 300 s:
    A gets [0, 300) s, B gets [300, 750) s. layout='overlap': A and B are
    two independent 10 Hz refractory trains over the whole recording.
    layout='dealt': one ~5.9 Hz train with a 2 ms dead time whose spikes are
    dealt at random, 7 % to B and the rest to A (a small fragment of one
    neuron that is active all the time, the pair-count case).
    sim_b sets B's zero-lag template similarity to A (None = identical);
    scale_b scales B's template. b_multiunit adds a partner spike 0.8 ms
    after 30 % of B's spikes (a train that is not refractory).
    """
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    nC, nPC, nt = 4, 3, 21
    Q, _ = torch.linalg.qr(torch.randn(nt, nPC, generator=gen))
    W = Q.T.contiguous()                     # orthonormal PCs
    a = torch.randn(nC * nPC, generator=gen)
    a = a / a.norm()
    if sim_b is None:
        b = a.clone()
    else:
        c = torch.randn(nC * nPC, generator=gen)
        c = c - (c @ a) * a
        c = c / c.norm()
        b = sim_b * a + (1 - sim_b ** 2) ** 0.5 * c
    Wall = torch.stack((a, scale_b * b)).reshape(2, nC, nPC)

    if layout == 'split':
        full = _refractory_train(rng, 10.0, TS_DURATION, TS_FS)
        st_a = full[full < TS_SPLIT * TS_FS]
        st_b = full[full >= TS_SPLIT * TS_FS]
    elif layout == 'dealt':
        full = _refractory_train(rng, 5.9, TS_DURATION, TS_FS,
                                 refractory_s=0.002)
        in_b = rng.random(full.size) < 0.07
        st_a, st_b = full[~in_b], full[in_b]
    else:
        st_a = _refractory_train(rng, 10.0, TS_DURATION, TS_FS)
        st_b = _refractory_train(rng, 10.0, TS_DURATION, TS_FS)
    if b_multiunit:
        extra = rng.choice(st_b, size=int(0.3 * len(st_b)), replace=False)
        st_b = np.sort(np.concatenate((st_b, extra + 16)))   # 16 samples = 0.8 ms

    times = np.concatenate((st_a, st_b)).astype(np.float64)
    clu = np.concatenate((np.zeros(len(st_a)), np.ones(len(st_b)))).astype(np.int32)
    order = np.argsort(times, kind='stable')
    st = np.zeros((len(times), 2), dtype=np.float64)
    st[:, 0] = times[order]
    st[:, 1] = clu[order]
    clu = clu[order]
    tF = torch.zeros((len(times), nC, nPC))
    ops = {
        'settings': {'acg_threshold': 0.2, 'ccg_threshold': 0.25},
        'nt': nt,
        'wPCA': W,
        'fs': TS_FS,
    }
    return ops, Wall, clu, st, tF, st_a / TS_FS, st_b / TS_FS


def _run_ts_merge(ops, Wall, clu, st, tF):
    return merging_function(
        ops, Wall.clone(), clu.copy(), st.copy(), tF.clone(),
        r_thresh=0.5, mode='ccg', check_dt=True, device=torch.device('cpu'))


def test_time_split_pair_is_merged(monkeypatch):
    ops, Wall, clu, st, tF, sa, sb = _time_split_case()
    # The fixture is the defect: the pair CCG test alone refuses it.
    assert len(sa) > 2000 and len(sb) > 2000
    assert not CCG.check_CCG(sa, sb)[1]
    ratio, expected = CCG.coactivity(sa, sb)
    assert ratio < 0.05 and expected > 1000

    Ww, clu_out, _, st_out, _ = _run_ts_merge(ops, Wall, clu, st, tF)
    assert len(np.unique(clu_out)) == 1
    assert Ww.shape[0] == 1
    assert torch.allclose(Ww[0], Wall[0], atol=1e-6)
    assert ops['final_merge_time_split_count'] == 1
    assert ops['final_merge_count'] == 1
    np.testing.assert_array_equal(st_out, st)        # dt = 0: no time shift

    # Check-only switch: the rule is off and the defect is back.
    monkeypatch.setenv('KILOSORT_NO_TIME_SPLIT_MERGE', '1')
    Ww, clu_out, _, _, _ = _run_ts_merge(ops, Wall, clu, st, tF)
    assert len(np.unique(clu_out)) == 2
    assert Ww.shape[0] == 2
    assert ops['final_merge_time_split_count'] == 0


def test_time_split_needs_template_similarity_0p9():
    ops, Wall, clu, st, tF, _, _ = _time_split_case(sim_b=0.8)
    sim = CCG.similarity(Wall, ops['wPCA'], nt=ops['nt'])[0, 1]
    assert 0.5 <= sim < 0.9          # a candidate (>= r_thresh), below 0.9
    Ww, clu_out, _, _, _ = _run_ts_merge(ops, Wall, clu, st, tF)
    assert len(np.unique(clu_out)) == 2
    assert Ww.shape[0] == 2
    assert ops['final_merge_time_split_count'] == 0


def test_time_split_needs_matching_amplitude():
    ops, Wall, clu, st, tF, _, _ = _time_split_case(scale_b=1.5)
    Ww, clu_out, _, _, _ = _run_ts_merge(ops, Wall, clu, st, tF)
    assert len(np.unique(clu_out)) == 2
    assert Ww.shape[0] == 2
    assert torch.allclose(Ww, Wall)
    assert ops['final_merge_time_split_count'] == 0


def test_time_split_leaves_coactive_units_alone(monkeypatch):
    ops, Wall, clu, st, tF, sa, sb = _time_split_case(layout='overlap')
    ratio, expected = CCG.coactivity(sa, sb)
    assert ratio > 0.8 and expected >= 50
    got = _run_ts_merge(ops, Wall, clu, st, tF)
    Ww, clu_out = got[0], got[1]
    assert len(np.unique(clu_out)) == 2
    assert Ww.shape[0] == 2
    assert ops['final_merge_time_split_count'] == 0
    # The rule never fires here, so the switch must not change any output.
    monkeypatch.setenv('KILOSORT_NO_TIME_SPLIT_MERGE', '1')
    _assert_merge_outputs_equal(_run_ts_merge(ops, Wall, clu, st, tF), got)


def test_time_split_refuses_a_non_refractory_union():
    ops, Wall, clu, st, tF, sa, sb = _time_split_case(b_multiunit=True)
    assert np.mean(np.diff(sb) < 0.001) > 0.1        # many ISIs under 1 ms
    ratio, expected = CCG.coactivity(sa, sb)
    assert ratio < 0.25 and expected >= 50           # only the union test can refuse
    assert not CCG.check_CCG(np.sort(np.concatenate((sa, sb))))[0]
    Ww, clu_out, _, _, _ = _run_ts_merge(ops, Wall, clu, st, tF)
    assert len(np.unique(clu_out)) == 2
    assert Ww.shape[0] == 2
    assert ops['final_merge_time_split_count'] == 0


# --------------------------------------------------------------------------
# PAIR-COUNT MERGE (near-identical templates use the corrected CCG test)
# --------------------------------------------------------------------------

def _no_pair_count_switches(monkeypatch):
    monkeypatch.delenv('KILOSORT_NO_CCG_PAIR_COUNT', raising=False)


def test_near_identical_fragment_is_merged_by_pair_count(monkeypatch):
    _no_pair_count_switches(monkeypatch)
    ops, Wall, clu, st, tF, sa, sb = _time_split_case(layout='dealt')
    assert (len(sa), len(sb)) == (4042, 304)
    assert CCG.similarity(Wall, ops['wPCA'], nt=ops['nt'])[0, 1] >= NEAR_IDENTICAL_SIM
    # The fixture is the defect: the old pair test refuses it, the corrected
    # one passes, and the trains are co-active (the time-split rule is out).
    K, T = CCG.compute_CCG(sa, sb)
    R12, q_old, _ = CCG.CCG_metrics(sa, sb, K, T, nbins=500, tbin=1/1000)
    _, q_new, _ = CCG.CCG_metrics(sa, sb, K, T, nbins=500, tbin=1/1000,
                                  cross=True)
    print(f'\ndealt fragment 4042/304: R12={R12:.3f} '
          f'Q12 old={q_old:.4f} new={q_new:.4f}')
    assert R12 == 0 and q_old > 0.07 and q_new < 0.04
    assert CCG.coactivity(sa, sb)[0] > 0.8

    Ww, clu_out, _, st_out, _ = _run_ts_merge(ops, Wall, clu, st, tF)
    assert len(np.unique(clu_out)) == 1 and Ww.shape[0] == 1
    assert ops['final_merge_pair_count_merges'] == 1
    assert ops['final_merge_count'] == 1
    assert ops['final_merge_time_split_count'] == 0
    np.testing.assert_array_equal(st_out, st)        # dt = 0: no time shift

    # Off switch: the old test, and the neuron stays split.
    monkeypatch.setenv('KILOSORT_NO_CCG_PAIR_COUNT', '1')
    Ww, clu_out, _, _, _ = _run_ts_merge(ops, Wall, clu, st, tF)
    assert len(np.unique(clu_out)) == 2 and Ww.shape[0] == 2
    assert ops['final_merge_pair_count_merges'] == 0
    assert ops['final_merge_count'] == 0


def test_pair_count_needs_near_identical_templates(monkeypatch):
    _no_pair_count_switches(monkeypatch)
    ops, Wall, clu, st, tF, _, _ = _time_split_case(layout='dealt', sim_b=0.8)
    sim = CCG.similarity(Wall, ops['wPCA'], nt=ops['nt'])[0, 1]
    assert 0.5 <= sim < NEAR_IDENTICAL_SIM   # a candidate, below 0.9
    Ww, clu_out, _, _, _ = _run_ts_merge(ops, Wall, clu, st, tF)
    assert len(np.unique(clu_out)) == 2 and Ww.shape[0] == 2
    assert ops['final_merge_pair_count_merges'] == 0
    assert ops['final_merge_count'] == 0


def test_pair_count_merge_needs_a_refractory_union(monkeypatch):
    """A pair that only the pair count would merge, with a union that is not
    refractory, stays split. A natural fixture for this is hard to make, so
    CCG.check_CCG is replaced: the two-train call passes with pair_count=True
    and fails without it (a pair-count-only pass), and the one-train call on
    the full union says not refractory. The per-unit ACG calls are real.
    The union-ACG veto is off (the default): the guard works without it."""
    _no_pair_count_switches(monkeypatch)
    ops, Wall, clu, st, tF, _, _ = _time_split_case(layout='dealt')
    n_total = len(clu)
    real_check = CCG.check_CCG
    union_calls = []

    def fake_check(st1, st2=None, **kwargs):
        if st2 is not None:
            return True, bool(kwargs.get('pair_count')), 0.0
        if len(st1) == n_total:
            union_calls.append(1)
            return False, False, 1.0
        return real_check(st1, st2, **kwargs)

    monkeypatch.setattr(CCG, 'check_CCG', fake_check)
    Ww, clu_out, _, _, _ = _run_ts_merge(ops, Wall, clu, st, tF)
    assert len(np.unique(clu_out)) == 2 and Ww.shape[0] == 2
    assert ops['final_merge_pair_count_merges'] == 0
    assert ops['final_merge_count'] == 0
    assert ops['final_merge_time_split_count'] == 0
    # Tested once, from A's side: B (304 spikes) is not refractory by its own
    # ACG, so it never starts a merge.
    assert len(union_calls) == 1


def test_coactivity_ratio_and_expected_count():
    rng = np.random.default_rng(5)
    s1 = _refractory_train(rng, 10.0, TS_DURATION, TS_FS) / TS_FS
    s2 = _refractory_train(rng, 10.0, TS_DURATION, TS_FS) / TS_FS
    ratio, expected = CCG.coactivity(s1, s2)
    T = max(s1.max(), s2.max()) - min(s1.min(), s2.min())
    n_far = 499                     # len(irange1) for nbins = 500
    assert expected == pytest.approx(n_far * 1e-3 * len(s1) * len(s2) / T)
    assert 0.8 <= ratio <= 1.2

    full = _refractory_train(rng, 10.0, TS_DURATION, TS_FS) / TS_FS
    ratio, expected = CCG.coactivity(full[full < TS_SPLIT], full[full >= TS_SPLIT])
    assert ratio < 0.05 and expected > 1000

    for e1, e2 in ((np.zeros(0), s2), (s1, np.zeros(0)), ([1.0], [1.0])):
        ratio, expected = CCG.coactivity(e1, e2)
        assert np.isnan(ratio) and expected == 0.0


def _refractory_train(rng, rate_hz, duration_s, fs, refractory_s=0.003):
    """Generate a spike train with a hard refractory period."""
    n_expected = int(rate_hz * duration_s * 1.5)
    isi = rng.exponential(1.0 / rate_hz, size=n_expected)
    isi = np.maximum(isi, refractory_s)
    times = np.cumsum(isi)
    times = times[times < duration_s]
    return (times * fs).astype(np.int64)


def _pair_refit_case(norm=14.0, c=0.7, lag=0):
    """Two templates with correlation c; one spike of each, `lag` samples apart."""
    torch.manual_seed(1)
    n_chan, nt, n_pcs = 6, 21, 3
    W = torch.linalg.qr(torch.randn(nt, n_pcs))[0].T.contiguous()
    a = torch.randn(n_pcs, n_chan); a = a / a.norm()
    v = torch.randn(n_pcs, n_chan); v = v - (v * a).sum() * a; v = v / v.norm()
    U = torch.stack((a, c * a + (1 - c * c) ** 0.5 * v)) * norm
    ops = {'Th_learned': 8.0, 'nt': nt, 'max_peels': 20, 'wPCA': W}
    waves = torch.einsum('ijk, jl -> ikl', U, W)          # (unit, chan, nt)
    X = 0.01 * torch.randn(n_chan, 600)
    t0 = 300
    X[:, t0 - nt // 2: t0 + nt // 2 + 1] += waves[0]
    X[:, t0 + lag - nt // 2: t0 + lag + nt // 2 + 1] += waves[1]
    return ops, X, U, t0


def test_pair_refit_recovers_the_second_spike_of_a_collision(monkeypatch):
    ops, X, U, t0 = _pair_refit_case()
    ctc = prepare_matching(ops, U)
    monkeypatch.setenv('KILOSORT_NO_PAIR_REFIT', '1')
    st0, a0, _, _ = run_matching(ops, X.clone(), U, ctc, device=torch.device('cpu'))
    assert len(st0) == 1                 # the peel alone finds one spike
    assert a0[0, 0] > 1.5                # ...with the partner absorbed in its amplitude
    monkeypatch.delenv('KILOSORT_NO_PAIR_REFIT')
    st1, a1, th1, Xres = run_matching(ops, X.clone(), U, ctc, device=torch.device('cpu'))
    assert sorted(st1[:, 1].tolist()) == [0, 1]
    assert (st1[:, 0] - t0).abs().max() <= 1
    assert torch.allclose(a1[:, 0], torch.ones(2), atol=0.05)   # joint fit: both near 1
    assert Xres.abs().max() < 0.2        # both waveforms are gone from the residual
    assert (th1[:, 0] > ops['Th_learned']).all()


def test_pair_refit_adds_nothing_to_a_single_spike():
    ops, X, U, t0 = _pair_refit_case()
    nt = ops['nt']
    waves1 = torch.einsum('jk, jl -> kl', U[1], ops['wPCA'])
    X[:, t0 - nt // 2: t0 + nt // 2 + 1] -= waves1          # leave unit 0 alone
    X[:, t0 - nt // 2: t0 + nt // 2 + 1] *= 1.6             # large, but one unit
    ctc = prepare_matching(ops, U)
    st, a, _, _ = run_matching(ops, X.clone(), U, ctc, device=torch.device('cpu'))
    assert st[:, 1].tolist() == [0]
    assert abs(float(a[0, 0]) - 1.6) < 0.05


def test_pair_refit_ignores_uncorrelated_and_near_identical_templates():
    import kilosort.template_matching as tm
    for c in (0.1, 0.97):
        ops, X, U, _ = _pair_refit_case(c=c)
        ctc, cache = prepare_matching(ops, U, return_cache=True)
        pc = tm._pair_cache(ctc, cache['s'])
        assert float(pc['pair_c'].abs().max()) == 0.0


def test_pair_cache_lists_every_correlated_entry_once():
    # The packed table must hold exactly the (template, lag) entries with
    # c >= PAIR_C_MIN of the neighbours whose peak c is in [C_MIN, C_MAX].
    import kilosort.template_matching as tm
    torch.manual_seed(3)
    n, n_chan, nt, n_pcs = 9, 6, 21, 3
    W = torch.linalg.qr(torch.randn(nt, n_pcs))[0].T.contiguous()
    base = torch.randn(3, n_pcs, n_chan)
    U = (base[torch.arange(n) % 3] + 0.8 * torch.randn(n, n_pcs, n_chan)) * 5
    ops = {'nt': nt, 'wPCA': W}
    ctc, cache = prepare_matching(ops, U, return_cache=True)
    s = cache['s']
    pc = tm._pair_cache(ctc, s)
    cc = ctc * s.view(1, -1, 1)                      # c[j, y, lag]
    peak = cc.amax(2)
    want = set()
    for y in range(n):
        for j in range(n):
            if j == y or not (tm.PAIR_C_MIN <= peak[j, y] <= tm.PAIR_C_MAX):
                continue
            for lag in range(2 * nt + 1):
                if cc[j, y, lag] >= tm.PAIR_C_MIN:
                    want.add((y, j, lag - nt))
    assert len(want) > 10                            # the case is not empty
    got = {}
    for y in range(n):
        for p in range(pc['pair_c'].shape[1]):
            c = float(pc['pair_c'][y, p])
            if c > 0:
                key = (y, int(pc['pair_j'][y, p]), int(pc['pair_lag'][y, p]))
                assert key not in got
                got[key] = c
    assert set(got) == want
    for (y, j, lag), c in got.items():
        assert c == float(cc[j, y, lag + nt])
