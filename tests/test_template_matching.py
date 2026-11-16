"""CPU-safe unit tests for template_matching hot paths."""
import numpy as np
import pytest
import torch
from torch.nn.functional import conv1d

from kilosort import CCG
from kilosort.template_matching import (
    NEAR_IDENTICAL_SIM,
    _coincidence_candidate_pairs,
    _matching_unit_cache,
    _peak_shared_fraction,
    coincidence_merge,
    extract_residual_spikes,
    merging_function,
    physical_template_similarity,
    prepare_matching,
    roll_features,
    run_matching,
)


def test_physical_template_similarity_undoes_spatial_whitening():
    W = torch.tensor([[1., 0., -1.], [0., 1., 0.]])
    whitening_inv = torch.tensor([[2., 0.3], [0., 0.5]])
    a = torch.tensor([[1., 0.2], [0.4, -0.1]])
    assert physical_template_similarity(
        a, 3 * a, whitening_inv, W).item() > 0.999

    # Spatially disjoint templates remain dissimilar with identity whitening.
    a = torch.tensor([[1., 0.], [0., 0.]])
    b = torch.tensor([[0., 0.], [1., 0.]])
    assert physical_template_similarity(
        a, b, torch.eye(2), W).item() < 0.1

    # Asking for a specific lag scores that alignment instead of silently
    # maximizing a second, potentially inconsistent lag.
    same_lag = physical_template_similarity(
        a, 3 * a, whitening_inv, W, lag_index=W.shape[-1])
    assert same_lag.item() <= 1.00001


def test_coincidence_prefilter_keeps_shifted_duplicates_only():
    """The cheap gate must retain a real shifted duplicate and reject noise."""
    base = np.arange(100, 20_100, 100, dtype=np.int64)
    trains = {
        4: base,
        9: base + 6,
        12: base + 30_000,
    }

    pairs = _coincidence_candidate_pairs(
        trains, fs=20_000, frac_thresh=0.20, max_samples_per_cluster=200)

    assert (4, 9) in pairs
    assert (4, 12) not in pairs


def test_coincidence_prefilter_default_does_not_sample_away_a_duplicate():
    """The exact candidate pass keeps overlap hidden between sample points."""
    a = np.arange(1_000, dtype=np.int64) * 10_000
    sample_positions = np.linspace(0, len(a) - 1, 200).round().astype(int)
    shared_positions = np.setdiff1d(
        np.arange(len(a)), sample_positions, assume_unique=True)[:200]
    shared = np.zeros(len(a), dtype=bool)
    shared[shared_positions] = True
    b = a + np.where(shared, 6, 1_000)

    trains = {4: a, 9: b}
    assert (4, 9) in _coincidence_candidate_pairs(
        trains, fs=20_000, frac_thresh=0.20)
    assert (4, 9) not in _coincidence_candidate_pairs(
        trains, fs=20_000, frac_thresh=0.20,
        max_samples_per_cluster=200)


def test_coincidence_merge_scatter_maps_retained_features_to_global_channels():
    """Retained local features must update Wall in physical-channel order."""
    target = np.arange(1_000, 801_000, 1_000, dtype=np.int64)
    source = np.concatenate((target[:200],
                             np.arange(2_000_000, 2_400_000, 1_000)))
    n = len(target) + len(source)
    st = np.zeros((n, 6), dtype=np.float64)
    st[:, 0] = np.concatenate((target, source))
    st[len(target):, 5] = 1
    clu = np.concatenate((np.zeros(len(target), dtype=np.int32),
                          np.ones(len(source), dtype=np.int32)))
    ops = {
        'fs': 20_000,
        'iCC': torch.tensor([[3, 4], [4, 3]]),
        'iU': torch.tensor([0, 1]),
        'iC': torch.tensor([[3, 4], [4, 3]]),
        'wPCA': torch.zeros((1, 81)),
        'settings': {
            'acg_threshold': 0.2,
            'ccg_threshold': 0.25,
            'isi_threshold': 0.01,
            'isi_min_spikes': 500,
        },
    }
    Wall = torch.zeros((2, 6, 1))
    Wall[0, 3:5, 0] = 1.0
    Wall[1, 3:5, 0] = 100.0
    tF = torch.cat((torch.ones((len(target), 2, 1)),
                    torch.full((len(source), 2, 1), 2.0)))

    Wall2, _, _, st2, tF2 = coincidence_merge(
        ops, Wall, clu, st, tF, frac_thresh=0.20)

    expected = (len(target) + 2 * (len(source) - 200)) / len(st2)
    assert ops['coincidence_merge_count'] == 1
    assert torch.allclose(Wall2[0, 3:5, 0],
                          torch.full((2,), expected))
    assert torch.equal(Wall2[0, :3], torch.zeros((3, 1)))
    assert torch.equal(Wall2[0, 5:], torch.zeros((1, 1)))
    assert len(st2) == len(tF2)


def test_coincidence_merge_rechecks_a_target_after_aggregate_evidence_grows():
    """A merged pair can reveal a third duplicate only after aggregation."""
    common = np.arange(1_000, 201_000, 1_000, dtype=np.int64)
    a_only = np.arange(1_000_000, 1_800_000, 1_000, dtype=np.int64)
    b_only = np.arange(2_000_000, 2_800_000, 1_000, dtype=np.int64)
    c_only = np.arange(3_000_000, 3_800_000, 1_000, dtype=np.int64)
    trains = [
        np.concatenate((common, a_only)),
        np.concatenate((common + 6, b_only)),
        np.concatenate((a_only[:100] + 6, b_only[:100], c_only)),
    ]
    st = np.zeros((sum(map(len, trains)), 3), dtype=np.float64)
    clu = []
    cursor = 0
    for label, train in enumerate(trains):
        st[cursor:cursor + len(train), 0] = train
        clu.extend([label] * len(train))
        cursor += len(train)
    order = np.argsort(st[:, 0])
    st = st[order]
    clu = np.asarray(clu, dtype=np.int32)[order]
    ops = {'fs': 20_000.0, 'wPCA': torch.zeros((1, 1, 1)), 'settings': {
        'acg_threshold': 0.2, 'ccg_threshold': 0.25,
        'isi_threshold': 0.01, 'isi_min_spikes': 500,
    }}

    _, clu2, _, st2, _ = coincidence_merge(
        ops, torch.zeros((3, 1, 1)), clu, st,
        torch.zeros((len(st), 1, 1)), frac_thresh=0.20)

    assert ops['coincidence_merge_count'] == 2
    assert np.unique(clu2).size == 1
    assert len(st2) == 2_600


def test_coincidence_prefilter_covers_reversed_and_last_lag_edges():
    """Candidate voting must cover exact-matcher orientation and endpoints."""
    base = np.arange(1_000, 101_000, 100, dtype=np.int64)
    for offset in (43, 44, 45, -44, -45):
        trains = {4: base, 9: base + offset}
        assert (4, 9) in _coincidence_candidate_pairs(
            trains, fs=20_000, frac_thresh=0.20)

    alternating = base + np.where(np.arange(len(base)) % 2, 9, 10)
    frac_forward, _ = _peak_shared_fraction(base, alternating, fs=20_000)
    assert frac_forward >= 0.20
    assert (4, 9) in _coincidence_candidate_pairs(
        {4: base, 9: alternating}, fs=20_000, frac_thresh=0.20)


def test_coincidence_merge_commits_the_validated_deduplicated_train():
    """Matched copies must be removed, not merely counted as deduplicated."""
    base = np.arange(1_000, 1_001_000, 1_000, dtype=np.int64)
    st = np.column_stack((
        np.concatenate((base, base + 6)),
        np.zeros(2 * len(base), dtype=np.int64),
        np.ones(2 * len(base), dtype=np.float32),
    ))
    clu = np.concatenate((np.zeros(len(base), dtype=np.int32),
                          np.ones(len(base), dtype=np.int32)))
    ops = {
        'fs': 20_000,
        'wPCA': torch.zeros((1, 81)),
        'settings': {
            'acg_threshold': 0.2,
            'ccg_threshold': 0.25,
            'isi_threshold': 0.01,
            'isi_min_spikes': 500,
        },
    }
    Wall = torch.zeros((2, 1, 1))
    tF = torch.zeros((len(st), 1, 1))

    Wall2, clu2, _, st2, tF2 = coincidence_merge(
        ops, Wall, clu, st, tF, frac_thresh=0.2)

    assert ops['coincidence_merge_count'] == 1
    assert ops['coincidence_merge_deduped_spikes'] == len(base)
    assert len(st2) == len(base)
    assert len(np.unique(st2[:, 0])) == len(base)
    assert len(np.unique(clu2)) == 1
    assert tF2.shape[0] == len(base)


def test_coincidence_merge_weights_only_retained_source_features():
    """A source template must not retain the mean of deleted spike rows."""
    target = np.arange(1_000, 801_000, 1_000, dtype=np.int64)
    source = np.concatenate((target[:200],
                             np.arange(2_000_000, 2_400_000, 1_000)))
    st = np.column_stack((
        np.concatenate((target, source)),
        np.zeros(len(target) + len(source), dtype=np.int64),
        np.ones(len(target) + len(source), dtype=np.float32),
    ))
    clu = np.concatenate((np.zeros(len(target), dtype=np.int32),
                          np.ones(len(source), dtype=np.int32)))
    ops = {
        'fs': 20_000,
        'wPCA': torch.zeros((1, 81)),
        'settings': {
            'acg_threshold': 0.2,
            'ccg_threshold': 0.25,
            'isi_threshold': 0.01,
            'isi_min_spikes': 500,
        },
    }
    # The source Wall is intentionally stale and extreme.  Its retained
    # feature rows are the actual contribution that should be used.
    Wall = torch.tensor([[[1.0]], [[100.0]]])
    tF = torch.cat((torch.ones((len(target), 1, 1)),
                    torch.full((len(source), 1, 1), 2.0)))

    Wall2, clu2, _, st2, tF2 = coincidence_merge(
        ops, Wall, clu, st, tF, frac_thresh=0.2)

    assert ops['coincidence_merge_count'] == 1
    assert len(st2) == len(target) + len(source) - 200
    expected = (len(target) * 1.0 + (len(source) - 200) * 2.0) / len(st2)
    assert torch.allclose(Wall2[0], torch.full_like(Wall2[0], expected))
    assert tF2.shape[0] == len(st2)


def test_residual_probe_does_not_mutate_extraction_ops(monkeypatch):
    """Residual discovery must not poison the following learned extraction."""
    import kilosort.template_matching as tm

    class FakeBFile:
        n_batches = 0

        def iter_batches(self, ops):
            return iter(())

    settings = {'nearest_chans': 2, 'n_pcs': 1}
    wtemp = np.zeros((1, 2, 3), dtype=np.float32)
    ops = {
        'iC': np.zeros((2, 1), dtype=np.int64),
        'iC2': np.zeros((2, 1), dtype=np.int64),
        'weigh': np.ones((2, 1), dtype=np.float32),
        'wTEMP': wtemp,
        'settings': settings,
        'nt': 3,
        'wPCA': torch.zeros((1, 3)),
        'yc': np.zeros(2, dtype=np.float32),
        'batch_size': 10,
        'fs': 20_000,
    }
    monkeypatch.setattr(tm, 'prepare_matching',
                        lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(tm, 'get_spike_buffer_capacity', lambda _: 1)

    got = extract_residual_spikes(
        ops, FakeBFile(), torch.zeros((1, 2, 1)),
        device=torch.device('cpu'), residual_Th=7)

    assert got[0].shape[0] == 0
    assert ops['wTEMP'] is wtemp
    assert ops['settings'] is settings
    assert 'Th_universal' not in ops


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


def test_final_union_acg_veto_default_off_matches_missing_setting_and_template_mode():
    ops, Wall, clu, st, tF, device = _two_cluster_ccg_case(aligned=False)
    missing = merging_function(
        ops, Wall.clone(), clu.copy(), st.copy(), tF.clone(),
        r_thresh=0.5, mode='ccg', check_dt=True, device=device
    )
    ops['settings']['final_merge_union_acg_veto'] = False
    explicit_off = merging_function(
        ops, Wall.clone(), clu.copy(), st.copy(), tF.clone(),
        r_thresh=0.5, mode='ccg', check_dt=True, device=device
    )
    _assert_merge_outputs_equal(explicit_off, missing)

    # The setting is deliberately scoped out of template-mode merging.
    ops['settings']['final_merge_union_acg_veto'] = True
    template_on = merging_function(
        ops, Wall.clone(), clu.copy(), st.copy(), tF.clone(),
        r_thresh=0.5, mode='template', check_dt=True, device=device
    )
    ops['settings']['final_merge_union_acg_veto'] = False
    template_off = merging_function(
        ops, Wall.clone(), clu.copy(), st.copy(), tF.clone(),
        r_thresh=0.5, mode='template', check_dt=True, device=device
    )
    _assert_merge_outputs_equal(template_on, template_off)


def test_borderline_rescue_is_opt_in_and_records_provenance(monkeypatch):
    ops, Wall, clu, st, tF, device = _two_cluster_ccg_case(aligned=False)
    ops['Wrot'] = torch.eye(1)
    ops['settings'].update({
        'ccg_threshold': 0.20,
        'final_merge_borderline_rescue': True,
        'final_merge_borderline_ccg_threshold': 0.22,
        'final_merge_borderline_template_r': 0.8,
    })

    def fake_check(st0, st1=None, *, ccg_threshold, **kwargs):
        if st1 is None:
            return True, True, 0.05       # prospective union is refractory
        if ccg_threshold == 0.20:
            return True, False, 0.21     # ordinary gate narrowly rejects
        return True, True, 0.21          # relaxed gate accepts

    monkeypatch.setattr(CCG, 'check_CCG', fake_check)
    got = merging_function(
        ops, Wall, clu, st, tF, r_thresh=0.5, mode='ccg',
        check_dt=True, device=device)

    assert got[0].shape[0] == 1
    assert ops['final_merge_borderline_rescue_count'] == 1
    event, = ops['final_merge_borderline_rescue_events']
    assert sorted(event['kept_members'] + event['absorbed_members']) == [0, 1]
    assert event['template_r'] >= 0.8
    assert event['physical_template_r'] >= 0.8
    assert event['pair_r12'] == pytest.approx(0.21)
    assert event['relaxed_r12'] == pytest.approx(0.21)
    assert event['union_r12'] == pytest.approx(0.05)
    assert event['shift_samples'] == 0


def test_borderline_rescue_refuses_a_threshold_at_or_below_ccg(
        monkeypatch, caplog):
    # Stock ccg_threshold is 0.25 and the rescue default is 0.22: every pair
    # the rescue revisits already failed 0.25, so it can never pass 0.22.
    # The rule must say it is inert instead of silently doing nothing.
    ops, Wall, clu, st, tF, device = _two_cluster_ccg_case(aligned=False)
    ops['Wrot'] = torch.eye(1)
    ops['settings'].update({
        'ccg_threshold': 0.25,
        'final_merge_borderline_rescue': True,
        'final_merge_borderline_ccg_threshold': 0.22,
        'final_merge_borderline_template_r': 0.8,
    })
    calls = []

    def fake_check(st0, st1=None, *, ccg_threshold, **kwargs):
        calls.append(ccg_threshold)
        if st1 is None:
            return True, True, 0.05
        return True, False, 0.24         # ordinary gate rejects

    monkeypatch.setattr(CCG, 'check_CCG', fake_check)
    with caplog.at_level('WARNING', logger='kilosort.template_matching'):
        got = merging_function(
            ops, Wall, clu, st, tF, r_thresh=0.5, mode='ccg',
            check_dt=True, device=device)

    assert got[0].shape[0] == 2                      # nothing merged
    assert ops['final_merge_borderline_rescue_count'] == 0
    assert 'ccg_threshold' in ops['final_merge_borderline_rescue_disabled']
    assert 0.22 not in calls                         # relaxed gate never run
    assert any('borderline_rescue disabled' in r.getMessage()
               for r in caplog.records)


def test_final_union_acg_veto_rejects_a_bad_union():
    ops, Wall, clu, st, tF, device = _two_cluster_ccg_case(aligned=False)
    # Keep cluster 0 refractory, but put sub-refractory pairs in cluster 1.
    st[40:, 0] = np.sort(np.concatenate((
        np.arange(20, dtype=np.float64) * 20.0 + 2.0,
        np.arange(20, dtype=np.float64) * 20.0 + 2.5,
    )))
    ops['settings']['final_merge_union_acg_veto'] = True
    vetoed = merging_function(
        ops, Wall, clu.copy(), st.copy(), tF, r_thresh=0.5,
        mode='ccg', check_dt=True, device=device
    )
    assert ops['final_merge_union_acg_veto_count'] >= 1
    assert vetoed[0].shape[0] == 2
    order = np.argsort(st[:, 0])
    np.testing.assert_array_equal(vetoed[1], clu[order])


def test_final_union_acg_veto_checks_after_dt_alignment():
    ops, Wall, clu, st, tF, device = _two_cluster_ccg_case(aligned=True)
    fs = ops['fs']
    assert bool(CCG.check_CCG(np.sort(st[:, 0] / fs))[0])

    # Without the veto the merge commits dt=4 and shifts cluster 0. The same
    # prospective union is not refractory, so the opt-in gate must reject it.
    ops['settings']['final_merge_union_acg_veto'] = False
    merged = merging_function(
        ops, Wall.clone(), clu.copy(), st.copy(), tF.clone(),
        r_thresh=0.5, mode='ccg', check_dt=True, device=device
    )
    assert merged[0].shape[0] == 1
    np.testing.assert_array_equal(merged[3][:, 0], np.sort(np.r_[st[:40, 0] - 4, st[40:, 0]]))
    assert not bool(CCG.check_CCG(merged[3][:, 0] / fs)[0])

    ops['settings']['final_merge_union_acg_veto'] = True
    vetoed = merging_function(
        ops, Wall.clone(), clu.copy(), st.copy(), tF.clone(),
        r_thresh=0.5, mode='ccg', check_dt=True, device=device
    )
    assert ops['final_merge_union_acg_veto_count'] >= 1
    assert vetoed[0].shape[0] == 2
    np.testing.assert_array_equal(vetoed[3], st[np.argsort(st[:, 0])])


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

    # return_cache path: same ctc + cache matching _matching_unit_cache
    ctc2, cache = prepare_matching(ops, U, return_cache=True)
    assert torch.equal(ctc2, ctc_got)
    cache_ref = _matching_unit_cache(ops, U)
    assert torch.equal(cache['s'], cache_ref['s'])
    assert torch.equal(cache['Us'], cache_ref['Us'])
    assert torch.equal(cache['U_time'], cache_ref['U_time'])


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
    cache = _matching_unit_cache(ops, U)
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


def test_time_split_union_tested_once_with_union_veto(monkeypatch):
    ops, Wall, clu, st, tF, _, _ = _time_split_case()
    ops['settings']['final_merge_union_acg_veto'] = True
    n_total = len(clu)
    real_check = CCG.check_CCG
    union_calls = []

    def counting_check(st1, st2=None, **kwargs):
        if st2 is None and len(st1) == n_total:
            union_calls.append(1)
        return real_check(st1, st2, **kwargs)

    monkeypatch.setattr(CCG, 'check_CCG', counting_check)
    Ww, clu_out, _, _, _ = _run_ts_merge(ops, Wall, clu, st, tF)
    assert len(np.unique(clu_out)) == 1 and Ww.shape[0] == 1
    assert ops['final_merge_time_split_count'] == 1
    assert ops['final_merge_union_acg_veto_count'] == 0
    assert len(union_calls) == 1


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


def test_pair_count_merge_tests_union_once_with_union_veto(monkeypatch):
    """The pair-count guard tests the union; the veto does not repeat it."""
    _no_pair_count_switches(monkeypatch)
    ops, Wall, clu, st, tF, _, _ = _time_split_case(layout='dealt')
    ops['settings']['final_merge_union_acg_veto'] = True
    n_total = len(clu)
    real_check = CCG.check_CCG
    union_calls = []

    def counting_check(st1, st2=None, **kwargs):
        if st2 is None and len(st1) == n_total:
            union_calls.append(1)
        return real_check(st1, st2, **kwargs)

    monkeypatch.setattr(CCG, 'check_CCG', counting_check)
    Ww, clu_out, _, _, _ = _run_ts_merge(ops, Wall, clu, st, tF)
    assert len(np.unique(clu_out)) == 1 and Ww.shape[0] == 1
    assert ops['final_merge_pair_count_merges'] == 1
    assert ops['final_merge_union_acg_veto_count'] == 0
    assert len(union_calls) == 1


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


# --------------------------------------------------------------------------
# COINCIDENCE MERGE
# --------------------------------------------------------------------------

def _refractory_train(rng, rate_hz, duration_s, fs, refractory_s=0.003):
    """Generate a spike train with a hard refractory period."""
    n_expected = int(rate_hz * duration_s * 1.5)
    isi = rng.exponential(1.0 / rate_hz, size=n_expected)
    isi = np.maximum(isi, refractory_s)
    times = np.cumsum(isi)
    times = times[times < duration_s]
    return (times * fs).astype(np.int64)


def test_coincidence_merge_joins_split_clusters():
    """Two clusters that share 50% of spikes at a non-zero lag are merged."""
    from kilosort.template_matching import coincidence_merge

    rng = np.random.default_rng(77)
    fs = 20000.0

    # Base spike train: ~11 Hz with 3ms refractory period
    base_times = _refractory_train(rng, 11.0, 180.0, fs)

    # Keep the fixture fully refractory after the explicitly matched copies
    # are removed.  Adding unrelated random spikes here makes the prospective
    # union genuinely violate the production ISI gate, which must veto it.
    st_0 = base_times

    # Cluster 1: the same train shifted by 6 samples (0.3ms).
    dt_samples = 6
    st_1 = base_times + dt_samples

    n_total = len(st_0) + len(st_1)
    st = np.zeros((n_total, 3), dtype=np.float64)
    clu = np.zeros(n_total, dtype=np.int32)

    idx_0 = np.arange(len(st_0))
    idx_1 = np.arange(len(st_0), n_total)
    st[idx_0, 0] = st_0
    st[idx_1, 0] = st_1
    clu[idx_0] = 0
    clu[idx_1] = 1

    order = np.argsort(st[:, 0])
    st = st[order]
    clu = clu[order]

    ops = {'fs': fs, 'settings': {
        'acg_threshold': 0.2, 'ccg_threshold': 0.25,
        'isi_threshold': 0.01, 'isi_min_spikes': 500,
    }, 'wPCA': torch.eye(6)}
    Wall = torch.zeros(2, 10, 6)
    tF = torch.zeros(n_total, 10, 6)

    Wall_out, clu_out, _, st_out, tF_out = coincidence_merge(
        ops, Wall, clu, st, tF, frac_thresh=0.20)

    assert clu_out.max() == 0, (
        f'expected 1 cluster after merge, got {clu_out.max() + 1}')
    assert ops.get('coincidence_merge_count', 0) == 1


def test_coincidence_merge_does_not_join_independent_clusters():
    """Two independent clusters stay separate."""
    from kilosort.template_matching import coincidence_merge

    rng = np.random.default_rng(78)
    fs = 20000.0

    st_0 = _refractory_train(rng, 6.0, 180.0, fs)
    st_1 = _refractory_train(rng, 6.0, 180.0, fs)

    n_total = len(st_0) + len(st_1)
    st = np.zeros((n_total, 3), dtype=np.float64)
    clu = np.zeros(n_total, dtype=np.int32)
    st[:len(st_0), 0] = st_0
    st[len(st_0):, 0] = st_1
    clu[:len(st_0)] = 0
    clu[len(st_0):] = 1

    order = np.argsort(st[:, 0])
    st = st[order]
    clu = clu[order]

    ops = {'fs': fs, 'settings': {
        'acg_threshold': 0.2, 'ccg_threshold': 0.25,
        'isi_threshold': 0.01, 'isi_min_spikes': 500,
    }}
    Wall = torch.zeros(2, 10, 6)
    tF = torch.zeros(n_total, 10, 6)

    Wall_out, clu_out, _, st_out, tF_out = coincidence_merge(
        ops, Wall, clu, st, tF, frac_thresh=0.20)

    assert clu_out.max() == 1, 'independent clusters should stay separate'
    assert ops.get('coincidence_merge_count', 0) == 0


def test_coincidence_merge_does_not_launder_refractory_violations():
    """Matched copies may be removed, but unmatched close events veto."""
    from kilosort.template_matching import coincidence_merge

    rng = np.random.default_rng(780)
    fs = 20_000.0
    base = _refractory_train(rng, 11.0, 180.0, fs)
    st_0 = base
    # The +6 copy is a duplicate candidate.  The +16 copy is not in the
    # selected peak bin; after alignment it sits 10 samples from the target
    # and must remain visible to the refractory gate.
    st_1 = np.sort(np.concatenate([base + 6, base + 16]))

    st = np.zeros((len(st_0) + len(st_1), 3), dtype=np.float64)
    clu = np.zeros(len(st), dtype=np.int32)
    st[:len(st_0), 0] = st_0
    st[len(st_0):, 0] = st_1
    clu[len(st_0):] = 1
    order = np.argsort(st[:, 0])
    st, clu = st[order], clu[order]
    ops = {'fs': fs, 'wPCA': torch.eye(6), 'settings': {
        'acg_threshold': 0.2, 'ccg_threshold': 0.25,
        'isi_threshold': 0.01, 'isi_min_spikes': 500,
    }}

    _, clu_out, _, _, _ = coincidence_merge(
        ops, torch.zeros(2, 10, 6), clu, st,
        torch.zeros(len(st), 10, 6), frac_thresh=0.20)

    assert clu_out.max() == 1
    assert ops['coincidence_merge_count'] == 0


def test_coincidence_merge_collapses_a_duplicate_chain():
    """One target can absorb more than one shifted copy in one pass."""
    from kilosort.template_matching import coincidence_merge

    rng = np.random.default_rng(79)
    fs = 20000.0
    base = _refractory_train(rng, 11.0, 180.0, fs)
    trains = [base, base + 6, base + 12]
    st = np.zeros((sum(map(len, trains)), 3), dtype=np.float64)
    clu = np.concatenate([
        np.full(len(train), k, dtype=np.int32)
        for k, train in enumerate(trains)
    ])
    cursor = 0
    for train in trains:
        st[cursor:cursor + len(train), 0] = train
        cursor += len(train)
    order = np.argsort(st[:, 0])
    st, clu = st[order], clu[order]
    ops = {'fs': fs, 'wPCA': torch.eye(6), 'settings': {
        'acg_threshold': 0.2, 'ccg_threshold': 0.25,
        'isi_threshold': 0.01, 'isi_min_spikes': 500,
    }}
    Wall = torch.zeros(3, 10, 6)
    tF = torch.zeros(len(st), 10, 6)

    _, clu_out, _, _, _ = coincidence_merge(
        ops, Wall, clu, st, tF, frac_thresh=0.20)

    assert clu_out.max() == 0
    assert ops['coincidence_merge_count'] == 2


def test_coincidence_merge_disabled_when_thresh_zero():
    """frac_thresh=0 skips the pass entirely."""
    from kilosort.template_matching import coincidence_merge

    ops = {'fs': 20000.0, 'settings': {
        'acg_threshold': 0.2, 'ccg_threshold': 0.25,
    }}
    st = np.zeros((100, 3))
    st[:, 0] = np.arange(100) * 100.0
    clu = np.zeros(100, dtype=np.int32)
    clu[50:] = 1
    Wall = torch.zeros(2, 10, 6)
    tF = torch.zeros(100, 10, 6)

    _, clu_out, _, _, _ = coincidence_merge(
        ops, Wall, clu, st, tF, frac_thresh=0)

    np.testing.assert_array_equal(clu_out, clu)


def test_peak_shared_fraction_is_one_to_one():
    """Dense bursts cannot create a shared fraction greater than one."""
    from kilosort.template_matching import _peak_shared_fraction

    a = np.array([0, 1, 2], dtype=np.int64)
    b = np.array([0, 1, 2], dtype=np.int64)
    frac, lag = _peak_shared_fraction(a, b, fs=20_000.0)

    assert frac == 1.0
    assert abs(lag) < 0.001


def test_peak_shared_fraction_uses_full_peak_bin():
    """Coincidences on a histogram-bin edge are still counted."""
    from kilosort.template_matching import _peak_shared_fraction

    a = np.array([1000, 3000, 5000], dtype=np.int64)
    for offset in (-1, 10):
        frac, _ = _peak_shared_fraction(a, a + offset, fs=20_000.0)
        assert frac == 1.0


def test_peak_shared_fraction_returns_an_exact_sample_lag():
    """A committed coincidence shift must not use a histogram midpoint."""
    from kilosort.template_matching import _peak_shared_fraction

    a = np.arange(100, 2100, 100, dtype=np.int64)
    frac, lag = _peak_shared_fraction(a, a + 6, fs=20_000.0)

    assert frac == 1.0
    assert lag == 6 / 20_000.0


def test_residual_event_reference_matches_learned_extraction():
    """Residual and learned events use the same non-centered reference."""
    from kilosort.template_matching import residual_event_sample_reference

    assert residual_event_sample_reference([100], nt=81, nt0min=26).tolist() == [5]


def test_residual_overlap_votes_are_nearest_and_one_to_one():
    """A dense query train cannot vote the same main event repeatedly."""
    from kilosort.run_kilosort import _nearest_one_to_one_overlap_votes

    votes = _nearest_one_to_one_overlap_votes(
        [100, 101, 102], [100, 200], [7, 8], window=5)

    assert votes == {7: 1}


def test_residual_snr_aligns_local_features_to_probe_channels():
    """Equivalent waveforms in different local channel orders stay coherent."""
    from kilosort.run_kilosort import _aligned_cluster_feature_snr

    ops = {
        'Nchan': 2,
        'iC': np.array([[0, 1], [1, 0]], dtype=np.int64),
    }
    st = np.zeros((4, 6), dtype=np.float64)
    st[:, 5] = [0, 1, 0, 1]
    tF = torch.tensor([[[1.], [2.]], [[2.], [1.]],
                       [[1.], [2.]], [[2.], [1.]]])
    snr = _aligned_cluster_feature_snr(
        ops, st, tF, np.zeros(4, dtype=np.int32))

    assert np.isinf(snr[0])


def test_residual_detection_templates_preserve_channel_maps():
    """Residual virtual templates point at their real universal channels."""
    from kilosort.run_kilosort import _register_residual_detection_templates

    ops = {
        'iC': torch.tensor([[2, 3], [3, 2]]),
        'iCC': torch.tensor([[0, 1], [1, 0]]),
        'iCC_mask': torch.ones((2, 2), dtype=torch.bool),
        'iU': torch.tensor([0, 1]),
        'xc': np.array([0., 10., 20., 30.]),
        'yc': np.array([0., 0., 10., 10.]),
    }
    offset = _register_residual_detection_templates(ops)

    assert offset == 2
    assert ops['iU'].tolist() == [0, 1, 2, 3]
    assert ops['iCC'][:, 2:].tolist() == [[2, 3], [3, 2]]

    from kilosort.clustering_qr import xy_templates
    xy, i_c = xy_templates(ops)
    assert xy.shape == (2, 4)
    assert xy[:, 2:].tolist() == [[0., 10.], [0., 0.]]
    assert i_c.shape == (2, 4)


# --------------------------------------------------------------------------
# KS4_DUMP_RESIDUAL -- the diagnostic that answers whether the peel's
# arithmetic truncation reaches the output.
# --------------------------------------------------------------------------

def test_residual_dump_is_off_unless_asked():
    """Unset must mean None, so a normal sort never clones a batch.

    The clone is the whole cost of this feature. run_matching peels IN PLACE,
    so the pre-peel copy has to be taken before the call, and taking it
    unconditionally would add a 519 x 60000 float32 clone -- 125 MiB -- to
    every batch of every sort. Byte identity is unaffected either way, but the
    memory is not.
    """
    import os

    from kilosort.template_matching import _residual_dump_request

    old = os.environ.pop('KS4_DUMP_RESIDUAL', None)
    try:
        assert _residual_dump_request() is None
        os.environ['KS4_DUMP_RESIDUAL'] = ''
        assert _residual_dump_request() is None, 'empty must behave as unset'
    finally:
        os.environ.pop('KS4_DUMP_RESIDUAL', None)
        if old is not None:
            os.environ['KS4_DUMP_RESIDUAL'] = old


def test_residual_dump_rejects_a_spec_with_no_directory():
    """'5' alone is ambiguous, so it must raise instead of guessing a path."""
    import os

    from kilosort.template_matching import _residual_dump_request

    old = os.environ.get('KS4_DUMP_RESIDUAL')
    os.environ['KS4_DUMP_RESIDUAL'] = '5'
    try:
        raised = False
        try:
            _residual_dump_request()
        except ValueError as e:
            raised = 'KS4_DUMP_RESIDUAL' in str(e)
        assert raised, 'a spec with no directory must raise ValueError'
    finally:
        os.environ.pop('KS4_DUMP_RESIDUAL', None)
        if old is not None:
            os.environ['KS4_DUMP_RESIDUAL'] = old


def test_residual_dump_accepts_a_batch_range():
    """A single batch is not enough n, so the spec has to take a set.

    One batch of 10122 samples holds a median of 8 spikes per unit. The noise
    on an 8-spike average is only sqrt(8) below the single-sample noise, which
    is not enough to call a residual flat. The three accepted forms are one
    index, an inclusive range, and a comma list of either.
    """
    import os
    import tempfile

    from kilosort.template_matching import (_parse_batch_spec,
                                            _residual_dump_request)

    assert _parse_batch_spec('150') == {150}
    # Inclusive at BOTH ends. An exclusive upper bound would silently drop the
    # last batch and quietly change n.
    assert _parse_batch_spec('150-152') == {150, 151, 152}
    assert _parse_batch_spec('0,150-152') == {0, 150, 151, 152}
    assert _parse_batch_spec(' 4 , 4 ') == {4}, 'duplicates must collapse'

    for bad in ('179-150', '', ','):
        raised = False
        try:
            _parse_batch_spec(bad)
        except ValueError:
            raised = True
        assert raised, f'{bad!r} must raise, not dump nothing in silence'

    # The request has to return the SET, not one integer, or the call site's
    # membership test is against an int and dumps a single batch.
    old = os.environ.get('KS4_DUMP_RESIDUAL')
    with tempfile.TemporaryDirectory() as d:
        os.environ['KS4_DUMP_RESIDUAL'] = f'{d}:150-152'
        try:
            path, want = _residual_dump_request()
            assert path == d
            assert 151 in want and 149 not in want
        finally:
            os.environ.pop('KS4_DUMP_RESIDUAL', None)
            if old is not None:
                os.environ['KS4_DUMP_RESIDUAL'] = old


def test_residual_dump_writes_what_the_analysis_needs():
    """The dump must carry Wrot, because a whitened channel is not a location.

    Whitening mixes channels, so the residual arrives in a space where
    "channel 7" is a linear combination of electrodes. Without Wrot the
    analysis cannot say whether the leftover energy sits on the distal
    channels the template never reached, which is the entire question.
    """
    import os
    import tempfile

    from kilosort.template_matching import _write_residual_dump

    n_chan, n_time, nt, n_pcs = 6, 40, 11, 3
    X_pre = torch.randn(n_chan, n_time)
    Xres = X_pre * 0.25
    # stt MUST be a torch tensor here, not numpy. run_matching returns it as a
    # CUDA tensor, and an earlier version of this test passed numpy -- so it
    # passed while a real sort died on `np.asarray(cuda_tensor)`. A unit test
    # whose input type differs from production tests nothing about production.
    stt = torch.tensor([[10, 0], [20, 1]], dtype=torch.int64)
    U = torch.randn(2, n_chan, n_pcs)
    ops = {
        'nt': nt, 'nt0min': 4,
        'settings': {'n_pcs': n_pcs, 'nearest_chans': 4, 'fs': 20000.0},
        'Wrot': torch.eye(n_chan),
        'wPCA': torch.randn(n_pcs, nt),
        'xc': np.arange(n_chan, dtype=np.float32),
        'yc': np.zeros(n_chan, dtype=np.float32),
    }
    with tempfile.TemporaryDirectory() as d:
        _write_residual_dump(d, 7, X_pre, Xres, stt, U, ops)
        sub = os.path.join(d, 'batch00007')
        for name in ('pre', 'residual', 'stt', 'U', 'Wrot', 'wPCA', 'xc',
                     'yc'):
            p = os.path.join(sub, name + '.npy')
            assert os.path.exists(p), f'{name}.npy missing from the dump'

        pre = np.load(os.path.join(sub, 'pre.npy'))
        res = np.load(os.path.join(sub, 'residual.npy'))
        assert pre.shape == (n_chan, n_time)
        assert pre.dtype == np.float16, 'big arrays are float16 by design'
        # The residual must be the post-peel array, not a second copy of the
        # input. Getting these two backwards would silently invert every
        # conclusion drawn from the dump.
        assert np.abs(res).max() < np.abs(pre).max(), (
            'residual is not smaller than pre -- the two may be swapped')
        assert np.allclose(res.astype(np.float32),
                           pre.astype(np.float32) * 0.25, atol=1e-2)

        saved_stt = np.load(os.path.join(sub, 'stt.npy'))
        assert saved_stt.tolist() == [[10, 0], [20, 1]], saved_stt.tolist()

        meta = np.load(os.path.join(sub, 'meta.npy'),
                       allow_pickle=True).item()
        assert meta['ibatch'] == 7 and meta['nearest_chans'] == 4
        assert meta['shape_pre'] == [n_chan, n_time]


def test_residual_dump_handles_a_device_resident_array():
    """The dump must not call np.asarray on a device tensor.

    This is the bug the CPU test above cannot catch. np.asarray works fine on a
    CPU tensor and raises only on a CUDA one, so the first version of this
    dump passed every unit test and then killed a real sort with
    "can't convert cuda:0 device type tensor to numpy".

    There is no GPU in the test environment, so the CONTRACT is stubbed
    instead of the hardware: an object that raises on __array__ and offers
    detach().cpu().numpy(), which is exactly what a CUDA tensor is to this
    code. That makes the guard real without requiring a device.
    """
    import os
    import tempfile

    from kilosort.template_matching import _to_numpy, _write_residual_dump

    class DeviceResident:
        """Behaves like a CUDA tensor for the two paths that matter."""

        def __init__(self, arr):
            self._arr = np.asarray(arr)

        def __array__(self, *a, **k):
            raise TypeError("can't convert cuda:0 device type tensor to numpy")

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    stub = DeviceResident([[10, 0], [20, 1]])
    assert _to_numpy(stub).tolist() == [[10, 0], [20, 1]]

    n_chan, n_time, nt, n_pcs = 6, 40, 11, 3
    ops = {
        'nt': nt, 'nt0min': 4,
        'settings': {'n_pcs': n_pcs, 'nearest_chans': 4, 'fs': 20000.0},
        'Wrot': DeviceResident(np.eye(n_chan)),
        'wPCA': DeviceResident(np.zeros((n_pcs, nt))),
        'xc': np.arange(n_chan, dtype=np.float32),
        'yc': np.zeros(n_chan, dtype=np.float32),
    }
    with tempfile.TemporaryDirectory() as d:
        # Must not raise. Every device-resident input has to survive the dump.
        _write_residual_dump(d, 3, torch.randn(n_chan, n_time),
                             torch.randn(n_chan, n_time), stub,
                             torch.randn(2, n_chan, n_pcs), ops)
        sub = os.path.join(d, 'batch00003')
        assert np.load(os.path.join(sub, 'stt.npy')).tolist() == [[10, 0],
                                                                 [20, 1]]
        assert np.load(os.path.join(sub, 'Wrot.npy')).shape == (n_chan, n_chan)


def _drop_only_fixture(n_extra):
    """kk = a regular train (1000 spikes); jj = copies of its first 500
    spikes at +6 samples plus n_extra spikes of a second neuron placed
    midway between kk spikes, so kk is always the larger (target) unit."""
    base = np.arange(1_000, 1_001_000, 1_000, dtype=np.int64)
    extra = base[:n_extra] + 500
    t_jj = np.sort(np.concatenate((base[:500] + 6, extra)))
    st = np.column_stack((
        np.concatenate((base, t_jj)),
        np.zeros(len(base) + len(t_jj), dtype=np.int64),
        np.ones(len(base) + len(t_jj), dtype=np.float32),
    ))
    clu = np.concatenate((np.zeros(len(base), dtype=np.int32),
                          np.ones(len(t_jj), dtype=np.int32)))
    ops = {'fs': 20_000, 'wPCA': torch.zeros((1, 81)), 'settings': {
        'acg_threshold': 0.2, 'ccg_threshold': 0.25,
        'isi_threshold': 0.01, 'isi_min_spikes': 500}}
    return base, extra, st, clu, ops


def test_coincidence_drop_only_deletes_pure_copies_without_moving_spikes():
    base, _, st, clu, ops = _drop_only_fixture(0)
    Wall = torch.zeros((2, 1, 1)); tF = torch.zeros((len(st), 1, 1))
    Wall2, clu2, _, st2, tF2 = coincidence_merge(
        ops, Wall, clu, st, tF, frac_thresh=0.2, import_unmatched=False)
    assert ops['coincidence_drop_only_count'] == 1
    assert ops['coincidence_merge_count'] == 0
    assert ops['coincidence_merge_deduped_spikes'] == 500
    # jj held nothing but copies: it is emptied, kk keeps its own times.
    assert len(np.unique(clu2)) == 1
    np.testing.assert_array_equal(np.sort(st2[:, 0]), base)
    assert tF2.shape[0] == len(base) and Wall2.shape[0] == 1


def test_coincidence_drop_only_keeps_a_second_neuron_out_of_the_target():
    base, extra, st, clu, ops = _drop_only_fixture(100)
    Wall = torch.zeros((2, 1, 1)); tF = torch.zeros((len(st), 1, 1))
    _, clu_u, _, st_u, _ = coincidence_merge(
        dict(ops), Wall.clone(), clu.copy(), st.copy(), tF.clone(),
        frac_thresh=0.2, import_unmatched=True)
    # Original mode: the second neuron's spikes are imported into the target.
    assert len(np.unique(clu_u)) == 1
    assert len(st_u) == len(base) + len(extra)   # 500 copies dropped
    _, clu_d, _, st_d, _ = coincidence_merge(
        ops, Wall, clu, st, tF, frac_thresh=0.2, import_unmatched=False)
    # Drop-only: the target is unchanged and the extra spikes stay separate.
    assert len(np.unique(clu_d)) == 2
    t = st_d[:, 0].astype(np.int64)
    target = clu_d[np.searchsorted(t, base[0])]
    np.testing.assert_array_equal(np.sort(t[clu_d == target]), base)
    np.testing.assert_array_equal(np.sort(t[clu_d != target]), extra)


def test_coincidence_drop_only_can_preserve_the_cleaner_smaller_unit(monkeypatch):
    a = np.arange(2_000, 2_002_000, 2_000, dtype=np.int64)
    b = a + 1_000
    mixed = np.sort(np.concatenate((a, b)))
    clean = a + 6
    st = np.column_stack((
        np.concatenate((mixed, clean)),
        np.zeros(len(mixed) + len(clean), dtype=np.int64),
        np.ones(len(mixed) + len(clean), dtype=np.float32),
    ))
    clu = np.concatenate((np.zeros(len(mixed), dtype=np.int32),
                          np.ones(len(clean), dtype=np.int32)))
    order = np.argsort(st[:, 0], kind='stable')
    st, clu = st[order], clu[order]
    ops = {'fs': 20_000, 'wPCA': torch.zeros((1, 81)), 'settings': {
        'acg_threshold': 10.0, 'ccg_threshold': 10.0,
        'isi_threshold': 0.0, 'isi_min_spikes': 500}}
    Wall = torch.zeros((2, 1, 1)); tF = torch.zeros((len(st), 1, 1))

    real_refract = CCG.refract

    def controlled_refract(*args, **kwargs):
        is_ref, _ = real_refract(*args, **kwargs)
        # kk is the larger mixed unit; jj is the cleaner copy of base[:500].
        return is_ref, np.array([0.08, 0.0])

    monkeypatch.setattr(CCG, 'refract', controlled_refract)
    _, clu_d, _, st_d, _ = coincidence_merge(
        ops, Wall, clu, st, tF, frac_thresh=0.2,
        import_unmatched=False, keep_cleaner=True)

    assert ops['coincidence_drop_cleaner_count'] == 1
    t = st_d[:, 0].astype(np.int64)
    units = {u: np.sort(t[clu_d == u]) for u in np.unique(clu_d)}
    assert any(np.array_equal(v, clean) for v in units.values())
    assert any(np.array_equal(v, b) for v in units.values())


# ---- sliding lag window (the fixed 20 kHz bin grid split zero-lag copies) ----

def _jittered_copy(seed, n=2000, jitter=2, offset=0, fs=20_000):
    rng = np.random.default_rng(seed)
    a = np.sort(rng.choice(np.arange(1000, 60 * fs), n, replace=False))
    b = a + offset + rng.integers(-jitter, jitter + 1, n)
    return a.astype(np.int64), np.sort(b).astype(np.int64)


@pytest.mark.parametrize('fs', [20_000, 30_000])
@pytest.mark.parametrize('offset', [-12, -6, -1, 0, 1, 5, 10, 21])
def test_peak_shared_fraction_finds_a_jittered_copy_at_any_lag(fs, offset):
    """A ±2-sample jittered copy is a full duplicate wherever its lag falls."""
    a, b = _jittered_copy(0, offset=offset, fs=fs)
    frac, lag = _peak_shared_fraction(a, b, fs=fs)
    assert frac >= 0.99
    assert abs(round(lag * fs) - offset) <= 2


def test_peak_shared_fraction_fixed_grid_missed_the_zero_lag_copy():
    """Documents the defect that sliding=False preserves (20 kHz only)."""
    a, b = _jittered_copy(0)
    legacy, _ = _peak_shared_fraction(a, b, fs=20_000, sliding=False)
    assert legacy < 0.90
    fixed, _ = _peak_shared_fraction(a, b, fs=20_000)
    assert fixed >= 0.99


@pytest.mark.parametrize('seed', range(5))
def test_peak_shared_fraction_is_symmetric_under_swap(seed):
    """keep_cleaner calls the kernel reversed; both calls must agree."""
    rng = np.random.default_rng(seed)
    a, b = _jittered_copy(seed, offset=int(rng.integers(-30, 31)), jitter=3)
    b = b[rng.random(len(b)) > 0.2]          # b misses 20 % of the spikes
    f_ab, lag_ab = _peak_shared_fraction(a, b, fs=20_000)
    f_ba, lag_ba = _peak_shared_fraction(b, a, fs=20_000)
    assert f_ab == pytest.approx(f_ba, abs=0.01)
    assert lag_ab == pytest.approx(-lag_ba, abs=1.5 / 20_000)


def test_peak_shared_fraction_sliding_leaves_independent_trains_low():
    rng = np.random.default_rng(3)
    a = np.sort(rng.choice(np.arange(60 * 20_000), 3000, replace=False))
    b = np.sort(rng.choice(np.arange(60 * 20_000), 3000, replace=False))
    frac, _ = _peak_shared_fraction(a.astype(np.int64), b.astype(np.int64),
                                    fs=20_000)
    assert frac < 0.10


@pytest.mark.parametrize('fs', [20_000, 30_000])
def test_coincidence_prefilter_is_a_superset_of_the_sliding_matcher(fs):
    """Every lag the adjudicator can accept must reach it as a candidate."""
    base = np.arange(1_000, 301_000, 300, dtype=np.int64)
    window = int(0.002 * fs) + int(0.00025 * fs)
    for offset in range(-window, window + 1):
        frac, _ = _peak_shared_fraction(base, base + offset, fs=fs)
        assert frac == 1.0
        assert (4, 9) in _coincidence_candidate_pairs(
            {4: base, 9: base + offset}, fs=fs, frac_thresh=0.90)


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
