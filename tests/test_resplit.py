import numpy as np
import pytest
import torch

from kilosort import resplit


def _make_basis(n_pcs=6, nt=61):
    """Simple orthonormal temporal basis (n_pcs, nt)."""
    t = np.linspace(-1.0, 1.0, nt, dtype=np.float32)
    B = np.stack([
        np.exp(-((t + 0.05) / 0.15) ** 2),
        t * np.exp(-(t / 0.15) ** 2),
        np.exp(-((t - 0.15) / 0.18) ** 2),
        np.sin(3.0 * np.pi * t) * np.exp(-(t / 0.25) ** 2),
        np.cos(4.0 * np.pi * t) * np.exp(-(t / 0.25) ** 2),
        np.sin(5.0 * np.pi * t) * np.exp(-(t / 0.25) ** 2),
    ], axis=0)
    Q, _ = np.linalg.qr(B.T)
    return Q.T[:n_pcs].astype(np.float32)


def _base_ops(n_chan=16, nC=8, n_pcs=6, nt=61, fs=20000.0):
    iCC = np.zeros((nC, n_chan), dtype=np.int64)
    for c in range(n_chan):
        order = np.argsort(np.abs(np.arange(n_chan) - c))[:nC]
        iCC[:, c] = order
    return {
        'iCC': torch.from_numpy(iCC),
        'iU': torch.arange(n_chan, dtype=torch.int64),
        'wPCA': torch.from_numpy(_make_basis(n_pcs, nt)),
        'fs': fs,
    }


def test_resplit_separates_small_distinct_neuron_and_keeps_clean_single_neuron():
    rng = np.random.default_rng(7)
    ops = _base_ops()
    fs = ops['fs']
    nC, n_pcs = 8, 6

    # Unit 0: IMPURE mixture of 600 spikes of neuron A + 80 spikes of distinct neuron B
    nA, nB = 600, 80
    ta = np.sort(rng.integers(1000, int(600 * fs), size=nA))
    tb = np.sort(rng.integers(1000, int(600 * fs), size=nB))
    wa = np.zeros((nC, n_pcs), dtype=np.float32); wa[0, 0] = 20.0; wa[1, 0] = 8.0
    wb = np.zeros((nC, n_pcs), dtype=np.float32); wb[2, 0] = 28.0; wb[3, 1] = 12.0
    Fa = wa[None] + rng.normal(0.0, 1.0, size=(nA, nC, n_pcs)).astype(np.float32)
    Fb = wb[None] + rng.normal(0.0, 1.0, size=(nB, nC, n_pcs)).astype(np.float32)

    # Unit 1: CLEAN single neuron (500 spikes, unimodal)
    nC1 = 500
    tc = np.cumsum(rng.integers(int(0.004 * fs), int(0.4 * fs), size=nC1)).astype(np.int64)
    wc = np.zeros((nC, n_pcs), dtype=np.float32); wc[0, 0] = 25.0; wc[1, 1] = -6.0
    Fc = wc[None] + rng.normal(0.0, 1.0, size=(nC1, nC, n_pcs)).astype(np.float32)

    times = np.concatenate([ta, tb, tc])
    tmpls = np.r_[np.full(nA + nB, 4, np.int64), np.full(nC1, 10, np.int64)]
    clu = np.r_[np.zeros(nA + nB, np.int32), np.ones(nC1, np.int32)]
    tF = torch.from_numpy(np.concatenate([Fa, Fb, Fc], axis=0))
    st = np.column_stack([times, tmpls, np.ones_like(times)])
    Wall = torch.zeros((2, 16, n_pcs), dtype=torch.float32)

    clu2, Wall2, stats = resplit.run(ops, st, clu, tF, Wall)
    assert stats['n_splits'] == 1
    assert Wall2.shape == (3, 16, n_pcs)
    # Unit 1 (clean) untouched
    assert np.all(clu2[nA + nB:] == 1)
    # Unit 0 split cleanly into A (id 0) and B (id 2)
    assert (clu2[:nA] == 0).mean() > 0.99
    assert (clu2[nA:nA + nB] == 2).mean() > 0.99
    # Caller array not mutated
    assert np.all(clu[:nA + nB] == 0)


def test_resplit_vetoes_refractory_single_neuron_and_drift_changeover():
    rng = np.random.default_rng(11)
    ops = _base_ops()
    fs = ops['fs']
    nC, n_pcs = 8, 6

    # Case A: Single refractory neuron with two distinct states (e.g. burst/state)
    # Firing at ~25 Hz with strict 3 ms refractory period -> cross-refrac dip vetoes split!
    n_tot = 2500
    t_ref = np.cumsum(rng.integers(int(0.004 * fs), int(0.08 * fs), size=n_tot)).astype(np.int64)
    state = rng.integers(0, 2, size=n_tot)
    w0 = np.zeros((nC, n_pcs), dtype=np.float32); w0[0, 0] = 20.0
    w1 = np.zeros((nC, n_pcs), dtype=np.float32); w1[2, 0] = 20.0
    F_ref = np.where(state[:, None, None] == 0, w0[None], w1[None]) + rng.normal(0.0, 1.0, (n_tot, nC, n_pcs)).astype(np.float32)

    # Case B: Slow drift changeover (first half state 0, second half state 1) -> t_cos ~ 0 vetoes split!
    t_dr = np.sort(rng.integers(1000, int(600 * fs), size=400))
    F_dr = np.empty((400, nC, n_pcs), dtype=np.float32)
    F_dr[:200] = w0[None] + rng.normal(0.0, 1.0, (200, nC, n_pcs)).astype(np.float32)
    F_dr[200:] = w1[None] + rng.normal(0.0, 1.0, (200, nC, n_pcs)).astype(np.float32)

    times = np.concatenate([t_ref, t_dr])
    tmpls = np.full(times.size, 4, np.int64)
    clu = np.r_[np.zeros(n_tot, np.int32), np.ones(400, np.int32)]
    tF = torch.from_numpy(np.concatenate([F_ref, F_dr], axis=0))
    st = np.column_stack([times, tmpls, np.ones_like(times)])
    Wall = torch.zeros((2, 16, n_pcs), dtype=torch.float32)

    clu2, Wall2, stats = resplit.run(ops, st, clu, tF, Wall)
    assert stats['n_splits'] == 0
    assert Wall2.shape[0] == 2
    assert np.array_equal(clu2, clu)


def test_resplit_rule2_splits_refractory_violating_similar_shape_mixture():
    """Two neurons with similar shape (lwcos > 0.85) but different amplitudes and
    independent firing (violating each other's refractory periods) -> Rule 2 splits."""
    rng = np.random.default_rng(19)
    ops = _base_ops()
    fs = ops['fs']
    nC, n_pcs = 8, 6

    # 2500 spikes each over 100 s (~25 Hz each -> exp ~ 125 refractory pairs!)
    ta = np.cumsum(rng.integers(int(0.004 * fs), int(0.075 * fs), size=2500)).astype(np.int64)
    tb = np.cumsum(rng.integers(int(0.004 * fs), int(0.075 * fs), size=2500)).astype(np.int64)
    w_base = np.zeros((nC, n_pcs), dtype=np.float32); w_base[0, 0] = 1.0; w_base[1, 0] = 0.4
    Fa = 15.0 * w_base[None] + rng.normal(0.0, 1.0, (2500, nC, n_pcs)).astype(np.float32)
    Fb = 26.0 * w_base[None] + rng.normal(0.0, 1.0, (2500, nC, n_pcs)).astype(np.float32)

    times = np.concatenate([ta, tb])
    tmpls = np.full(times.size, 4, np.int64)
    clu = np.zeros(times.size, np.int32)
    tF = torch.from_numpy(np.concatenate([Fa, Fb], axis=0))
    st = np.column_stack([times, tmpls, np.ones_like(times)])
    Wall = torch.zeros((1, 16, n_pcs), dtype=torch.float32)

    clu2, Wall2, stats = resplit.run(ops, st, clu, tF, Wall)
    assert stats['n_splits'] == 1
    assert stats['rules'] == {'refractory': 1}
    assert Wall2.shape[0] == 2
    acc_a = max((clu2[:2500] == 0).mean(), (clu2[:2500] == 1).mean())
    acc_b = max((clu2[2500:] == 0).mean(), (clu2[2500:] == 1).mean())
    assert acc_a > 0.99 and acc_b > 0.99


def test_resplit_switch_off(monkeypatch):
    ops = _base_ops()
    monkeypatch.setenv('KILOSORT_NO_RESPLIT', '1')
    clu = np.zeros(100, np.int32)
    Wall = torch.zeros((1, 16, 6))
    clu2, Wall2, stats = resplit.run(ops, np.zeros((100, 3)), clu, torch.zeros((100, 8, 6)), Wall)
    assert stats['skipped'] is True
    assert clu2 is clu and Wall2 is Wall


def test_resplit_large_cluster_chunked_path():
    """Exercises the > SCREEN_MAX chunked screening + prediction path."""
    rng = np.random.default_rng(29)
    ops = _base_ops()
    fs = ops['fs']
    nC, n_pcs = 8, 6
    nA, nB = 5500, 1200
    ta = np.sort(rng.integers(1000, int(600 * fs), size=nA))
    tb = np.sort(rng.integers(1000, int(600 * fs), size=nB))
    wa = np.zeros((nC, n_pcs), dtype=np.float32); wa[0, 0] = 22.0; wa[1, 0] = 6.0
    wb = np.zeros((nC, n_pcs), dtype=np.float32); wb[2, 0] = 26.0; wb[3, 1] = 10.0
    Fa = wa[None] + rng.normal(0.0, 1.0, size=(nA, nC, n_pcs)).astype(np.float32)
    Fb = wb[None] + rng.normal(0.0, 1.0, size=(nB, nC, n_pcs)).astype(np.float32)

    # Also a clean 6000-spike neuron that must reject in the screen without splitting
    nC1 = 6000
    tc = np.cumsum(rng.integers(int(0.004 * fs), int(0.10 * fs), size=nC1)).astype(np.int64)
    wc = np.zeros((nC, n_pcs), dtype=np.float32); wc[0, 0] = 24.0; wc[1, 1] = -5.0
    Fc = wc[None] + rng.normal(0.0, 1.0, size=(nC1, nC, n_pcs)).astype(np.float32)

    times = np.concatenate([ta, tb, tc])
    tmpls = np.r_[np.full(nA + nB, 4, np.int64), np.full(nC1, 10, np.int64)]
    clu = np.r_[np.zeros(nA + nB, np.int32), np.ones(nC1, np.int32)]
    tF = torch.from_numpy(np.concatenate([Fa, Fb, Fc], axis=0))
    st = np.column_stack([times, tmpls, np.ones_like(times)])
    Wall = torch.zeros((2, 16, n_pcs), dtype=torch.float32)

    clu2, Wall2, stats = resplit.run(ops, st, clu, tF, Wall)
    assert stats['n_splits'] == 1
    assert Wall2.shape == (3, 16, n_pcs)
    assert np.all(clu2[nA + nB:] == 1)
    assert (clu2[:nA] == 0).mean() > 0.99
    assert (clu2[nA:nA + nB] == 2).mean() > 0.99
