"""kilosort.same_neuron (same-neuron merge) and kilosort.axonal_copies (labels)."""
import os

import numpy as np
import pytest
import torch

from kilosort import axonal_copies as ax
from kilosort import same_neuron as sn
from kilosort.swarmsplitter import separable

FS = 20000.0
T_S = 600.0


def refractory(rng, rate, t_s=T_S, refr=40):
    """Poisson train (samples) with an absolute refractory period of `refr` samples."""
    t = np.sort(rng.integers(0, int(t_s * FS), rng.poisson(rate * t_s * 1.3)))
    keep = np.ones(t.size, bool)
    last = -10 ** 9
    for i, x in enumerate(t):
        if x - last < refr:
            keep[i] = False
        else:
            last = x
    return t[keep].astype(np.int64)


def split(rng, t, frac=0.5):
    m = rng.random(t.size) < frac
    return t[m], t[~m]


def big_first(a, b):
    return (a, b) if a.size >= b.size else (b, a)


# ---------------------------------------------------------------- spike-train rules

def test_refractory_dip_split_merges():
    rng = np.random.default_rng(0)
    a, b = big_first(*split(rng, refractory(rng, 30)))
    ok, rule, st = sn.decide(a, b, FS)
    assert ok and rule == 'dip', (rule, st)


def test_burst_split_merges():
    """First spike of each burst in one unit, the followers (+2 and +4 ms) in the other."""
    rng = np.random.default_rng(1)
    first = refractory(rng, 8, refr=400)
    f1 = first + 40
    f2 = (first + 80)[rng.random(first.size) < 0.5]
    followers = np.sort(np.r_[f1, f2])
    a, b = big_first(followers, first)
    ok, rule, st = sn.decide(a, b, FS)
    assert ok and rule == 'dip', (rule, st)


def test_independent_neurons_same_site_do_not_merge():
    """Two independent neurons; the sorter misses b's spikes within 0.5 ms of a's, and half of
    those 0.5-1 ms away (its detection shadow)."""
    rng = np.random.default_rng(2)
    a, b = refractory(rng, 30), refractory(rng, 20)
    d = np.abs(a[np.clip(np.searchsorted(a, b), 0, a.size - 1)] - b)
    d = np.minimum(d, np.abs(a[np.clip(np.searchsorted(a, b) - 1, 0, a.size - 1)] - b))
    b = b[(d >= 10) & ~((d < 20) & (rng.random(b.size) < 0.5))]
    ok, rule, st = sn.decide(*big_first(a, b), FS)
    assert not ok and rule == 'no_dip', (rule, st)


def test_synchrony_pair_does_not_merge():
    rng = np.random.default_rng(3)
    a = refractory(rng, 30)
    s = a[rng.random(a.size) < 0.4]
    s = np.sort(s + rng.integers(-30, 31, s.size))
    b = np.unique(np.r_[refractory(rng, 10), s])
    ok, rule, st = sn.decide(*big_first(a, b), FS)
    assert not ok, (rule, st)
    assert st['ref_obs'] > st['ref_exp']


def test_double_detection_merges():
    rng = np.random.default_rng(4)
    n = refractory(rng, 30)
    a = n[rng.random(n.size) < 0.9]
    b = n[rng.random(n.size) < 0.4]
    b = np.sort(b + rng.integers(-3, 4, b.size))
    ok, rule, st = sn.decide(a, b, FS)
    assert ok and rule == 'double_detection', (rule, st)


def test_mixture_double_detection_does_not_merge():
    """b = copies of a's spikes plus a second neuron: merging would import that neuron."""
    rng = np.random.default_rng(5)
    a = refractory(rng, 30)
    dup = a[rng.random(a.size) < 0.4]
    other = refractory(rng, 10)
    b = np.unique(np.r_[dup, other])
    ok, rule, st = sn.decide(a, b, FS)
    assert st['share'] >= sn.DD_FRAC
    assert not ok and rule == 'dd_drop', (rule, st)


def test_low_power_merges_only_if_not_separable():
    rng = np.random.default_rng(6)
    a, b = big_first(*split(rng, refractory(rng, 0.4)))
    assert sn.decide(a, b, FS)[1] == 'low_power_undecided'
    assert sn.decide(a, b, FS, sep=lambda: False)[:2] == (True, 'low_power_same')
    assert sn.decide(a, b, FS, sep=lambda: True)[:2] == (False, 'low_power_separable')
    assert sn.decide(a, b, FS, sep=lambda: None)[0] is False


def test_low_power_excess_does_not_merge():
    rng = np.random.default_rng(7)
    a = refractory(rng, 0.5)
    b = np.sort(np.r_[a[:8] + 20, refractory(rng, 0.3)])      # 8 pairs at 1 ms
    ok, rule, _ = sn.decide(*big_first(a, b), FS, sep=lambda: False)
    assert not ok and rule == 'low_power_excess'


def test_ei_offset_outside_shadow_is_a_copy():
    rng = np.random.default_rng(8)
    a = refractory(rng, 30)
    b = a[rng.random(a.size) < 0.7] + 30
    ok, rule, _ = sn.decide(a, b, FS, offset=30)
    assert not ok and rule == 'copy_offset'


def test_separable_waveform_test():
    rng = np.random.default_rng(9)
    X1 = rng.normal(size=(300, 6))
    X2 = rng.normal(size=(150, 6))
    same = np.c_[np.r_[X1, X2], np.ones(450)]
    lab = np.r_[-np.ones(300), np.ones(150)]
    assert separable(same, lab) is False
    X2b = X2.copy()
    X2b[:, 0] += 6.0
    two = np.c_[np.r_[X1, X2b], np.ones(450)]
    assert separable(two, lab)
    assert separable(two[:20], lab[:20]) is None


# ---------------------------------------------------------------- synthetic recording

NT_B, NTW, NT0 = 10_000, 61, 20
NCH = 8


def _wave(width=3.0, amp=-10.0):
    t = np.arange(NTW) - NT0
    return amp * np.exp(-0.5 * (t / width) ** 2) + 0.3 * -amp * np.exp(-0.5 * ((t - 4 * width) / (2 * width)) ** 2)


def _foot(ch, wave):
    g = np.exp(-0.5 * ((np.arange(NCH) - ch) / 0.8) ** 2)
    return g[:, None] * wave[None, :]


class FakeBfile:
    """padded_batch_to_torch of a synthetic whitened recording (n_chan, n_samples)."""

    def __init__(self, X):
        self.X = X
        self.NT, self.nt = NT_B, NTW
        self.n_samples = X.shape[1]
        self.n_batches = int(np.ceil(self.n_samples / NT_B))
        self.batch_downsampling = 1

    def padded_batch_to_torch(self, b, ops):
        lo, hi = b * NT_B - NTW, (b + 1) * NT_B + NTW
        out = np.zeros((NCH, hi - lo), np.float32)
        s0, s1 = max(lo, 0), min(hi, self.n_samples)
        out[:, s0 - lo:s1 - lo] = self.X[:, s0:s1]
        return torch.from_numpy(out)


@pytest.fixture(scope='module')
def scene():
    rng = np.random.default_rng(11)
    t_s = 60.0
    n = int(t_s * FS)
    X = rng.normal(size=(NCH, n)).astype(np.float32)
    w1 = _foot(2, _wave(3.0))
    w2 = _foot(2, _wave(3.6, -9.0))            # another neuron at the same site, similar EI
    w3 = _foot(6, _wave(3.0, -12.0))
    w4 = _foot(6, _wave(3.0, -20.0))           # same shape and site as w3, larger
    trains = {}
    N1 = refractory(rng, 40, t_s); N2 = refractory(rng, 40, t_s)
    N3 = refractory(rng, 3, t_s); N4 = refractory(rng, 3, t_s)
    for t, w in ((N1, w1), (N2, w2), (N3, w3), (N4, w4)):
        t = t[(t > 200) & (t < n - 200)]
        for x in t:
            X[:, x - NT0:x - NT0 + NTW] += w
    u0, u1 = split(rng, N1[(N1 > 200) & (N1 < n - 200)])
    u3 = N1[(N1 > 200) & (N1 < n - 200)][rng.random(((N1 > 200) & (N1 < n - 200)).sum()) < 0.6] + 15
    u4, u5 = split(rng, N3[(N3 > 200) & (N3 < n - 200)])
    units = [u0, u1, N2[(N2 > 200) & (N2 < n - 200)], u3, u4, u5, N4[(N4 > 200) & (N4 < n - 200)]]
    t = np.concatenate(units)
    c = np.concatenate([np.full(u.size, k) for k, u in enumerate(units)])
    o = np.argsort(t, kind='stable')
    st = np.zeros((t.size, 3))
    st[:, 0] = t[o]
    clu = c[o].astype(np.int32)
    q, _ = np.linalg.qr(rng.normal(size=(NTW, 6)))
    ops = dict(nt=NTW, nt0min=NT0, batch_size=NT_B, fs=FS, Nchan=NCH,
               probe=dict(xc=30.0 * np.arange(NCH), yc=np.zeros(NCH)),
               wPCA=torch.from_numpy(q.T.astype(np.float32)))
    return ops, FakeBfile(X), st, clu, len(units)


def test_find_merges_on_synthetic_recording(scene):
    ops, bf, st, clu, n_units = scene
    target, off, dropped, log = sn.find_merges(ops, bf, st, clu, n_units, torch.device('cpu'))
    groups = {}
    for u in range(n_units):
        groups.setdefault(int(target[u]), set()).add(u)
    merged = sorted(sorted(g) for g in groups.values() if len(g) > 1)
    rules = {(x['unit_a'], x['unit_b']): x['rule'] for x in log}
    rules.update({(b, a): r for (a, b), r in list(rules.items())})
    # one neuron split in two (dip) and a small neuron split in two (waveform test)
    assert merged == [[0, 1], [4, 5]], (merged, log)
    assert rules[(4, 5)] == 'low_power_same'
    # a neuron at the same site with a similar EI: tested, not merged
    assert any(r == 'no_dip' for (a, b), r in rules.items() if 2 in (a, b))
    # the copy (same events, 15 samples later): EI offset, not merged
    assert any(r == 'copy_offset' for (a, b), r in rules.items() if 3 in (a, b))
    # the same shape at the same site but larger: separable
    assert any(r == 'low_power_separable' for (a, b), r in rules.items() if 6 in (a, b))


def test_run_keeps_rows_aligned_and_sorted(scene):
    ops, bf, st, clu, n_units = scene
    ops = dict(ops)
    n = st.shape[0]
    tF = torch.arange(n, dtype=torch.float32)[:, None, None].repeat(1, 1, 6)
    Wall = torch.arange(n_units, dtype=torch.float32)[:, None, None].repeat(1, 1, 6)
    st2, clu2, tF2, Wall2 = sn.run(ops, bf, st, clu, tF, Wall, torch.device('cpu'))
    info = ops['same_neuron_merge']
    assert info['done'] and info['n_merges'] == 2
    assert Wall2.shape[0] == n_units - 2 and clu2.max() == n_units - 3
    assert np.all(np.diff(st2[:, 0]) >= 0)
    assert st2.shape[0] == clu2.size == tF2.shape[0]
    # the kept rows carry their own features (tF rolled only for moved spikes)
    assert np.unique(clu2).size == n_units - 2
    # the larger unit keeps its template: unit 0/1's group has the bigger one's Wall row
    big = 0 if (clu == 0).sum() >= (clu == 1).sum() else 1
    assert float(Wall2[0, 0, 0]) == float(big)


def test_apply_merges_moves_and_deduplicates():
    st = np.zeros((6, 3))
    st[:, 0] = [100, 102, 300, 500, 503, 900]
    clu = np.array([0, 1, 0, 1, 0, 2], np.int32)
    tF = torch.zeros((6, 1, 6))
    Wall = torch.zeros((3, 1, 6))
    ops = dict(wPCA=torch.eye(6, 61))
    target = np.array([0, 0, 2])
    off = np.array([0, 2, 0])                  # unit 1's times are 2 samples late
    st2, clu2, tF2, Wall2, n_dup = sn.apply_merges(ops, st, clu, tF, Wall, target, off, 10)
    # 102 -> 100 and 500 -> 498: each is within 10 samples of a unit-0 spike; the first is kept
    assert n_dup == 2
    assert st2[:, 0].tolist() == [100, 300, 498, 900]
    assert clu2.tolist() == [0, 0, 0, 1]
    assert Wall2.shape[0] == 2 and tF2.shape[0] == 4


def test_switch_skips_the_step(scene, monkeypatch):
    monkeypatch.setenv('KILOSORT_NO_SAME_NEURON_MERGE', '1')
    ops, bf, st, clu, n_units = scene
    ops = dict(ops)
    tF = torch.zeros((st.shape[0], 1, 6))
    Wall = torch.zeros((n_units, 1, 6))
    out = sn.run(ops, bf, st, clu, tF, Wall, torch.device('cpu'))
    assert out[0] is st and out[1] is clu and out[2] is tF and out[3] is Wall
    assert 'same_neuron_merge' not in ops


# ---------------------------------------------------------------- axonal copies

def _brute_copy_table(st, cl, T, cp):
    """The script's copy_table (null=False) without the upper-bound pruning."""
    nu = max(T.shape[0], int(cl.max()) + 1)
    ptp = np.ptp(T, 1); mc = np.zeros(nu, int); mc[:T.shape[0]] = ptp.argmax(1)
    w = np.zeros((nu, T.shape[1])); w[:T.shape[0]] = T[np.arange(T.shape[0]), :, mc[:T.shape[0]]]
    pol = (w.max(1) + w.min(1)) / (w.max(1) - w.min(1) + 1e-9)
    trains = [np.sort(st[cl == u]) for u in range(nu)]
    n_sp = np.array([t.size for t in trains]); live = np.flatnonzero(n_sp >= 50); pos = cp[mc]
    rows = []
    for u in live:
        nb = live[(live != u) & (np.hypot(*(pos[live] - pos[u]).T) <= ax.R_UM)]
        best = (0.0, 0, -1)
        for v in nb:
            f, L = ax.best_copy(trains[u], trains[v])
            if L is not None and f > best[0]:
                best = (f, L, int(v))
        rows.append(dict(unit=int(u), polarity=float(pol[u]), copy_frac=best[0], partner=best[2], lag=best[1]))
    return rows


def _axonal_scene():
    rng = np.random.default_rng(12)
    T = np.zeros((6, 61, 4))
    t = np.arange(61) - 20
    neg = -np.exp(-0.5 * (t / 3.0) ** 2)
    pos = np.exp(-0.5 * (t / 3.0) ** 2) - 0.2
    for u, (ch, w) in enumerate([(0, neg), (1, pos), (2, neg), (3, neg), (0, neg * 2), (2, pos)]):
        T[u, :, ch] = w
    cp = np.stack([60.0 * np.arange(4), np.zeros(4)], 1)
    a = refractory(rng, 20, 120)
    trains = [a, a[rng.random(a.size) < 0.95] + 20,                 # 1: copy of 0 at +1 ms
              refractory(rng, 60, 120), refractory(rng, 15, 120),
              refractory(rng, 5, 120)]
    trains.append(trains[3][rng.random(trains[3].size) < 0.7] - 30)  # 5: copy of 3 at -1.5 ms
    st = np.concatenate(trains)
    cl = np.concatenate([np.full(x.size, k) for k, x in enumerate(trains)])
    o = np.argsort(st, kind='stable')
    return st[o], cl[o], T, cp


def test_copy_table_pruning_keeps_every_copy_row():
    st, cl, T, cp = _axonal_scene()
    fast, _, _ = ax.copy_table(st, cl, T, cp)
    slow = _brute_copy_table(st, cl, T, cp)
    pick = lambda rows: [(r['unit'], r['partner'], r['lag'], r['copy_frac']) for r in rows if r['copy_frac'] >= ax.COPY]
    assert pick(fast) == pick(slow) and len(pick(fast)) >= 3


def test_axonal_tables_format(tmp_path):
    st, cl, T, cp = _axonal_scene()
    table, copy_side = ax.copy_pairs(st, cl, T, cp)
    assert copy_side == {1: 0, 5: 3}
    labels = ['good'] * 6
    new = ax.write_tables(str(tmp_path), table, copy_side, labels)
    assert new == ['good', 'axonal', 'good', 'good', 'good', 'axonal']
    lines = (tmp_path / 'cluster_axonal.tsv').read_text().splitlines()
    assert lines[0] == 'cluster_id\tpartner\tlag_samples\tcopy_frac\tpartner_frac\tvelocity_m_s\taction'
    assert all(l.endswith('\tmarked') for l in lines[1:]) and len(lines) == 1 + len(table)
    assert lines[1].split('\t')[:3] == ['0', '1', '20'] or lines[1].split('\t')[:3] == ['1', '0', '-20']
    lines = (tmp_path / 'cluster_AxonalCopyOf.tsv').read_text().splitlines()
    assert lines == ['cluster_id\tAxonalCopyOf\tKSLabel_before', '1\t0\tgood', '5\t3\tgood']


def test_axonal_switch(monkeypatch):
    monkeypatch.setenv('KILOSORT_NO_AXONAL_LABEL', '1')
    assert ax.disabled()
    monkeypatch.delenv('KILOSORT_NO_AXONAL_LABEL')
    assert not ax.disabled()


class _NoDataBfile:
    NT, nt, batch_downsampling = NT_B, NTW, 1

    def __init__(self, n_samples):
        self.n_samples = n_samples
        self.n_batches = int(np.ceil(n_samples / NT_B))


def test_mixture_double_detection_drops_duplicates_keeps_rest():
    rng = np.random.default_rng(13)
    a = refractory(rng, 30)
    dup = a[rng.random(a.size) < 0.4]
    other = refractory(rng, 10)
    b = np.unique(np.r_[dup, other])
    t = np.r_[a, b]
    c = np.r_[np.zeros(a.size), np.ones(b.size)].astype(np.int32)
    o = np.argsort(t, kind='stable')
    st = np.zeros((t.size, 3)); st[:, 0] = t[o]; clu = c[o]
    E = torch.zeros((2, NCH, NTW)); E[:, :, :] = torch.from_numpy(_foot(2, _wave()).astype(np.float32))
    ops = dict(nt=NTW, nt0min=NT0, batch_size=NT_B, fs=FS, Nchan=NCH,
               probe=dict(xc=30.0 * np.arange(NCH), yc=np.zeros(NCH)), wPCA=torch.eye(6, NTW))
    bf = _NoDataBfile(int(T_S * FS))
    target, off, dropped, log = sn.find_merges(ops, bf, st, clu, 2, torch.device('cpu'),
                                               E=E, cnt=torch.full((2,), 300.), shift=torch.zeros(2))
    assert log[0]['rule'] == 'dd_drop' and target.tolist() == [0, 1]
    st2, clu2, _, Wall2, n_rm = sn.apply_merges(ops, st, clu, torch.zeros((t.size, 1, 6)),
                                                torch.zeros((2, 1, 6)), target, off, 10, dropped)
    kept_b = np.sort(st2[clu2 == 1, 0]).astype(np.int64)
    # b keeps its spikes that a does not have, and loses the copies of a's spikes
    assert np.isin(kept_b, np.setdiff1d(other, a)).mean() > 0.99
    assert kept_b.size >= 0.95 * np.setdiff1d(other, dup).size
    assert (clu2 == 0).sum() == a.size and Wall2.shape[0] == 2


from test_io_export_contract import _export_inputs, patched_export_dependencies  # noqa: E402,F401


def test_export_with_axonal_switch_writes_what_head_wrote(tmp_path, monkeypatch,
                                                          patched_export_dependencies):
    """KILOSORT_NO_AXONAL_LABEL=1: no axonal tables, no ops record, every file as before;
    without it the same files plus the two tables."""
    from kilosort import io
    out = {}
    for name, env in (('off', '1'), ('on', None)):
        if env:
            monkeypatch.setenv('KILOSORT_NO_AXONAL_LABEL', env)
        else:
            monkeypatch.delenv('KILOSORT_NO_AXONAL_LABEL', raising=False)
        st, clu, tF, Wall, probe, ops = _export_inputs()
        d = tmp_path / name
        io.save_to_phy(st, clu, tF, Wall, probe, ops, imin=0, results_dir=d)
        out[name] = (d, ops)
    (d0, ops0), (d1, ops1) = out['off'], out['on']
    assert 'axonal_label' not in ops0 and ops1['axonal_label']['done']
    f0 = sorted(p.name for p in d0.iterdir())
    f1 = sorted(p.name for p in d1.iterdir())
    assert set(f1) - set(f0) == {'cluster_axonal.tsv', 'cluster_AxonalCopyOf.tsv'}
    for f in f0:
        if f != 'params.py':
            assert (d0 / f).read_bytes() == (d1 / f).read_bytes(), f
