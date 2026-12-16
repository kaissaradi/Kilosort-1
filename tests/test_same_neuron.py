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


def test_borderline_dip_bridges_min_exp_cliff(monkeypatch):
    # Construct two trains with exp ~ 11.0 and obs = 3 (ratio ~ 0.27, p ~ 0.005):
    # misses strict DIP_RATIO=0.25 & DIP_P=1e-3, so borderline rule verifies via sep().
    fs = 30000.0
    # 220 pairs in 10..30 ms flank -> exp = 220 * (31 / 600) = 11.37
    base = np.arange(1, 221, dtype=np.int64) * int(0.1 * fs)
    ta = np.sort(base)
    tb = np.sort(np.concatenate([
        base + int(0.015 * fs),        # 220 flank pairs at 15 ms -> exp ~ 11.37
        base[:3] + int(0.001 * fs),    # 3 refractory pairs at 1.0 ms -> obs = 3
    ]))
    # Non-separable + high EI cos & matching norm -> merges via borderline_dip_same
    ok, rule, stats = sn.decide(ta, tb, fs, offset=0, sep=lambda: False,
                                ei_cos=0.96, ei_norm_ratio=0.95)
    assert ok and rule == 'borderline_dip_same', (ok, rule, stats)
    # Separable -> rejected
    ok2, rule2, _ = sn.decide(ta, tb, fs, offset=0, sep=lambda: True,
                              ei_cos=0.96, ei_norm_ratio=0.95)
    assert (not ok2) and rule2 == 'borderline_dip_separable'
    # Amplitude mismatch (norm_ratio=0.50) -> rejected without merging
    ok3, rule3, _ = sn.decide(ta, tb, fs, offset=0, sep=lambda: False,
                              ei_cos=0.96, ei_norm_ratio=0.50)
    assert (not ok3) and rule3 == 'no_dip'
    # Low EI cos (0.86 < 0.90) -> rejected
    ok4, rule4, _ = sn.decide(ta, tb, fs, offset=0, sep=lambda: False,
                              ei_cos=0.86, ei_norm_ratio=0.95)
    assert (not ok4) and rule4 == 'no_dip'
    # Switch disables it
    monkeypatch.setenv('KILOSORT_NO_BORDERLINE_DIP', '1')
    ok5, rule5, _ = sn.decide(ta, tb, fs, offset=0, sep=lambda: False,
                              ei_cos=0.96, ei_norm_ratio=0.95)
    assert (not ok5) and rule5 == 'no_dip'


# ---------------------------------------------------------------- axonal copies

def _brute_copy_table(st, cl, T, cp):
    """copy_table without the upper-bound pruning: every pair within R_UM judged."""
    nu = max(T.shape[0], int(cl.max()) + 1)
    mc = np.ptp(T, 1).argmax(1); pos = cp[mc]
    trains = [np.sort(st[cl == u]) for u in range(nu)]
    n_sp = np.array([t.size for t in trains]); live = np.flatnonzero(n_sp >= ax.MIN_UNIT)
    dur = float(st.max() - st.min() + 1); w = 2 * ax.HALF + 1
    rows = []
    for i, u in enumerate(live):
        for v in live[i + 1:]:
            if np.hypot(*(pos[u] - pos[v])) > ax.R_UM:
                continue
            a, b = (u, v) if n_sp[u] <= n_sp[v] else (v, u)
            f, L = ax.best_copy(trains[a], trains[b])
            if L is None or f - n_sp[b] * w / dur < ax.CAND:
                continue
            j = ax.judge_pair(trains[a], trains[b], L)
            if j['kind'] != 'double detection':
                rows.append((j['kind'], int((a, b)[j['copy']]), int((b, a)[j['copy']]), j['lag']))
    return sorted(rows)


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
    pick = sorted((r['kind'], r['copy'], r['parent'], r['lag']) for r in fast)
    assert pick == _brute_copy_table(st, cl, T, cp) and sum(r['kind'] == 'copy' for r in fast) >= 2


def _two_units(a, b, T=None, far=False):
    """Units 0 and 1 on channels 0 and 1 (30 um, one site) or 0 and 3 (300 um, far)."""
    st = np.concatenate([a, b]); cl = np.concatenate([np.zeros(a.size, int), np.ones(b.size, int)])
    o = np.argsort(st, kind='stable')
    ch = 3 if far else 1
    T4 = np.zeros((2, 61, 4))
    if T is None:
        T4[0, 20, 0] = -1; T4[1, 20, ch] = -1
    else:
        T4[:, :, 0], T4[:, :, ch] = T[:, :, 0], T[:, :, 1]
    cp = np.array([[0.0, 0.0], [30.0, 0.0], [60.0, 0.0], [300.0, 0.0]])
    return st[o], cl[o], T4, cp


def test_axonal_parent_is_the_complete_unit():
    """Defect 1: the template-polarity rule called the big, complete unit the copy."""
    rng = np.random.default_rng(21)
    a = refractory(rng, 30)
    c = a[rng.random(a.size) < 0.3] + 20                    # sparse axonal copy, 1 ms later
    T = np.zeros((2, 61, 2)); t = np.arange(61) - 20
    T[0, :, 0] = np.exp(-0.5 * (t / 3.0) ** 2) - 0.2         # big unit: positive-dominant
    T[1, :, 1] = -np.exp(-0.5 * (t / 3.0) ** 2)              # copy: negative-dominant
    st, cl, T, cp = _two_units(a, c, T)
    _, copy_side = ax.copy_pairs(st, cl, T, cp)
    assert copy_side == {1: 0}


def test_axonal_lag_inside_shadow_is_not_a_copy():
    """Defect 2: a peak at |lag| < SHADOW_MS is a double detection (same_neuron), no label."""
    rng = np.random.default_rng(22)
    a = refractory(rng, 30)
    b = a[rng.random(a.size) < 0.8] + 3
    st, cl, T, cp = _two_units(a, b)
    assert ax.copy_pairs(st, cl, T, cp)[1] == {}
    assert ax.judge_pair(np.sort(a), np.sort(b), 3)['kind'] == 'double detection'


def test_axonal_far_pair_short_lag_is_a_copy():
    """The shadow is a one-site property: 300 um apart, a 4-sample lag is propagation."""
    rng = np.random.default_rng(24)
    a = refractory(rng, 30)
    b = a[rng.random(a.size) < 0.8] + 4
    st, cl, T, cp = _two_units(a, b, far=True)
    assert ax.copy_pairs(st, cl, T, cp)[1] == {1: 0}
    st, cl, T, cp = _two_units(a, b)                          # same pair at one site
    assert ax.copy_pairs(st, cl, T, cp)[1] == {}
    assert ax.judge_pair(np.sort(a), np.sort(b), 0, near=False)['kind'] == 'double detection'


def test_axonal_chains_point_to_the_root_and_cycles_drop_the_weakest():
    best = {1: (0, 0.9), 2: (1, 0.8),                        # chain 2 -> 1 -> 0
            3: (4, 0.7), 4: (5, 0.6), 5: (3, 0.8)}           # cycle 3 -> 4 -> 5 -> 3
    assert ax.resolve_chains(best) == {1: 0, 2: 0, 3: 4, 5: 4}


def test_axonal_mixture_copy_needs_the_parents_refractoriness():
    """Defect 3: a copy whose lag-matched fraction is < COPY is labelled only when its other
    spikes are the parent's neuron (no parent spike within REF_MS of the lag); a coupled
    second neuron (independent other spikes) or a jittered relation (synchrony) is not."""
    rng = np.random.default_rng(23)
    A = refractory(rng, 30)
    seen = rng.random(A.size) < 0.6                           # parent sees 60 % of A's events
    p = A[seen]
    pick = rng.random(A.size)
    c_mix = np.sort(np.concatenate([A[seen & (pick < 0.25)], A[~seen & (pick < 0.6)]]) + 20)
    st, cl, T, cp = _two_units(p, c_mix)
    rows, _, _ = ax.copy_table(st, cl, T, cp)
    r = [x for x in rows if x['copy'] == 1][0]
    assert r['ev_copy']['matched'] / r['ev_copy']['n'] < ax.COPY and r['frac'] >= ax.COPY
    assert ax.copy_pairs(st, cl, T, cp)[1] == {1: 0}
    B = refractory(rng, 20)                                   # coupled neuron, own spikes
    c_coupled = np.sort(np.concatenate([p[rng.random(p.size) < 0.25] + 20, B]))
    st, cl, T, cp = _two_units(p, c_coupled)
    assert ax.copy_pairs(st, cl, T, cp)[1] == {}
    jit = p[rng.random(p.size) < 0.7]
    c_sync = np.sort(jit + 20 + np.round(rng.normal(0, 8, jit.size)).astype(np.int64))
    st, cl, T, cp = _two_units(p, c_sync)
    rows, _, _ = ax.copy_table(st, cl, T, cp)
    assert ax.copy_pairs(st, cl, T, cp)[1] == {} and all(x['kind'] == 'synchrony' for x in rows)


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
    assert lines[1].split('\t')[:3] == ['1', '0', '20']          # copy, parent, copy - parent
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


def test_refractory_counts_nb_matches_pair_diffs():
    rng = np.random.default_rng(77)
    fs = 20000.0
    sh = sn._samples(sn.SHADOW_MS, fs)
    rh = sn._samples(sn.REF_MS, fs)
    fl = sn._samples(sn.FLANK_MS[0], fs)
    fh = sn._samples(sn.FLANK_MS[1], fs)
    cases = [
        (np.array([], np.int64), np.array([100, 200], np.int64)),
        (np.array([100, 200], np.int64), np.array([], np.int64)),
        # Exact boundary hits and duplicate timestamps
        (np.array([1000, 1000, 2000], np.int64),
         np.array([1000 - fh, 1000 - fl, 1000 - rh, 1000 - sh, 1000,
                   1000 + sh, 1000 + rh, 1000 + fl, 1000 + fh, 2000 + sh - 1], np.int64)),
        (np.sort(rng.integers(0, 200000, size=600, dtype=np.int64)),
         np.sort(rng.integers(0, 200000, size=450, dtype=np.int64))),
    ]
    for ta, tb in cases:
        obs, exp = sn.refractory_counts(ta, tb, fs)
        ad = np.abs(sn.pair_diffs(ta, tb, fh))
        ref_obs = int(((ad >= sh) & (ad <= rh)).sum())
        ref_flank = int(((ad > fl) & (ad <= fh)).sum())
        ref_exp = ref_flank * (rh - sh + 1) / (fh - fl)
        assert obs == ref_obs
        assert exp == pytest.approx(ref_exp)


def test_apply_merges_single_copy_preserves_caller_tF():
    rng = np.random.default_rng(99)
    st = np.zeros((8, 3))
    st[:, 0] = [100, 102, 250, 300, 500, 503, 700, 900]
    clu = np.array([0, 1, 2, 0, 1, 0, 1, 2], np.int32)
    tF = torch.from_numpy(rng.standard_normal((8, 2, 6)).astype(np.float32))
    tF_orig = tF.clone()
    Wall = torch.zeros((3, 2, 6))
    ops = dict(wPCA=torch.eye(6, 61))
    target = np.array([0, 0, 2])
    off = np.array([0, 2, 0])
    dropped = np.array([False, False, True, False, False, False, False, False])
    st2, clu2, tF2, Wall2, n_dup = sn.apply_merges(
        ops, st, clu, tF, Wall, target, off, 10, dropped=dropped)
    assert torch.equal(tF, tF_orig)
    assert n_dup == 3
    assert st2[:, 0].tolist() == [100, 300, 498, 698, 900]
    assert clu2.tolist() == [0, 0, 0, 0, 1]
    assert tF2.shape[0] == 5 and Wall2.shape[0] == 2
    # inplace=True produces bit-identical results without copying tF storage
    tF_ip = tF_orig.clone()
    st3, clu3, tF3, Wall3, n_dup3 = sn.apply_merges(
        ops, st, clu, tF_ip, Wall, target, off, 10, dropped=dropped, inplace=True)
    assert n_dup3 == n_dup
    assert np.array_equal(st3, st2) and np.array_equal(clu3, clu2)
    assert torch.equal(tF3, tF2) and torch.equal(Wall3, Wall2)
    assert tF3.data_ptr() == tF_ip.data_ptr()


def test_dip_amplitude_mismatch_verifies_waveform_separability(monkeypatch):
    """A strong CCG dip between two sharply different-amplitude EIs must be
    verified via sep() so a peeling-shadow dip never merges two distinct cells."""
    monkeypatch.delenv('KILOSORT_NO_DIP_AMP_CHECK', raising=False)
    rng = np.random.default_rng(123)
    a, b = big_first(*split(rng, refractory(rng, 20.0)))
    # Matching amplitude -> direct dip merge without needing sep()
    ok, rule, _ = sn.decide(a, b, FS, ei_cos=0.92, ei_norm_ratio=0.90)
    assert ok and rule == 'dip'
    # Sharp amplitude mismatch (0.50 < BORDER_NORM_RATIO=0.70):
    # without sep -> undecided (triggers clip fetch)
    ok, rule, _ = sn.decide(a, b, FS, ei_cos=0.91, ei_norm_ratio=0.50)
    assert not ok and rule == 'dip_amp_undecided'
    # separable waveforms -> vetoed!
    ok, rule, _ = sn.decide(a, b, FS, sep=lambda: True, ei_cos=0.91, ei_norm_ratio=0.50)
    assert not ok and rule == 'dip_amp_separable'
    # non-separable waveforms (e.g. continuous burst amplitude bridge) -> still merges!
    ok, rule, _ = sn.decide(a, b, FS, sep=lambda: False, ei_cos=0.91, ei_norm_ratio=0.50)
    assert ok and rule == 'dip'
    # check-only switch restores unchecked dip merge
    monkeypatch.setenv('KILOSORT_NO_DIP_AMP_CHECK', '1')
    ok, rule, _ = sn.decide(a, b, FS, sep=lambda: True, ei_cos=0.91, ei_norm_ratio=0.50)
    assert ok and rule == 'dip'


def test_double_detection_vetoes_separable_rest_and_recovers_samesite_offset():
    rng = np.random.default_rng(202)
    a = refractory(rng, 20.0)
    # 70% duplicates of `a` + 60 spikes of a distinct waveform-separable neuron (`e2 < MIN_EXP`)
    dup = a[:140] + 2
    other = np.sort(rng.choice(np.setdiff1d(np.arange(1000, int(T_S * FS) - 1000, 100), a), 60, replace=False))
    # Keep `other` outside 1.5 ms of `a` (simulating peel detection shadow!)
    other = other[~sn.near(a, other, 35)]
    b = np.sort(np.r_[dup, other])
    ok, rule, _ = sn.decide(a, b, FS, sep_rest=lambda: True)
    assert not ok and rule == 'dd_drop'
    ok_same, rule_same, _ = sn.decide(a, b, FS, sep_rest=lambda: False)
    assert ok_same and rule_same == 'double_detection'

    # Same-site (dist_um=0.0) trough-vs-rebound split at offset=+14 with share < 0.50 and strong dip
    full = refractory(rng, 25.0)
    a_s, b_s = big_first(*split(rng, full, 0.65))
    b_shifted = np.sort(np.r_[a_s[:int(0.30 * b_s.size)], b_s]) + 14
    ok_off, rule_off, _ = sn.decide(a_s, b_shifted, FS, offset=14, sep_rest=lambda: False,
                                    ei_cos=0.96, dist_um=0.0)
    assert ok_off and rule_off == 'dip'
    # Different electrode (dist_um=30.0) at offset=+14 remains 'copy_offset'
    ok_far, rule_far, _ = sn.decide(a_s, b_shifted, FS, offset=14, sep_rest=lambda: False,
                                    ei_cos=0.96, dist_um=30.0)
    assert not ok_far and rule_far == 'copy_offset'


def test_distal_dd_drop_strips_copy_preserves_soma_and_other_neuron(monkeypatch):
    """A distal copy (> 2 pitches away by Wall, 0 um by global EI) with MORE spikes
    than its parent soma must NOT merge into or strip the soma; it must only drop
    coincident duplicate spikes from the distal unit, preserving any other neuron's spikes."""
    rng = np.random.default_rng(77)
    n_ch = 6
    xc = 30.0 * np.arange(n_ch, dtype=np.float32)
    yc = np.zeros(n_ch, dtype=np.float32)
    nt = 61
    # Soma (unit 0) at ch 0 (300 spikes); distal unit (unit 1) has Wall at ch 4 (120 um > 60 um)
    # with 200 coincident copies of unit 0 + 250 independent spikes (450 total > 300!).
    t_soma = refractory(rng, 10.0, 30.0)[:300]
    t_other = refractory(rng, 12.0, 30.0)
    t_other = t_other[~sn.near(t_soma, t_other, 20)][:250]
    t_dist = np.sort(np.r_[t_soma[:200] + 1, t_other])

    st = np.zeros((t_soma.size + t_dist.size, 3), dtype=np.float64)
    st[:, 0] = np.r_[t_soma, t_dist]
    clu = np.r_[np.zeros(t_soma.size, dtype=np.int64), np.ones(t_dist.size, dtype=np.int64)]
    o = np.argsort(st[:, 0], kind='stable')
    st, clu = st[o], clu[o]

    # Build synthetic global EIs: both units peak strongly on ch 0 (the soma), with EI cos ~ 0.99
    tgrid = np.arange(nt) - 20
    w = (-np.exp(-0.5 * (tgrid / 3.0) ** 2)).astype(np.float32)
    E = torch.zeros((2, n_ch, nt), dtype=torch.float32)
    E[0, 0] = 10.0 * torch.from_numpy(w)
    E[0, 4] = 2.0 * torch.from_numpy(w)
    E[1, 0] = 6.0 * torch.from_numpy(w)
    E[1, 4] = 2.0 * torch.from_numpy(w)
    # Local Wall puts unit 0 on ch 0 and unit 1 ONLY on ch 4 (120 um away!)
    Wall = torch.zeros((2, n_ch, 1), dtype=torch.float32)
    Wall[0, 0, 0] = 10.0
    Wall[1, 4, 0] = 2.0

    class DummyBfile:
        n_batches = 10
        NT = int(3.0 * FS)
        nt = 61
        imin = 0
        batch_downsampling = 1

    ops = dict(fs=FS, nt=nt, nt0min=20, batch_size=DummyBfile.NT,
               probe=dict(xc=xc, yc=yc))
    cnt = np.array([300, 300], dtype=np.int64)
    shift = np.zeros(2, dtype=np.int64)

    monkeypatch.delenv('KILOSORT_NO_DISTAL_DD_DROP', raising=False)
    root, off, dropped, log = sn.find_merges(
        ops, DummyBfile(), st, clu, 2, device=torch.device('cpu'),
        E=E, cnt=cnt, shift=shift, Wall=Wall,
    )
    # Must NOT union-merge unit 0 and unit 1
    assert root.tolist() == [0, 1]
    # Must NOT drop any spike from soma (unit 0)
    assert not dropped[clu == 0].any()
    # Must strip ~200 coincident copies from distal unit 1, preserving ~250 independent spikes
    n_drop_dist = int(dropped[clu == 1].sum())
    assert 195 <= n_drop_dist <= 205, n_drop_dist
    assert any(x['rule'] == 'distal_dd_drop' for x in log)

    # Switch disables it cleanly
    monkeypatch.setenv('KILOSORT_NO_DISTAL_DD_DROP', '1')
    root2, _, dropped2, log2 = sn.find_merges(
        ops, DummyBfile(), st, clu, 2, device=torch.device('cpu'),
        E=E, cnt=cnt, shift=shift, Wall=Wall,
    )
    assert root2.tolist() == [0, 1]
    assert not dropped2.any()
    assert not any(x['rule'] == 'distal_dd_drop' for x in log2)

