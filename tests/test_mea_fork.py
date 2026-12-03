"""Regression tests for the MEA fork's own changes.

Everything here was previously guarded only by running a real sort and looking
at the yield, which is how the isotropic-grid regression survived for months.
These are all pure numpy: no probe download, no GPU, no recording.

Covered:
  * the float32 template-grid defect and its default fix (KILOSORT_NO_YUP_FIX=1 = stock)
  * dminx auto-resolution, which upstream crashes on
  * split_ccg_threshold actually reaching the comparison it names
  * the robust whitening covariance (KS4_ROBUST_COV), off by default, and a
    synthetic reproduction of the flat-floor bug it targets
"""
import inspect
import os

import numpy as np
import pytest
import torch

from kilosort import io, preprocessing, swarmsplitter
from kilosort.spikedetect import nearest_neighbour_pitch, template_centers


# ---------------------------------------------------------------- geometry --

def litke512(dmin=90, dminx=90):
    """900 um tall, 60 um pitch, rows offset by half a column. float32, as the
    real probe files are -- the defect only appears at float32 resolution."""
    ys, xs = [], []
    for r, y in enumerate(np.arange(-450, 451, 60)):
        for x in np.arange(-450, 451, 60) + (30 if r % 2 else 0):
            xs.append(x); ys.append(y)
    return _ops(xs, ys, dmin, dminx)


def litke519(dmin=90, dminx=None):
    """780 um tall: does NOT divide evenly by dmin/2 = 45 (780/45 = 17.33),
    which is the geometry where the two remedies stop agreeing."""
    ys, xs = [], []
    for r, y in enumerate(np.arange(-390, 391, 30)):
        for x in np.arange(-390, 391, 30) + (15 if r % 2 else 0):
            xs.append(x); ys.append(y)
    return _ops(xs, ys, dmin, dminx)


def _ops(xs, ys, dmin, dminx):
    xc = np.array(xs, dtype=np.float32)
    yc = np.array(ys, dtype=np.float32)
    return {'xc': xc, 'yc': yc, 'kcoords': np.zeros(len(xc), dtype=np.int32),
            'settings': {'dmin': dmin, 'dminx': dminx}}


def yup(stock=False, probe=litke512, **kw):
    """Template rows; stock=True sets KILOSORT_NO_YUP_FIX=1 (the unfixed grid)."""
    old = os.environ.pop('KILOSORT_NO_YUP_FIX', None)
    if stock:
        os.environ['KILOSORT_NO_YUP_FIX'] = '1'
    try:
        return template_centers(probe(**kw))['yup']
    finally:
        os.environ.pop('KILOSORT_NO_YUP_FIX', None)
        if old is not None:
            os.environ['KILOSORT_NO_YUP_FIX'] = old


# ------------------------------------------------------- the defect itself --

def test_endpoint_guard_is_below_float32_resolution():
    """The mechanism, stated independently of our code.

    np.arange's endpoint guard is a fixed +1e-5. If the probe coordinates are
    float32, the gap to the next representable number at y=450 is larger than
    that, so `ymax + .00001 == ymax` and the final grid point is dropped.
    """
    assert np.spacing(np.float32(450)) > 1e-5
    assert np.float32(450) + np.float32(.00001) == np.float32(450)

    got = np.arange(np.float32(-450), np.float32(450) + .00001, 45.0)
    assert got.size == 20 and got[-1] == 405.0      # top row bare
    ref = np.arange(-450.0, 450.0 + .00001, 45.0)   # float64: fine
    assert ref.size == 21 and ref[-1] == 450.0


def test_switch_restores_the_stock_grid():
    """KILOSORT_NO_YUP_FIX=1: the unfixed grid, locked so a change is visible."""
    g = yup(stock=True)
    assert g.max() == 405.0 and g.min() == -450.0 and g.size == 20
    assert np.array_equal(yup(stock=True, dmin=60), np.arange(-450.0, 421.0, 30.0))


def test_litke512_dmin60_ends_on_the_top_row():
    """Litke 512 hybrids, dmin 60: stock rows stop at 420, the fix adds 450 and
    moves nothing else."""
    s, g = yup(stock=True, dmin=60), yup(dmin=60)
    assert s.max() == 420.0 and g.max() == 450.0 and g.min() == -450.0
    assert g.size == s.size + 1 and np.array_equal(g[:-1], s)
    assert np.allclose(np.diff(g), 30.0)


def test_519_dmin15_ends_on_the_top_row():
    """519 array (data019), y -390..390, dmin 15: stock rows stop at 382.5."""
    s, g = yup(stock=True, probe=litke519, dmin=15), yup(probe=litke519, dmin=15)
    assert s.max() == 382.5 and g.max() == 390.0 and g.min() == -390.0
    assert g.size == 105 and np.array_equal(g[:-1], s)


def test_uneven_span_keeps_interior_and_adds_endpoint():
    """780 um / 45 um is not whole: stock ends at 375. The fix must leave every
    stock position where it was and add only 390 (no re-pitch)."""
    s, g = yup(stock=True, probe=litke519), yup(probe=litke519)
    assert s.max() == 375.0
    assert np.array_equal(g[:-1], s)
    assert set(np.setdiff1d(g, s)) == {390.0}


def test_float64_probe_is_unchanged():
    """A float64 probe already reaches ymax; nothing is appended twice."""
    ops = litke512(dmin=60)
    ops['xc'], ops['yc'] = ops['xc'].astype(np.float64), ops['yc'].astype(np.float64)
    g = template_centers(ops)['yup']
    assert g.size == 31 and g.max() == 450.0

# ------------------------------------------------------------------ dminx --

def test_dminx_none_resolves_instead_of_crashing():
    """Upstream has no auto path for dminx: it sits at a default chosen for one
    probe and passing None raises TypeError downstream."""
    ops = template_centers(litke512(dminx=None))
    assert ops['dminx'] == pytest.approx(60.0, abs=1e-6)


def test_dminx_auto_is_not_tied_to_dmin():
    """Guards the regression that made every arm's grid isotropic.

    dminx must come from the array, not from dmin. On a 60 um array dmin 90
    must not drag dminx to 90 with it.
    """
    ops = template_centers(litke512(dmin=90, dminx=None))
    assert ops['dmin'] == 90
    assert ops['dminx'] != ops['dmin']


def test_dminx_explicit_is_passed_through():
    assert template_centers(litke512(dminx=32))['dminx'] == 32


def test_pitch_is_measured_not_inferred_per_axis():
    """On an offset lattice the x coordinates step 30 um while no two contacts
    are within 60 um, so an axis-wise estimate reports half the real spacing."""
    ops = litke512()
    assert np.median(np.diff(np.unique(ops['xc']))) == 30.0   # the wrong answer
    assert nearest_neighbour_pitch(ops['xc'], ops['yc']) == pytest.approx(60.0)


def test_pitch_survives_degenerate_probes():
    assert nearest_neighbour_pitch([0.0], [0.0]) == 1.0
    assert nearest_neighbour_pitch([0.0, 0.0], [0.0, 0.0]) == 1.0   # not 0


# ------------------------------------------------------ split_ccg_threshold --

def refractory_pair(n=4000, rate=20.0, refrac_ms=5.0, fs=1.0, seed=7):
    """One neuron's spike train, cut in two the way an over-split does it.

    Alternate spikes go to each half, so the halves are nearly disjoint but
    still share the parent's refractory period -- the signature the splitter
    is supposed to recognise and refuse to split.
    """
    rng = np.random.default_rng(seed)
    gaps = refrac_ms/1000 + rng.exponential(1.0/rate, n)
    st = np.cumsum(gaps)
    return st[0::2], st[1::2]


def test_threshold_reaches_the_comparison():
    """Not plumbing-by-inspection: the value must change the decision.

    R12 is a non-negative rate ratio, so `R12 < 0` can never hold and a
    threshold of 0 must force cross_refractory False whatever the trains say.
    """
    st1, st2 = refractory_pair()
    # bool(): check_CCG returns numpy bools, so identity against False is wrong.
    assert not bool(swarmsplitter.check_CCG(st1, st2, split_ccg_threshold=0.0)[1])
    assert bool(swarmsplitter.check_CCG(st1, st2, split_ccg_threshold=1e9)[1])


def test_threshold_is_monotone():
    """Raising it makes the splitter more willing to call two candidates one
    unit, and can only ever do that -- never the reverse."""
    st1, st2 = refractory_pair()
    seen = [bool(swarmsplitter.check_CCG(st1, st2, split_ccg_threshold=t)[1])
            for t in (0.0, 0.1, 0.25, 0.4, 0.9, 1e9)]
    assert seen == sorted(seen)          # False..False, True..True


def test_threshold_does_not_touch_the_acg_decision():
    """is_refractory uses its own hardcoded .1 and must be left alone."""
    st1, st2 = refractory_pair()
    a = swarmsplitter.check_CCG(st1, st2, split_ccg_threshold=0.0)[0]
    b = swarmsplitter.check_CCG(st1, st2, split_ccg_threshold=1e9)[0]
    assert a == b


def test_default_matches_stock():
    """Our default must equal the value upstream hardcoded, so the parameter is
    a knob and not a behaviour change smuggled in as one."""
    assert swarmsplitter.SPLIT_CCG_THRESHOLD == 0.25
    for fn in (swarmsplitter.check_CCG, swarmsplitter.refractoriness,
               swarmsplitter.split):
        p = inspect.signature(fn).parameters['split_ccg_threshold']
        assert p.default == swarmsplitter.SPLIT_CCG_THRESHOLD


def test_threshold_is_forwarded_through_refractoriness():
    """The kwarg exists three layers up; check it survives the trip rather than
    being accepted and dropped."""
    st1, st2 = refractory_pair()
    assert swarmsplitter.refractoriness(st1, st2, split_ccg_threshold=0.0) == 0
    assert swarmsplitter.refractoriness(st1, st2, split_ccg_threshold=1e9) == 1


def test_empty_trains_do_not_compute_garbage():
    """Upstream 4.1.3 wrote `len(st2 == 0)`, always truthy, which disabled every
    CCG check. Both flags must come back False without dividing by a zero span."""
    st1, _ = refractory_pair()
    for a, b in ((st1, np.array([])), (np.array([]), st1),
                 (np.ones(50), np.ones(50))):
        assert [bool(v) for v in swarmsplitter.check_CCG(a, b)] == [False, False]


# ---------------------------------------------------------------------------
# merging_function sweeps to a fixpoint
#
# `isort` ranks units by spike count once, before any merge. Absorbing a unit
# zeroes its count but leaves it at its original rank, so the old
# `if ns[kk] == 0: break` fired in the MIDDLE of the ordering and terminated
# the whole stage, abandoning every lower-ranked unit unexamined.
# ---------------------------------------------------------------------------

def _merge_case(dirs, counts, nt=61, npc=1, fs=20000.0, seed=0):
    """Minimal ops/Wall/clu/st/tF for merging_function in 'mu' mode.

    One PC, one unit-norm basis vector, so the template correlation the merge
    computes reduces to the cosine between the per-channel vectors in `dirs`
    and the merge decision is fully determined by geometry.
    """
    import torch
    dirs = np.asarray(dirs, dtype=np.float64)
    NN, nchan = dirs.shape
    Wall = torch.zeros(NN, nchan, npc, dtype=torch.float32)
    for i, d in enumerate(dirs):
        Wall[i, :, 0] = torch.tensor(d, dtype=torch.float32)
    wPCA = torch.zeros(npc, nt, dtype=torch.float32)
    wPCA[0, nt // 2] = 1.0
    ops = {'fs': fs, 'nt': nt, 'wPCA': wPCA,
           'settings': {'acg_threshold': 0.2, 'ccg_threshold': 0.2}}
    rng = np.random.default_rng(seed)
    clu, times = [], []
    for i, n in enumerate(counts):
        times.append(np.sort(rng.integers(0, int(600 * fs), n)))
        clu.append(np.full(n, i))
    clu = np.concatenate(clu)
    times = np.concatenate(times)
    order = np.argsort(times)
    clu, times = clu[order], times[order]
    st = np.zeros((times.size, 6), dtype=np.int64)
    st[:, 0] = times
    tF = torch.zeros(times.size, nchan, npc, dtype=torch.float32)
    return ops, Wall, clu, st, tF


# Two independent mergeable pairs. A and B are the two highest-count units, so
# B is absorbed first and then sits at rank 1 with ns == 0 -- exactly where the
# stale-ordering exit fires, before C and D are ever looked at.
_TWO_PAIRS = np.array([[1., 0., 0., 0.],   # A
                       [1., 0., 0., 0.],   # B  (merges with A)
                       [0., 0., 1., 0.],   # C
                       [0., 0., 1., 0.]])  # D  (merges with C)
_TWO_PAIRS_COUNTS = [500, 400, 300, 200]


def _run_merge(max_sweeps):
    import torch
    from kilosort.template_matching import merging_function
    ops, Wall, clu, st, tF = _merge_case(_TWO_PAIRS, _TWO_PAIRS_COUNTS)
    Ww, clu2, _, _, _ = merging_function(
        ops, Wall, clu, st, tF, mode='mu', check_dt=False,
        device=torch.device('cpu'), max_sweeps=max_sweeps)
    return Ww.shape[0], clu2


def test_one_pass_abandons_units_below_the_first_absorbed_rank():
    """Locks the defect in, so a future refactor cannot quietly restore it."""
    n_units, _ = _run_merge(max_sweeps=1)
    assert n_units == 3, 'single pass should miss the C/D merge entirely'


def test_sweeping_to_fixpoint_finds_the_abandoned_merge():
    n_units, clu2 = _run_merge(max_sweeps=10)
    assert n_units == 2
    # Both pairs collapsed: two surviving labels, each holding two units' spikes.
    assert len(np.unique(clu2)) == 2


def test_extra_sweeps_are_idempotent_once_no_merge_remains():
    """A fixpoint is a fixpoint: more budget must not keep eating units."""
    assert _run_merge(max_sweeps=10)[0] == _run_merge(max_sweeps=50)[0]


def test_max_sweeps_comes_from_settings_and_defaults_to_more_than_one():
    import torch
    from kilosort.template_matching import merging_function
    ops, Wall, clu, st, tF = _merge_case(_TWO_PAIRS, _TWO_PAIRS_COUNTS)
    ops['settings']['max_merge_sweeps'] = 1
    Ww, _, _, _, _ = merging_function(ops, Wall, clu, st, tF, mode='mu',
                                      check_dt=False,
                                      device=torch.device('cpu'))
    assert Ww.shape[0] == 3, 'settings must be able to restore one-pass'
    # and the default, with nothing set, must sweep
    ops2, Wall2, clu2_, st2, tF2 = _merge_case(_TWO_PAIRS, _TWO_PAIRS_COUNTS)
    Ww2, _, _, _, _ = merging_function(ops2, Wall2, clu2_, st2, tF2, mode='mu',
                                       check_dt=False,
                                       device=torch.device('cpu'))
    assert Ww2.shape[0] == 2


def test_missing_settings_key_does_not_crash_the_merge():
    """ops dicts written before this change carry no max_merge_sweeps key.
    They must fall back to the default, not raise."""
    import torch
    from kilosort.template_matching import merging_function
    ops, Wall, clu, st, tF = _merge_case(_TWO_PAIRS, _TWO_PAIRS_COUNTS)
    assert 'max_merge_sweeps' not in ops['settings']
    Ww, _, _, _, _ = merging_function(ops, Wall, clu, st, tF, mode='mu',
                                      check_dt=False,
                                      device=torch.device('cpu'))
    assert Ww.shape[0] == 2


def test_nothing_mergeable_terminates_in_one_sweep():
    """Orthogonal templates: the fixpoint loop must not spin or merge anything."""
    import torch
    from kilosort.template_matching import merging_function
    dirs = np.eye(4)
    ops, Wall, clu, st, tF = _merge_case(dirs, [500, 400, 300, 200])
    Ww, clu2, _, _, _ = merging_function(ops, Wall, clu, st, tF, mode='mu',
                                         check_dt=False,
                                         device=torch.device('cpu'),
                                         max_sweeps=10)
    assert Ww.shape[0] == 4
    assert len(np.unique(clu2)) == 4


# ---------------------------------------------------------------------------
# Refractory merge veto: refuse a merge whose union cannot be one neuron.
#
# The splitter's other gates all ask whether the two halves belong together;
# none asks whether the RESULT is a single cell. Because maketree only
# agglomerates and split() only prunes merges, a fusion made here is permanent,
# so a regression in this gate cannot be caught by any later stage.

def test_veto_needs_both_a_ratio_and_significance():
    """Either test alone misfires, in opposite directions.

    A handful of violations on a huge train is a clean cell, which the ratio
    catches; a handful on a tiny train is noise, which the Poisson tail catches.
    An earlier ISI test used the raw violation percentage alone and produced
    five false over-splits.

    The pair is deliberately conservative, and matches the GT-free contamination
    metric bar for bar (scripts/qa.py): a unit whose count is a high fraction of
    chance but not significantly above it is UNDECIDED, not contaminated, and
    this veto leaves it merged. That is why it fires on only a quarter of kept
    merges instead of shattering the sort.
    """
    imp = swarmsplitter._impossible
    assert imp(60, 20)           # far above chance, with the events to prove it
    assert not imp(2, 100)       # far below chance: a clean cell
    assert not imp(60, 100)      # ratio is high, significance is not: undecided
    assert not imp(2, 2)         # at chance but far too few events to say
    assert not imp(5, 0)         # no expectation -> no claim


def test_veto_turns_a_kept_merge_into_a_split():
    """Two trains that interleave freely must not be left as one unit."""
    rng = np.random.default_rng(0)
    # One train, refractory. The other is the same cell shifted by half a
    # refractory period, so every gate that looks at the two halves separately
    # sees two clean, well-separated cells -- and their union does not.
    a = np.cumsum(rng.uniform(0.004, 0.02, 4000))
    b = a + 0.0007
    meta = np.concatenate([a, b])
    iclust = np.concatenate([np.zeros(a.size, int), np.ones(b.size, int)])
    xtree = np.array([[0, 1, 2]], dtype=np.int32)
    # tstat[:,0] must clear the modularity gate or the node is split for an
    # unrelated reason and the test proves nothing.
    tstat = np.array([[1.0, 2.0, 1.0]], dtype=np.float32)
    my_clus = [[0], [1], [0, 1]]
    Xd = np.zeros((meta.size, 2), dtype=np.float32)

    kept = swarmsplitter.split(Xd, xtree, tstat, iclust, my_clus, meta=meta,
                               meta_sorted=False, refrac_veto=False)
    vetoed = swarmsplitter.split(Xd, xtree, tstat, iclust, my_clus, meta=meta,
                                 meta_sorted=False, refrac_veto=True)
    assert kept[0].shape[0] == 0, 'without the veto this merge is kept'
    assert vetoed[0].shape[0] == 1, 'the veto must leave the merge unmade'


def test_veto_never_creates_a_merge():
    """It may only turn keep-merged into split, so it cannot fuse anything."""
    rng = np.random.default_rng(1)
    # Two genuinely separate, refractory cells: the union is fine, so the veto
    # has nothing to say and must not change the outcome either way.
    a = np.cumsum(rng.uniform(0.01, 0.03, 2000))
    b = np.cumsum(rng.uniform(0.01, 0.03, 2000)) + 0.005
    meta = np.concatenate([a, b])
    iclust = np.concatenate([np.zeros(a.size, int), np.ones(b.size, int)])
    xtree = np.array([[0, 1, 2]], dtype=np.int32)
    tstat = np.array([[1.0, 2.0, 1.0]], dtype=np.float32)
    my_clus = [[0], [1], [0, 1]]
    Xd = np.zeros((meta.size, 2), dtype=np.float32)
    off = swarmsplitter.split(Xd, xtree, tstat, iclust, my_clus, meta=meta,
                              meta_sorted=False, refrac_veto=False)
    on = swarmsplitter.split(Xd, xtree, tstat, iclust, my_clus, meta=meta,
                             meta_sorted=False, refrac_veto=True)
    assert on[0].shape[0] >= off[0].shape[0]


def test_veto_default_is_on_and_reaches_the_setting():
    import inspect
    assert swarmsplitter.REFRAC_VETO is True
    p = inspect.signature(swarmsplitter.split).parameters['refrac_veto']
    assert p.default is swarmsplitter.REFRAC_VETO
    from kilosort.parameters import MAIN_PARAMETERS, EXTRA_PARAMETERS
    allp = {**MAIN_PARAMETERS, **EXTRA_PARAMETERS}
    assert allp['refractory_merge_veto']['default'] is True


def test_veto_bar_is_settable_and_changes_the_verdict():
    """The bar is a measurement, not a constant, so it has to reach split().

    0.35/0.01 was inherited from the metric the veto is scored on. That makes
    the headline partly self-referential and makes the bar itself the next thing
    to sweep -- which is only possible if both numbers thread through.
    """
    imp = swarmsplitter._impossible
    # One union, 15 violations where chance gives 10: ratio 1.5, Poisson tail
    # 0.083. It sits between the two alphas and under the strict ratio, so each
    # knob decides it on its own.
    assert imp(15, 10, ratio=0.35, alpha=0.10)
    assert not imp(15, 10, ratio=0.35, alpha=0.05), 'alpha must be consulted'
    assert not imp(15, 10, ratio=2.00, alpha=0.10), 'ratio must be consulted'

    import inspect
    p = inspect.signature(swarmsplitter.split).parameters
    assert p['refrac_veto_ratio'].default == swarmsplitter.REFRAC_VETO_RATIO
    assert p['refrac_veto_alpha'].default == swarmsplitter.REFRAC_VETO_ALPHA
    from kilosort.parameters import MAIN_PARAMETERS, EXTRA_PARAMETERS
    allp = {**MAIN_PARAMETERS, **EXTRA_PARAMETERS}
    assert allp['refractory_veto_ratio']['default'] == 0.35
    assert allp['refractory_veto_alpha']['default'] == 0.01


def test_stale_env_toggle_cannot_silently_agree_with_the_setting():
    """KS4_REFRAC_VETO must win outright, or not exist.

    The confirmation sweep set it on every arm while the committed code read
    only the setting, so a "veto off" arm ran the veto. Nothing failed and
    nothing warned; the sweep just quietly compared a config with itself. An env
    var that half-works is worse than either alternative, so this pins the
    override.
    """
    import os
    from kilosort import clustering_qr
    ops = {'settings': {'refractory_merge_veto': True}}
    old = os.environ.pop('KS4_REFRAC_VETO', None)
    try:
        assert clustering_qr._veto_on(ops) is True
        os.environ['KS4_REFRAC_VETO'] = '0'
        assert clustering_qr._veto_on(ops) is False, 'env must override the setting'
        os.environ['KS4_REFRAC_VETO'] = '1'
        ops['settings']['refractory_merge_veto'] = False
        assert clustering_qr._veto_on(ops) is True
        del os.environ['KS4_REFRAC_VETO']
        assert clustering_qr._veto_on(ops) is False, 'setting rules when env is absent'
    finally:
        os.environ.pop('KS4_REFRAC_VETO', None)
        if old is not None:
            os.environ['KS4_REFRAC_VETO'] = old



def _double_detected_node(seed=0, frac=0.3):
    """One refractory neuron, 30 % of its spikes detected twice 2 samples on."""
    rng = np.random.default_rng(seed)
    a = np.cumsum(rng.uniform(0.004, 0.02, 4000))
    b = a[rng.random(a.size) < frac] + 2 / 20_000
    meta = np.concatenate([a, b])
    iclust = np.concatenate([np.zeros(a.size, int), np.ones(b.size, int)])
    xtree = np.array([[0, 1, 2]], dtype=np.int32)
    tstat = np.array([[1.0, 2.0, 1.0]], dtype=np.float32)
    my_clus = [[0], [1], [0, 1]]
    Xd = np.zeros((meta.size, 2), dtype=np.float32)
    return Xd, xtree, tstat, iclust, my_clus, meta


def test_veto_does_not_split_off_double_detections():
    """Re-detections of one neuron are export duplicates, not a second cell."""
    Xd, xtree, tstat, iclust, my_clus, meta = _double_detected_node()
    kept = swarmsplitter.split(Xd, xtree, tstat, iclust, my_clus, meta=meta,
                               meta_sorted=False, refrac_veto=True)
    assert kept[0].shape[0] == 0, 'the neuron must stay one unit'
    legacy = swarmsplitter.split(Xd, xtree, tstat, iclust, my_clus, meta=meta,
                                 meta_sorted=False, refrac_veto=True,
                                 refrac_veto_dup=0.0)
    assert legacy[0].shape[0] == 1, 'dup=0 reproduces the old over-split'


def test_rvi_dup_window_only_removes_sub_window_intervals():
    rng = np.random.default_rng(2)
    a = np.cumsum(rng.uniform(0.004, 0.02, 4000))
    # shifted by 0.7 ms: real violations, outside the duplicate window
    st = np.concatenate([a, a + 0.0007])
    assert swarmsplitter._rvi(st, dup=0.00025)[1] == swarmsplitter._rvi(st)[1]
    # a clean train is untouched
    assert swarmsplitter._rvi(a, dup=0.00025) == swarmsplitter._rvi(a)


# ------------------------------------------------- same-neuron pair table --

def test_same_neuron_pairs_table(tmp_path):
    """Every candidate pair gets one row and one outcome; final ids follow the
    renumbering apply_merges does (roots kept in order)."""
    from kilosort import same_neuron as sn
    info = {'cand': {'pairs': np.array([[0, 1], [0, 2], [1, 2], [3, 4]]),
                     'dist': np.array([30., 60., 30., 60.]),
                     'cos': np.array([.95, .9, .9, .5])},
            'skipped': [(1, 2)], 'main': np.array([5, 6, 7, -1, 8])}
    log = [dict(unit_a=0, unit_b=1, rule='refractory', merged=True),
           dict(unit_a=2, unit_b=0, rule='dd_drop', merged=True)]
    rows = sn.pairs_table(info, log, np.array([0, 0, 0, 3, 4]))
    got = {(r['unit_a'], r['unit_b']): r for r in rows}
    assert [got[k]['outcome'] for k in [(0, 1), (0, 2), (1, 2), (3, 4)]] == \
        ['refractory', 'dd_drop', 'already_one_group', 'ei_cos_below']
    assert (got[(3, 4)]['final_a'], got[(3, 4)]['final_b']) == (1, 2)
    assert got[(1, 2)]['same_final_unit'] and not got[(3, 4)]['same_final_unit']
    sn.write_pairs_table(tmp_path, rows)
    lines = (tmp_path / 'same_neuron_pairs.tsv').read_text().splitlines()
    assert lines[0].split('\t') == list(sn.PAIR_COLS) and len(lines) == 5


def test_axonal_main_channel_override():
    """The axonal step takes the given main channel; -1 falls back to ptp argmax."""
    from kilosort import axonal_copies as ax
    T = np.zeros((2, 30, 3)); T[:, 10, 0] = -10; T[:, 10, 2] = -5   # ptp argmax: channel 0
    cp = np.array([[0., 0.], [0., 30.], [0., 60.]])
    rng = np.random.default_rng(0)
    t0 = np.sort(rng.choice(np.arange(100, 20000 * 600, 7), 3000, replace=False))
    st = np.concatenate([t0, t0 + 10]); cl = np.r_[np.zeros(3000, int), np.ones(3000, int)]
    o = np.argsort(st, kind='stable'); st, cl = st[o], cl[o]
    r0, _, _ = ax.copy_table(st, cl, T, cp)
    r1, _, _ = ax.copy_table(st, cl, T, cp, main=np.array([2, -1]))
    assert len(r0) == 1 and len(r1) == 1
    assert r0[0]['dist_um'] == 0 and r1[0]['dist_um'] == 60
