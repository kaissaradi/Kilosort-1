import math

import numpy as np
import pytest
from scipy.special import pdtr
from scipy.stats import poisson

from kilosort import CCG, swarmsplitter


def reference_refract(cluster_ids, spike_times, acg_threshold=0.2,
                      ccg_threshold=0.25, isi_threshold=0.0,
                      isi_min_spikes=500):
    n_clusters = cluster_ids.max() + 1
    is_refractory = np.zeros(n_clusters)
    contamination = np.zeros(n_clusters)

    for cluster_id in range(n_clusters):
        unit_times = spike_times[cluster_ids == cluster_id]
        if len(unit_times) > 10 and unit_times.max() != unit_times.min():
            is_refractory[cluster_id], _, contamination[cluster_id] = \
                CCG.check_CCG(
                    unit_times, acg_threshold=acg_threshold,
                    ccg_threshold=ccg_threshold
                )
        if (not is_refractory[cluster_id] and isi_threshold > 0
                and len(unit_times) >= isi_min_spikes):
            st_sorted = np.sort(unit_times)
            if CCG.isi_violation_rate(st_sorted) < isi_threshold:
                is_refractory[cluster_id] = True

    return is_refractory.astype(bool), contamination


def test_refract_matches_reference_for_sorted_spikes():
    rng = np.random.default_rng(42)
    cluster_ids = rng.choice(np.array([0, 1, 3, 7]), size=2_000)
    spike_times = np.sort(rng.uniform(0, 120, size=cluster_ids.size))

    expected_labels, expected_contamination = reference_refract(
        cluster_ids, spike_times
    )
    labels, contamination = CCG.refract(cluster_ids, spike_times)

    assert labels.dtype == bool
    np.testing.assert_array_equal(labels, expected_labels)
    np.testing.assert_array_equal(contamination, expected_contamination)


def test_refract_matches_reference_for_unordered_spikes():
    rng = np.random.default_rng(43)
    cluster_ids = rng.integers(0, 5, size=1_000)
    spike_times = rng.uniform(0, 120, size=cluster_ids.size)

    expected_labels, expected_contamination = reference_refract(
        cluster_ids, spike_times
    )
    labels, contamination = CCG.refract(cluster_ids, spike_times)

    np.testing.assert_array_equal(labels, expected_labels)
    np.testing.assert_array_equal(contamination, expected_contamination)


def test_refract_distinguishes_clean_and_refractory_violating_units():
    clean_times = np.arange(0, 10, 0.05)
    contaminated_times = np.sort(
        np.column_stack((clean_times, clean_times + 0.001)).ravel()
    )
    spike_times = np.concatenate((clean_times, contaminated_times))
    cluster_ids = np.concatenate((
        np.zeros(clean_times.size, dtype=np.int64),
        np.ones(contaminated_times.size, dtype=np.int64),
    ))
    order = np.argsort(spike_times, kind='stable')

    labels, contamination = CCG.refract(
        cluster_ids[order], spike_times[order]
    )

    assert labels.tolist() == [True, False]
    assert contamination[0] < contamination[1]


def test_refract_accepts_empty_spike_vectors():
    labels, contamination = CCG.refract(np.array([], dtype=np.int64),
                                         np.array([]))

    assert labels.dtype == bool
    assert labels.size == 0
    assert contamination.size == 0


def test_refract_accepts_negative_cluster_ids():
    """Negative labels used to crash bincount; must return finite tables."""
    # Two clusters at -1 and 0 with enough spikes for CCG.
    st_a = np.arange(0.0, 5.0, 0.05)
    st_b = np.arange(0.01, 5.0, 0.05)
    cluster_ids = np.concatenate([
        np.full(st_a.size, -1, dtype=np.int64),
        np.zeros(st_b.size, dtype=np.int64),
    ])
    spike_times = np.concatenate([st_a, st_b])
    order = np.argsort(spike_times, kind='stable')
    labels, contam = CCG.refract(cluster_ids[order], spike_times[order])
    assert labels.dtype == bool
    assert labels.size == 2  # min=-1, max=0 → offset table length 2
    assert np.all(np.isfinite(contam))


def test_isi_fallback_rescues_clean_units():
    """A cluster with low ISI violations but borderline ACG gets rescued."""
    rng = np.random.default_rng(99)
    # Clean cell: 5000 spikes, ~28 Hz, no refractory violations
    st_clean = np.sort(rng.uniform(0, 180, size=5000))
    # Remove any ISI < 2ms
    while True:
        isi = np.diff(st_clean)
        bad = np.where(isi < 0.002)[0]
        if len(bad) == 0:
            break
        st_clean = np.delete(st_clean, bad + 1)
    cluster_ids = np.zeros(len(st_clean), dtype=np.int64)

    # Without ISI fallback
    labels_old, _ = CCG.refract(cluster_ids, st_clean,
                                isi_threshold=0)
    # With ISI fallback
    labels_new, _ = CCG.refract(cluster_ids, st_clean,
                                isi_threshold=0.01, isi_min_spikes=500)

    # If ACG already passes, both agree. If ACG fails, ISI should rescue.
    if not labels_old[0]:
        assert labels_new[0], (
            'ISI fallback should rescue a clean unit that fails the ACG test')
    else:
        assert labels_new[0]


def test_isi_fallback_does_not_rescue_contaminated_units():
    """A contaminated cluster stays MUA even with the ISI fallback on."""
    rng = np.random.default_rng(100)
    clean = np.sort(rng.uniform(0, 180, size=2000))
    # Add 5% ISI violations (spikes 0.5ms after each existing spike)
    violations = clean[:100] + 0.0005
    contaminated = np.sort(np.concatenate([clean, violations]))
    cluster_ids = np.zeros(len(contaminated), dtype=np.int64)

    labels, _ = CCG.refract(cluster_ids, contaminated,
                            isi_threshold=0.01, isi_min_spikes=500)
    assert not labels[0], 'contaminated unit should stay MUA'


def test_isi_fallback_disabled_when_threshold_zero():
    """isi_threshold=0 reproduces the old ACG-only behavior."""
    rng = np.random.default_rng(42)
    cluster_ids = rng.choice(np.array([0, 1, 3, 7]), size=2_000)
    spike_times = np.sort(rng.uniform(0, 120, size=cluster_ids.size))

    old_ref, old_contam = reference_refract(
        cluster_ids, spike_times, isi_threshold=0)
    labels, contam = CCG.refract(cluster_ids, spike_times, isi_threshold=0)

    np.testing.assert_array_equal(labels, old_ref)
    np.testing.assert_array_equal(contam, old_contam)


def test_compute_ccg_empty_trains_no_crash():
    K, T = CCG.compute_CCG(np.zeros(0), np.zeros(0))
    assert T == 0.0
    assert K.shape[0] == 1001
    assert K.sum() == 0


def test_check_ccg_empty_and_zero_span():
    # Empty
    is_ref, cross, R12 = CCG.check_CCG(np.array([]))
    assert is_ref is False and cross is False
    # All equal times → T==0
    is_ref, cross, R12 = CCG.check_CCG(np.array([1.0, 1.0, 1.0]))
    assert is_ref is False and cross is False
    # Non-degenerate still returns a finite R12
    times = np.arange(0, 5, 0.05)
    is_ref, cross, R12 = CCG.check_CCG(times)
    assert np.isfinite(R12)


def test_isi_fallback_is_off_by_default():
    """A random, non-refractory train must not be labeled good by default.

    The ISI fallback at 0.01 passes ANY Poisson train under ~6.7 Hz (about
    rate * 1.5 ms of its intervals fall below 1.5 ms), and a good cluster may
    anchor a final merge. It shipped ON by default in 3d2e8fd; turning it off
    raised precision on two ground truths with recall unchanged (2026-09-22).
    """
    from kilosort.parameters import EXTRA_PARAMETERS
    assert EXTRA_PARAMETERS['isi_threshold']['default'] == 0.0

    rng = np.random.default_rng(1)
    rate, dur = 4.0, 1800.0                      # 7200 spikes, no refractory
    st = np.sort(rng.uniform(0.0, dur, int(rate * dur)))
    assert CCG.isi_violation_rate(st) < 0.01     # the fallback WOULD pass it
    labels, _ = CCG.refract(np.zeros(st.size, dtype=np.int64), st)
    assert not labels[0]                         # default: ACG test only -> mua


# ---------------------------------------------------------------------------
# Pair count of the cross-correlogram dip test (CCG_metrics cross=True).
# An auto-correlogram counts each pair twice (+lag and -lag), a
# cross-correlogram once. The old code halved both, so a cross test used half
# of the evidence. The corrected test is opt-in per call (pair_count=True);
# KILOSORT_NO_CCG_PAIR_COUNT=1 turns it off everywhere.
# ---------------------------------------------------------------------------

_SWITCH = 'KILOSORT_NO_CCG_PAIR_COUNT'


def _set_switches(monkeypatch, off=False):
    if off:
        monkeypatch.setenv(_SWITCH, '1')
    else:
        monkeypatch.delenv(_SWITCH, raising=False)


def _frozen_ccg_metrics(st1, st2, K, T, nbins, tbin):
    """CCG_metrics as it was before the cross keyword (5d1a3d2), verbatim."""
    K = K.copy()
    irange1 = np.hstack((np.arange(1,nbins//2), np.arange(3*nbins//2, 2*nbins)))
    irange2 = np.arange(nbins-50, nbins-10)
    irange3 = np.arange(nbins+10, nbins+50)

    R00 = K[irange1].sum() / (len(irange1) * tbin * len(st1) * len(st2) /T)
    R1 = K[irange2].sum() / (len(irange2) * tbin * len(st1) * len(st2) /T)
    R2 = K[irange3].sum() / (len(irange3) * tbin * len(st1) * len(st2) /T)
    R01 = np.maximum(R1, R2)

    Q00 = np.maximum(K[irange2].mean(), K[irange3].mean())
    Q00 = np.maximum(Q00, K[irange1].mean())

    K[nbins] = 0

    Ri = np.zeros(10,)
    Qi = np.zeros(10,)
    for i in range(1,11):
        irange = np.arange(nbins-i, nbins+i+1)
        Ri0 = K[irange].sum() / (2*i*tbin*len(st1)*len(st2)/T)
        Ri[i-1] = Ri0

        n = K[irange].sum()/2
        lam = Q00 * i

        p = 1/2 * (1 + math.erf((n-lam)/(1e-10 + 2*lam)**.5))

        Qi[i-1] = p

    R12 = np.min(Ri) / (1e-10 + np.maximum(R00, R01))
    Q12 = np.min(Qi)
    return R12, Q12, Q00


def _refractory_train(rng, n, duration, dead=0.002):
    """n spikes over about `duration` s, no interval shorter than `dead`."""
    return np.cumsum(dead + rng.exponential(duration / n - dead, n))


def _one_neuron_cut_in_two():
    """One refractory neuron (4400 spikes, 750 s, 2 ms dead time) whose spikes
    are dealt at random, 7 % to B and the rest to A: the measured case of a
    317-spike fragment of a ~4100-spike neuron. Seed 2 gives exactly 317."""
    rng = np.random.default_rng(2)
    st = _refractory_train(rng, 4400, 750.0)
    in_b = rng.random(st.size) < 0.07
    return st[~in_b], st[in_b]


def _metrics(st1, st2, cross):
    K, T = CCG.compute_CCG(st1, st2)
    return CCG.CCG_metrics(st1, st2, K, T, nbins=500, tbin=1/1000, cross=cross)


@pytest.mark.parametrize('kind', ['hand', 'random'])
def test_ccg_metrics_cross_pair_count(kind):
    nbins, tbin, T = 500, 1/1000, 750.0
    st1, st2 = np.zeros(320), np.zeros(4100)       # only their lengths are used
    if kind == 'hand':
        K = np.full(2*nbins + 1, 2.0)               # baseline 2 counts per bin
        K[nbins-3:nbins+4] = 0                      # empty central +-3 bins
    else:
        K = np.random.default_rng(5).poisson(2.0, 2*nbins + 1).astype(float)
    K0 = K.copy()

    # cross=False: identical to the frozen pre-change formula.
    old = CCG.CCG_metrics(st1, st2, K, T, nbins=nbins, tbin=tbin, cross=False)
    assert old == _frozen_ccg_metrics(st1, st2, K0, T, nbins, tbin)
    assert CCG.CCG_metrics(st1, st2, K, T, nbins=nbins, tbin=tbin) == old
    np.testing.assert_array_equal(K, K0)

    new = CCG.CCG_metrics(st1, st2, K, T, nbins=nbins, tbin=tbin, cross=True)
    np.testing.assert_array_equal(K, K0)
    assert new[0] == old[0] and new[2] == old[2]    # R12, Q00 untouched
    if kind == 'hand':
        # Independent of CCG_metrics: Q00 = 2 by construction, window i holds
        # 2*i+1 bins of which the central 7 are empty.
        Q00 = 2.0
        sums = [2.0 * max(0, 2*i + 1 - 7) for i in range(1, 11)]
        want = min(poisson.cdf(s, 2*i*Q00) for i, s in zip(range(1, 11), sums))
        assert new[2] == Q00
        assert new[1] == pytest.approx(want, rel=1e-12, abs=0)
        assert new[1] < old[1]


def test_ccg_metrics_cross_empty_baseline_is_one():
    """lam == 0 (no counts at all) must give p = 1, not nan."""
    K = np.zeros(1001)
    R12, Q12, Q00 = CCG.CCG_metrics(np.zeros(10), np.zeros(10), K, 10.0,
                                    nbins=500, tbin=1/1000, cross=True)
    assert Q00 == 0 and Q12 == 1.0


def test_pdtr_equals_poisson_cdf():
    """CCG_metrics uses pdtr for speed; it must be the Poisson lower tail."""
    n = np.arange(0, 61)[:, None]
    lam = np.logspace(-6, np.log10(200), 200)[None, :]
    want = poisson.cdf(n, lam)
    got = pdtr(n, lam)
    diff = np.max(np.abs(got - want))
    print(f'\npdtr vs poisson.cdf, n 0..60, lam 1e-6..200: max |diff| = {diff:.3g}')
    assert diff <= 1e-12
    # K sums are floats holding integers: same result as the integer.
    np.testing.assert_array_equal(pdtr(n.astype(float), lam), got)
    # lam = 0 (guarded in CCG_metrics anyway) and n = 0. pdtr(0, lam) is off
    # exp(-lam) by up to 1.4e-14 relative (lam ~165, value ~1e-72), and is
    # identical there to poisson.cdf.
    assert pdtr(0.0, 0.0) == 1.0 and pdtr(5.0, 0.0) == 1.0
    np.testing.assert_allclose(pdtr(0.0, lam), np.exp(-lam), rtol=1e-13, atol=0)


def test_auto_correlogram_unchanged_by_pair_count(monkeypatch):
    """One train: pair_count and the off switch change nothing."""
    rng = np.random.default_rng(11)
    trains = [_refractory_train(rng, 3000, 600.0),
              np.sort(rng.uniform(0, 600.0, 3000))]  # one non-refractory too
    for st in trains:
        _set_switches(monkeypatch)
        ref_ccg = CCG.check_CCG(st)
        ref_last = {}
        ref_sw = swarmsplitter.check_CCG(st, info=ref_last)
        for off in (False, True):
            _set_switches(monkeypatch, off=off)
            assert CCG.check_CCG(st, pair_count=True) == ref_ccg
            last = {}
            assert swarmsplitter.check_CCG(st, pair_count=True,
                                           info=last) == ref_sw
            assert last == ref_last


def test_default_cross_call_is_the_old_test(monkeypatch):
    """pair_count=False (the default) is the pre-change test, exactly."""
    _set_switches(monkeypatch)
    A, B = _one_neuron_cut_in_two()
    K, T = CCG.compute_CCG(A, B)
    R12, Q12, Q00 = _frozen_ccg_metrics(A, B, K, T, 500, 1/1000)
    want = (R12 < 0.2 and Q12 < .2, R12 < 0.2 and Q12 < .05, R12)
    assert CCG.check_CCG(A, B, acg_threshold=0.2, ccg_threshold=0.2) == want
    assert CCG.check_CCG(A, B, acg_threshold=0.2, ccg_threshold=0.2,
                         pair_count=False) == want
    last = {}
    swarmsplitter.check_CCG(A, B, info=last)
    assert (last['R12'], last['Q12'], last['Q00']) == (R12, Q12, Q00)


def test_cut_neuron_passes_cross_test(monkeypatch):
    A, B = _one_neuron_cut_in_two()
    assert (A.size, B.size) == (4083, 317)

    R_new, Q_new, _ = _metrics(A, B, cross=True)
    R_old, Q_old, _ = _metrics(A, B, cross=False)
    print(f'\ncut neuron 4083/317: R12={R_new:.3f} '
          f'Q12 old={Q_old:.4f} new={Q_new:.4f}')
    assert R_new == R_old == 0.0                    # no coincidence at all
    assert Q_old > 0.07                             # old: clearly fails < .05
    assert Q_new < 0.04                             # new: clearly passes

    def passes(pair_count):
        return bool(CCG.check_CCG(A, B, acg_threshold=0.2, ccg_threshold=0.2,
                                  pair_count=pair_count)[1])

    _set_switches(monkeypatch)
    assert passes(True) and not passes(False)
    _set_switches(monkeypatch, off=True)              # off switch: old test
    assert not passes(True) and not passes(False)


def test_independent_trains_rarely_pass_cross_test(monkeypatch):
    _set_switches(monkeypatch)
    passed_new = passed_old = 0
    for seed in range(20):
        rng = np.random.default_rng(1000 + seed)
        A = _refractory_train(rng, 4100, 750.0)
        B = _refractory_train(rng, 320, 750.0)
        passed_new += bool(CCG.check_CCG(A, B, acg_threshold=0.2,
                                         ccg_threshold=0.2, pair_count=True)[1])
        passed_old += bool(CCG.check_CCG(A, B, acg_threshold=0.2,
                                         ccg_threshold=0.2)[1])
    print(f'\nindependent 4100/320, 20 seeds: pass new={passed_new} '
          f'old={passed_old}')
    assert passed_new <= 3


def test_swarmsplitter_uses_pair_count(monkeypatch):
    A, B = _one_neuron_cut_in_two()
    _, Q_new, _ = _metrics(A, B, cross=True)
    _, Q_old, _ = _metrics(A, B, cross=False)

    def run(**kw):
        last = {}
        flags = [bool(v) for v in swarmsplitter.check_CCG(A, B, info=last,
                                                          **kw)]
        return flags[1], last['Q12']

    _set_switches(monkeypatch)
    assert run(pair_count=True) == (True, Q_new)
    assert run() == (False, Q_old)
    # The tree gate does not opt in: refractoriness keeps the old test.
    assert swarmsplitter.refractoriness(A, B) == 0
    _set_switches(monkeypatch, off=True)
    assert run(pair_count=True) == (False, Q_old)
