"""No spike may leave the sorter outside [0, n_samples), and every per-spike
output must stay row-aligned.

20260505A/data019: the final merge shifted an absorbed unit's spikes by the
template lag (merging_function, `st[idx, 0] -= dt`), a spike detected at
sample 0 became sample -1, and save_to_phy wrote it to every per-spike array.
"""
import importlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kilosort import collision_templates, io, template_matching

# `kilosort.run_kilosort` the attribute is the function; get the module.
run_kilosort = importlib.import_module('kilosort.run_kilosort')

from test_io_export_contract import _export_inputs, patched_export_dependencies  # noqa: F401


def test_drop_spikes_outside_recording_keeps_rows_aligned():
    st = np.array([[-1, 0, 1], [0, 1, 1], [5, 2, 1], [99, 3, 1], [100, 4, 1]],
                  dtype=np.float64)
    clu = np.arange(5, dtype=np.int32) + 10
    tF = torch.arange(5, dtype=torch.float32).reshape(5, 1, 1)
    st2, clu2, tF2 = template_matching.drop_spikes_outside_recording(
        st, clu, tF, 100, 'test')
    np.testing.assert_array_equal(st2[:, 0], [0, 5, 99])
    np.testing.assert_array_equal(clu2, [11, 12, 13])
    np.testing.assert_array_equal(tF2.flatten().numpy(), [1, 2, 3])
    np.testing.assert_array_equal(st2[:, 1], [1, 2, 3])


@pytest.mark.parametrize('first_dt, last_dt', [(1, 0), (0, -1), (1, -1)])
def test_cluster_spikes_drops_spikes_a_merge_shift_moves_outside(
        monkeypatch, first_dt, last_dt):
    """Merge lag shift moves the spike at sample 0 to -1 / the one at
    n_samples-1 to n_samples: cluster_spikes must not return either."""
    n_samples = 100
    st = np.array([[0, 0, 1], [10, 1, 1], [50, 0, 1], [99, 1, 1]], np.float64)
    tF = torch.arange(4, dtype=torch.float32).reshape(4, 1, 1)
    Wall = torch.ones((2, 1, 1))

    monkeypatch.setattr(run_kilosort.clustering_qr, 'run',
                        lambda ops, st, tF, **kw: (np.array([0, 1, 0, 1]), Wall))

    def merge(ops, Wall, clu, st, tF, **kw):
        st = st.copy()
        st[0, 0] -= first_dt      # as merging_function: st[idx, 0] -= dt
        st[3, 0] -= last_dt
        return Wall, clu, np.ones(2, bool), st, tF

    monkeypatch.setattr(template_matching, 'merging_function', merge)
    monkeypatch.setattr(collision_templates, 'resolve_collision_units',
                        lambda ops, Wall, clu, st, tF: (Wall, clu, st, tF))
    ops = {'settings': {'ei_peel': False, 'coincidence_frac_thresh': 0.0}}
    bfile = SimpleNamespace(n_samples=n_samples)

    clu, Wall, st2, tF2 = run_kilosort.cluster_spikes(
        st, tF, ops, torch.device('cpu'), bfile)

    t = st2[:, 0]
    assert t.min() >= 0 and t.max() < n_samples
    assert len(st2) == len(clu) == tF2.shape[0] == 4 - (first_dt != 0) - (last_dt != 0)
    # surviving rows keep their own cluster and features
    kept_feat = tF2.flatten().numpy().astype(int)
    np.testing.assert_array_equal(clu, np.array([0, 1, 0, 1])[kept_feat])
    np.testing.assert_array_equal(st2[:, 1], st[kept_feat, 1])


@pytest.mark.parametrize('t0, t1, n_samples', [(-1, 20, None), (10, 100, 100)])
def test_save_to_phy_rejects_times_outside_recording(
        tmp_path, patched_export_dependencies, t0, t1, n_samples):  # noqa: F811
    st, clu, tF, Wall, probe, ops = _export_inputs()
    st[:, 0] = [t0, t1]
    if n_samples is not None:
        ops['n_samples'] = n_samples
    result_dir = tmp_path / 'results'
    with pytest.raises(ValueError, match='spike time'):
        io.save_to_phy(st, clu, tF, Wall, probe, ops, imin=0,
                       results_dir=result_dir)
    assert not result_dir.exists()


def test_save_to_phy_final_check_rejects_desynchronised_outputs(
        tmp_path, patched_export_dependencies, monkeypatch):  # noqa: F811
    """A dedup step that returns a mask not matching its times must stop the
    export before any per-spike array is written."""
    st, clu, tF, Wall, probe, ops = _export_inputs()
    ops['n_samples'] = 100
    monkeypatch.setattr(
        io, 'remove_duplicates',
        lambda times, clusters, dt: (times, clusters, np.array([False, True])))
    result_dir = tmp_path / 'results'
    with pytest.raises(ValueError, match='row counts|kept_spikes'):
        io.save_to_phy(st, clu, tF, Wall, probe, ops, imin=0,
                       results_dir=result_dir)
    assert not (result_dir / 'spike_times.npy').exists()
    assert not (result_dir / 'amplitudes.npy').exists()


def _good():
    return {
        'spike_times': np.array([0, 3, 3, 99], np.int64),
        'spike_clusters': np.array([0, 1, 0, 1], np.int32),
        'amplitudes': np.ones(4, np.float32),
        'spike_positions': np.zeros((4, 2)),
    }


def test_check_spike_outputs_accepts_valid_set():
    io.check_spike_outputs(_good(), 100, 2, imin=0, n_input_spikes=5,
                           kept_spikes=np.array([1, 1, 0, 1, 1], bool))


def _drop_last_amp(d):
    d['amplitudes'] = d['amplitudes'][:-1]


def _first_time_minus_one(d):
    d['spike_times'][0] = -1


def _last_time_at_end(d):
    d['spike_times'][-1] = 100


def _unsorted(d):
    d['spike_times'][:2] = [5, 1]


def _float_times(d):
    d['spike_times'] = d['spike_times'].astype(float)


def _bad_cluster(d):
    d['spike_clusters'][0] = 2


@pytest.mark.parametrize('breaker, message', [
    (_drop_last_amp, 'row counts'),
    (_first_time_minus_one, 'before the first sample'),
    (_last_time_at_end, 'recording end'),
    (_unsorted, 'sorted'),
    (_float_times, 'integer'),
    (_bad_cluster, r'outside \[0, 2\)'),
])
def test_check_spike_outputs_raises_on_broken_set(breaker, message):
    d = _good()
    breaker(d)
    with pytest.raises(ValueError, match=message):
        io.check_spike_outputs(d, 100, 2)


def test_check_spike_outputs_respects_imin():
    d = _good()
    d['spike_times'] = d['spike_times'] + 1000
    io.check_spike_outputs(d, 100, 2, imin=1000)
    with pytest.raises(ValueError, match='before the first sample'):
        io.check_spike_outputs(d, 100, 2, imin=1001)
