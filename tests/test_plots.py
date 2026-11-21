"""Unit tests for 80M-spike safe plotting helpers in kilosort.plots."""
import numpy as np
import torch

from kilosort import plots


def test_scatter_subsample_idx():
    assert plots._scatter_subsample_idx(100, limit=500) is None
    idx = plots._scatter_subsample_idx(2_000_000, limit=1000)
    assert idx.shape == (1000,)
    assert idx[0] == 0 and idx[-1] == 1_999_999
    assert np.all(np.diff(idx) > 0)


def test_plot_drift_scatter_no_inplace_mutation_and_subsamples(tmp_path):
    rng = np.random.default_rng(0)
    st0 = np.column_stack([
        rng.uniform(0, 100, 1000),
        rng.uniform(0, 3840, 1000),
        rng.uniform(1, 200, 1000),
    ])
    orig = st0.copy()
    plots.plot_drift_scatter(st0, tmp_path, tmin=0)
    assert np.array_equal(st0, orig), 'plot_drift_scatter must not mutate st0 in place'
    assert (tmp_path / 'drift_scatter.png').exists()


def test_plot_diagnostics_bincount_and_spike_positions(tmp_path):
    n_units = 5
    Wall0 = torch.randn(n_units, 10, 6)
    clu0 = np.array([0, 0, 2, 4, 4, 4], dtype=np.int32)
    ops = {
        'wPCA': torch.randn(6, 61),
        'settings': {'fs': 30000.0},
    }
    plots.plot_diagnostics(Wall0, clu0, ops, tmp_path)
    assert (tmp_path / 'diagnostics.png').exists()

    pos = np.random.default_rng(1).uniform(0, 100, (len(clu0), 2)).astype(np.float32)
    np.save(tmp_path / 'spike_positions.npy', pos)
    is_ref = np.array([True, False, True, False, True])
    plots.plot_spike_positions(clu0, is_ref, tmp_path)
    assert (tmp_path / 'spike_positions.png').exists()
