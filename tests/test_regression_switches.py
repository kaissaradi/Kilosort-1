"""End-to-end regression test comparing all kernel optimizations ON vs OFF."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')

SWITCHES = [
    'KILOSORT_NO_FUSED_DETECT',
    'KILOSORT_NO_FUSED_PEEL',
    'KILOSORT_NO_FUSED_PEAKS',
    'KILOSORT_NO_FAST_KPP',
    'KILOSORT_NO_PEEL_COND',
    'KILOSORT_NO_PEEL_STORE',
    'KILOSORT_NO_PEEL_LUT',
    'KILOSORT_NO_GRAPH_PEEL',
]

_RUNNER = r'''
import json, sys, numpy as np, torch
from kilosort.run_kilosort import run_kilosort
cfg = json.loads(sys.argv[1])
ops = np.load(cfg['ops'], allow_pickle=True).item()
s = dict(ops['settings']); s['filename'] = cfg['bin']; s['results_dir'] = cfg['out']
s.pop('data_dir', None)
torch.use_deterministic_algorithms(True, warn_only=True)
run_kilosort(settings=s, probe=ops['probe'], filename=cfg['bin'], results_dir=cfg['out'],
             data_dtype='int16', invert_sign=bool(ops.get('invert_sign', True)),
             do_CAR=bool(ops.get('do_CAR', False)), save_extra_vars=False, save_plots=False)
'''


def _sort(tmp, name, env_extra):
    out = tmp / name
    env = {k: v for k, v in os.environ.items() if k not in SWITCHES}
    env.update(env_extra, CUBLAS_WORKSPACE_CONFIG=':4096:8', KILOSORT_NO_PLOTS='1')
    cfg = json.dumps(dict(ops=os.environ['KS_REGRESSION_OPS'], bin=str(tmp / 'slice.bin'), out=str(out)))
    r = subprocess.run([sys.executable, '-c', _RUNNER, cfg], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return out


@pytest.mark.slow
@cuda
@pytest.mark.skipif(not (os.environ.get('KS_REGRESSION_BIN') and os.environ.get('KS_REGRESSION_OPS')),
                    reason='set KS_REGRESSION_BIN and KS_REGRESSION_OPS')
def test_all_optimizations_on_vs_off_give_identical_sorts(tmp_path):
    ops = np.load(os.environ['KS_REGRESSION_OPS'], allow_pickle=True).item()
    n_chan = int(ops['settings']['n_chan_bin'])
    seconds = float(os.environ.get('KS_REGRESSION_SECONDS', 60))
    n = int(seconds * float(ops['settings'].get('fs', 20000)))
    src = np.memmap(os.environ['KS_REGRESSION_BIN'], dtype=np.int16, mode='r')
    src = src[:src.size // n_chan * n_chan].reshape(-1, n_chan)
    np.ascontiguousarray(src[:n]).tofile(tmp_path / 'slice.bin')
    on = _sort(tmp_path, 'on', {})
    off = _sort(tmp_path, 'off', {s: '1' for s in SWITCHES})
    for f in ('spike_times.npy', 'spike_clusters.npy', 'templates.npy', 'amplitudes.npy'):
        a, b = np.load(on / f), np.load(off / f)
        assert a.shape == b.shape and np.array_equal(a, b), f
    assert (on / 'cluster_KSLabel.tsv').read_text() == (off / 'cluster_KSLabel.tsv').read_text()
