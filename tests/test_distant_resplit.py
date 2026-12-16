"""Unit tests for YASS-inspired distant/axonal EI-channel resplit (`resplit.run_distant`)."""
import numpy as np
import torch

from kilosort import resplit


def _refractory_train(rng, rate_hz, dur_s, fs=20000.0, ref_ms=2.0):
    t = []
    cur = int(0.05 * fs)
    end = int((dur_s - 0.05) * fs)
    ref = int(round(ref_ms * fs / 1000.0))
    while cur < end:
        isi = int(rng.exponential(fs / rate_hz))
        cur += max(isi, ref)
        if cur < end:
            t.append(cur)
    return np.asarray(t, dtype=np.int64)


class _SyntheticBfile:
    def __init__(self, data, batch_size, nt):
        self.data = data  # (n_chan, n_samples) float32
        self.NT = int(batch_size)
        self.nt = int(nt)
        self.imin = 0
        self.batch_downsampling = 1
        self.n_samples = int(data.shape[1])
        self.n_batches = self.n_samples // self.NT

    def padded_batch_to_torch(self, ibatch, ops=None):
        s0 = ibatch * self.NT
        s1 = s0 + self.NT
        out = torch.zeros((self.data.shape[0], self.NT + 2 * self.nt), dtype=torch.float32)
        lo = max(0, s0 - self.nt)
        hi = min(self.n_samples, s1 + self.nt)
        out[:, (lo - (s0 - self.nt)):(hi - (s0 - self.nt))] = torch.from_numpy(self.data[:, lo:hi])
        return out


def test_distant_resplit_separates_locally_identical_overlapping_somas(monkeypatch):
    rng = np.random.default_rng(101)
    fs = 20000.0
    nt = 61
    n_pcs = 6
    n_chan = 48
    dur_s = 30.0
    batch_size = 20000  # 1s batches -> 30 batches
    n_samples = int(dur_s * fs)

    # 1D/2D 30 um grid (48 channels: 6 x 8)
    gx, gy = np.meshgrid(30.0 * np.arange(8), 30.0 * np.arange(6))
    xc = gx.ravel().astype(np.float32)
    yc = gy.ravel().astype(np.float32)

    # Two independent refractory neurons merged into unit 0, plus one clean neuron in unit 1
    t_a = _refractory_train(rng, 25.0, dur_s, fs)
    t_b = _refractory_train(rng, 25.0, dur_s, fs)
    t_clean = _refractory_train(rng, 20.0, dur_s, fs)

    # Synthetic whitened recording: unit-variance noise + spikes
    data = rng.normal(0.0, 1.0, size=(n_chan, n_samples)).astype(np.float32)
    tgrid = np.arange(nt) - nt // 2
    wave = (-np.exp(-0.5 * (tgrid / 3.0) ** 2)).astype(np.float32)
    # Identical local soma waveform at ch 0 for BOTH A and B!
    # Distinct distant axons (> 150 um away): A on ch 22..23, B on ch 45..46
    for t in t_a:
        sl = slice(t - nt // 2, t + nt // 2 + 1)
        data[0, sl] += 12.0 * wave
        data[22, sl] += 6.0 * wave
        data[23, sl] += 5.0 * wave
    for t in t_b:
        sl = slice(t - nt // 2, t + nt // 2 + 1)
        data[0, sl] += 12.0 * wave
        data[45, sl] += 6.0 * wave
        data[46, sl] += 5.0 * wave
    for t in t_clean:
        sl = slice(t - nt // 2, t + nt // 2 + 1)
        data[10, sl] += 10.0 * wave

    st_times = np.r_[t_a, t_b, t_clean]
    true_lbl = np.r_[np.zeros(t_a.size, int), np.ones(t_b.size, int), np.full(t_clean.size, 2, int)]
    clu = np.r_[np.zeros(t_a.size + t_b.size, int), np.ones(t_clean.size, int)]
    o = np.argsort(st_times, kind='stable')
    st_times, true_lbl, clu = st_times[o], true_lbl[o], clu[o]

    st = np.zeros((st_times.size, 3), dtype=np.float64)
    st[:, 0] = st_times
    st[:, 1] = clu  # template id 0 or 1

    # Orthonormal wPCA with wave as PC0
    w0 = wave / np.linalg.norm(wave)
    M = np.random.default_rng(0).normal(size=(nt, n_pcs)).astype(np.float32)
    M[:, 0] = w0
    Q, _ = np.linalg.qr(M)
    wPCA = torch.from_numpy(Q.T.copy())

    nC = 4
    iCC = np.zeros((nC, n_chan), dtype=np.int64)
    for c in range(n_chan):
        d_c = np.hypot(xc - xc[c], yc - yc[c])
        iCC[:, c] = np.argsort(d_c)[:nC]
    iU = np.array([0, 10], dtype=np.int64)
    tF = torch.ones((st_times.size, nC, n_pcs), dtype=torch.float32)
    Wall = torch.zeros((2, n_chan, n_pcs), dtype=torch.float32)
    Wall[0, 0, 0] = 12.0
    Wall[1, 10, 0] = 10.0

    ops = dict(
        fs=fs, nt=nt, nt0min=nt // 2, batch_size=batch_size,
        iCC=torch.from_numpy(iCC), iU=torch.from_numpy(iU), wPCA=wPCA,
        probe=dict(xc=xc, yc=yc),
    )
    bfile = _SyntheticBfile(data, batch_size, nt)

    monkeypatch.delenv('KILOSORT_NO_DISTANT_RESPLIT', raising=False)
    clu_new, Wall_new, stats = resplit.run_distant(ops, bfile, st, clu, tF, Wall, torch.device('cpu'))

    assert stats['done'] and stats['n_splits'] == 1, stats
    assert Wall_new.shape[0] == 3
    # Clean unit 1 must be 100% untouched
    assert np.all(clu_new[true_lbl == 2] == 1)
    # Merged unit 0 must separate A and B with > 98% accuracy
    pred_ab = clu_new[true_lbl < 2]
    true_ab = true_lbl[true_lbl < 2]
    # Map predicted {0, 2} -> {0, 1}
    p_bin = (pred_ab == 2).astype(int)
    acc = max(float((p_bin == true_ab).mean()), float((p_bin != true_ab).mean()))
    assert acc > 0.98, f"Expected >0.98 separation on distant axons, got {acc:.4f}"

    # EI pre-screen: zero distant energy skips unit without touching bfile
    E_local_only = torch.zeros((2, n_chan, nt), dtype=torch.float32)
    E_local_only[0, 0] = torch.from_numpy(12.0 * wave)
    E_local_only[1, 10] = torch.from_numpy(10.0 * wave)
    reads = []
    orig_read = bfile.padded_batch_to_torch

    def _counting_read(ib, ops_arg=None):
        reads.append(ib)
        return orig_read(ib, ops_arg)

    bfile.padded_batch_to_torch = _counting_read
    clu_pre, Wall_pre, stats_pre = resplit.run_distant(
        ops, bfile, st, clu, tF, Wall, torch.device('cpu'), E=E_local_only)
    assert stats_pre['done'] and stats_pre['n_candidates'] == 0 and stats_pre['n_splits'] == 0
    assert len(reads) == 0, f"Expected 0 bfile reads when E has no distant energy, got {len(reads)}"
    assert np.array_equal(clu_pre, clu) and Wall_pre is Wall

    # EI pre-screen with real distant energy still splits cleanly
    E_with_far = E_local_only.clone()
    E_with_far[0, 22] = torch.from_numpy(3.0 * wave)
    clu_far, Wall_far, stats_far = resplit.run_distant(
        ops, bfile, st, clu, tF, Wall, torch.device('cpu'), E=E_with_far)
    assert stats_far['done'] and stats_far['n_splits'] == 1 and Wall_far.shape[0] == 3
    p_bin_far = (clu_far[true_lbl < 2] == 2).astype(int)
    acc_far = max(float((p_bin_far == true_ab).mean()), float((p_bin_far != true_ab).mean()))
    assert acc_far > 0.98
    bfile.padded_batch_to_torch = orig_read

    # Switch disables cleanly
    monkeypatch.setenv('KILOSORT_NO_DISTANT_RESPLIT', '1')
    clu_skip, Wall_skip, stats_skip = resplit.run_distant(ops, bfile, st, clu, tF, Wall, torch.device('cpu'))
    assert stats_skip['skipped'] and Wall_skip is Wall and np.array_equal(clu_skip, clu)
