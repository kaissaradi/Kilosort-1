"""Full-resolution whitened electrical images (EIs) per unit for post-sort merge."""
import logging

import numpy as np
import torch

logger = logging.getLogger(__name__)

MAX_SPIKES_PER_UNIT = 300
MIN_SPIKES = 20
SIG_FACTOR = 3.0     # channel kept when mean energy > 3x expected noise energy
ALIGN_SLACK = 20     # samples the EI may shift to place its trough at nt0min


def _batch_positions(ops, bfile, st, mode):
    """(batch index, sample index inside the padded batch) for every spike."""
    nt = ops['nt']
    bs = int(ops['batch_size']) if 'batch_size' in ops else int(ops['settings']['batch_size'])
    bd = int(getattr(bfile, 'batch_downsampling', 1))
    fs = float(ops['fs'])
    if mode == 'detect':
        ib = st[:, 4].astype(np.int64)
        xy1 = np.rint((st[:, 0] - ib * bd * bs / fs) * fs).astype(np.int64) + nt
    else:
        c0 = st[:, 0].astype(np.int64)
        ib = np.floor_divide(c0 - ops['nt0min'] + nt // 2, bd * bs)
        ib = np.clip(ib, 0, int(bfile.n_batches) - 1)
        xy1 = c0 - ib * bd * bs + nt + nt // 2 - ops['nt0min']
    return ib, xy1


def unit_eis(ops, bfile, st, clu, n_units, mode, device=torch.device('cuda'), seed=0,
             return_shift=False, batches=None):
    """Return (E, cnt[, shift]): (n_units, n_chan, nt) whitened EIs aligned to trough."""
    nt = ops['nt']
    S = ALIGN_SLACK
    clu = np.asarray(clu).astype(np.int64)
    ib, xy1 = _batch_positions(ops, bfile, st, mode)
    NTpad = int(bfile.NT) + 2 * int(bfile.nt)
    ok = (xy1 - nt // 2 - S >= 0) & (xy1 + nt // 2 + S < NTpad) & (clu >= 0) & (clu < n_units)
    if batches is not None:
        ok &= np.isin(ib, batches)
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(ok)
    idx = idx[rng.permutation(idx.size)]
    srt = np.argsort(clu[idx], kind='stable')
    cs = clu[idx][srt]
    rank = np.empty(idx.size, np.int64)
    rank[srt] = np.arange(idx.size) - np.searchsorted(cs, cs)
    idx = np.sort(idx[rank < MAX_SPIKES_PER_UNIT])

    n_chan = int(ops['Nchan'])
    L = nt + 2 * S
    S1 = torch.zeros((n_units, n_chan, L), device=device)
    S2 = torch.zeros((n_units, n_chan), device=device)
    cnt = torch.zeros(n_units, device=device)
    tw = torch.arange(-(nt // 2) - S, nt // 2 + 1 + S, device=device)
    ib_idx = ib[idx]
    b_ord = np.argsort(ib_idx, kind='stable')
    ib_sorted = ib_idx[b_ord]
    idx_sorted = idx[b_ord]
    uniq_b, b_starts = np.unique(ib_sorted, return_index=True)
    b_ends = np.r_[b_starts[1:], idx_sorted.size]
    if uniq_b.size:
        if getattr(bfile, '_iter_batches_supports_ids', False):
            batch_iter = zip(uniq_b, b_starts, b_ends,
                             bfile.iter_batches(ops, batch_ids=uniq_b))
        else:
            batch_iter = ((b, s0, s1, bfile.padded_batch_to_torch(int(b), ops))
                          for b, s0, s1 in zip(uniq_b, b_starts, b_ends))
        for b, s0, s1, X in batch_iter:
            sel_all = idx_sorted[s0:s1]
            for k0 in range(0, sel_all.size, 1000):
                sel = sel_all[k0:k0 + 1000]
                t = torch.as_tensor(xy1[sel], device=device)
                clips = X[:, t.unsqueeze(1) + tw].permute(1, 0, 2).contiguous()
                u = torch.as_tensor(clu[sel], device=device)
                S1.index_add_(0, u, clips)
                S2.index_add_(0, u, (clips[:, :, S:S + nt] ** 2).sum(-1))
                cnt.index_add_(0, u, torch.ones(u.numel(), device=device))
    n = cnt.clamp_min(1)
    M = S1 / n[:, None, None]
    core = M[:, :, S:S + nt]
    e_mean = (core ** 2).sum(-1)
    var = (S2 / n[:, None] - e_mean).clamp_min(0)
    keep = e_mean > SIG_FACTOR * var / n[:, None]
    M = M * keep[..., None]
    main = (core * keep[..., None]).pow(2).sum(-1).argmax(1)
    w = M[torch.arange(n_units, device=device), main]
    c0 = S + ops['nt0min']
    win = w[:, c0 - S:c0 + S + 1]
    shift = win.argmin(1) - S
    ar = torch.arange(nt, device=device)
    gi = (S + shift)[:, None] + ar[None]
    E = torch.gather(M, 2, gi[:, None, :].expand(n_units, n_chan, nt)).contiguous()
    good = cnt >= MIN_SPIKES
    E[~good] = 0
    nk = keep[good].sum(1).float()
    logger.info(f'ei_peel EIs ({mode}): {int(good.sum())} of {n_units} units from {int(cnt.sum())} spikes in '
                f'{np.unique(ib[idx]).size} batches; significant channels per unit median '
                f'{float(nk.median()) if nk.numel() else 0:.0f}; |shift| median '
                f'{float(shift[good].abs().float().median()) if good.any() else 0:.0f} samples')
    if return_shift:
        return E, cnt, shift
    return E, cnt
