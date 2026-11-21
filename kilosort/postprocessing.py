from numba import njit
from numba.types import bool_
import numpy as np
import torch

from kilosort.clustering_qr import xy_templates, get_data_cpu
from kilosort.utils import group_indices_by_label


@njit(cache=True)
def remove_duplicates(spike_times, spike_clusters, dt=15):
    '''Removes same-cluster spikes that occur within `dt` samples.

    Uses a dense last-time table indexed by cluster id instead of a typed
    dictionary. That keeps the same first-keep / refractory-window rule while
    avoiding per-spike hash lookups on the common dense 0..N-1 cluster labels.
    Negative cluster ids are supported via a min-offset (historical dict path
    allowed any hashable id; stock export uses non-negative labels).

    Note: fixed-type ``@njit("(int64[:], int32[:], int32)")`` broke the default
    ``dt=15`` (Numba treated the omitted arg as a non-matching type). Inference
    + cache keeps the same int64/int32 paths while allowing 2-arg calls.
    '''
    n = spike_times.size
    keep = np.zeros(n, dtype=bool_)
    if n == 0:
        return spike_times, spike_clusters, keep

    min_cluster = spike_clusters[0]
    max_cluster = spike_clusters[0]
    for i in range(1, n):
        c = spike_clusters[i]
        if c > max_cluster:
            max_cluster = c
        if c < min_cluster:
            min_cluster = c

    # Offset so table index is always >= 0 even when labels are negative.
    offset = -min_cluster if min_cluster < 0 else 0
    table_size = max_cluster + offset + 1

    # Sentinel so the first spike of every cluster is kept (matches the old
    # "t0 = t - dt" initialization for unseen labels).
    last_t = np.empty(table_size, dtype=np.int64)
    seen = np.zeros(table_size, dtype=bool_)

    for i in range(n):
        t = spike_times[i]
        c = spike_clusters[i] + offset
        if not seen[c]:
            last_t[c] = t
            seen[c] = True
            keep[i] = True
        elif t >= last_t[c] + dt:
            last_t[c] = t
            keep[i] = True

    return spike_times[keep], spike_clusters[keep], keep


def compute_spike_positions(st, tF, ops):
    '''Get x,y positions of spikes relative to probe.'''
    # Determine channel weightings for nearest channels
    # based on norm of PC features. Channels that are far away have 0 weight,
    # determined by `ops['settings']['position_limit']`.

    # Get indexing variables from ops and move to CPU (same as tF).
    cpu = torch.device('cpu')
    icc_mask = ops['iCC_mask'].to(cpu)
    iU = ops['iU'].to(cpu)
    iCC = ops['iCC'].to(cpu)

    # Weightings from norm of temporal features
    tmass = torch.norm(tF, 2, dim=-1)
    tmask = icc_mask[:, iU[st[:,1]]].T
    tmass = tmass * tmask
    # clamp avoids 0/0 → NaN when a spike has all-zero weights (e.g. fully
    # masked channels or zero features). Bit-identical when sum >= 1e-12.
    tmass = tmass / tmass.sum(1, keepdim=True).clamp_min(1e-12)

    # Get x,y coordinates of nearest channels (as_tensor shares storage when
    # xc/yc are already numpy float arrays — avoids an extra host copy).
    xc = torch.as_tensor(ops['xc'])
    yc = torch.as_tensor(ops['yc'])
    chs = iCC[:, iU[st[:,1]]]
    xc0 = xc[chs.T]
    yc0 = yc[chs.T]

    # Estimate spike positions as weighted sum of coordinates of nearby channels.
    xs = (xc0 * tmass).sum(1).numpy()
    ys = (yc0 * tmass).sum(1).numpy()

    return xs, ys


def make_pc_features(ops, spike_templates, spike_clusters, tF):
    '''Get PC Features and corresponding indices for export to Phy.

    NOTE: This function will update tF in-place!

    Parameters
    ----------
    ops : dict
        Dictionary of state variables updated throughout the sorting process.
        This function is intended to be used with the final state of ops, after
        all sorting has finished.
    spike_templates : np.ndarray
        Vector of template ids with shape `(n_spikes,)`. This is equivalent to
        `st[:,1]`, where `st` is returned by `template_matching.extract`.
    spike_clusters : np.ndarray
        Vector of cluster ids with shape `(n_pikes,)`. This is equivalent to
        `clu` returned by `template_matching.merging_function`.
    tF : torch.Tensor
        Tensor of pc features as returned by `template_matching.extract`,
        with shape `(n_spikes, nearest_chans, n_pcs)`.

    Returns
    -------
    tF : torch.Tensor
        As above, but with some data replaced so that features are associated 
        with the final clusters instead of templates. The second and third
        dimensions are also swapped to conform to the shape expected by Phy.
    feature_ind : np.ndarray
        Channel indices associated with the data present in tF for each cluster,
        with shape `(n_clusters, nearest_chans)`.
    
    '''

    # xy: template centers, iC: channels associated with each template
    xy, iC = xy_templates(ops)
    n_templates = iC.shape[1]
    # One stable group-by over spikes: avoids per-cluster full scans of
    # `spike_clusters == i` and a second `np.unique` over the whole vector.
    groups = group_indices_by_label(spike_clusters)
    n_chans = ops['nearest_chans']
    # Hoist the spike_templates -> long tensor cast out of the per-cluster loop.
    # get_data_cpu casts PID on every call; with ~1000 clusters that re-converted
    # the full n_spikes vector ~1000 times. get_data_cpu already skips the cast
    # when handed a long tensor, so this is the same values by construction.
    # Measured at ~39% of make_pc_features, ~1% of a production sort.
    spike_templates_np = np.asarray(spike_templates, dtype=np.int64)
    spike_templates_t = torch.as_tensor(spike_templates_np, dtype=torch.long)
    # Pre-group spike indices by template once so get_data_cpu does not scan
    # the entire spike vector (up to 80M+ spikes) once per cluster.
    tmpl_groups = group_indices_by_label(spike_templates_np)
    # Size feature_ind by max label + 1 so gapped ids (0,2,5) do not IndexError.
    # Contiguous 0..K-1 (normal export path) → shape (K, n_chans) as before.
    if groups:
        max_label = max(groups.keys())
        n_rows = max_label + 1 if max_label >= 0 else len(groups)
    else:
        n_rows = 0
    feature_ind = np.zeros((n_rows, n_chans), dtype=np.uint32)

    for i, idxs in groups.items():
        if i < 0 or i >= n_rows:
            # Negative / out-of-range labels: skip rather than crash Phy export.
            continue
        # Get templates associated with cluster (often just 1)
        iunq = np.unique(spike_templates_np[idxs])
        # Boolean mask over templates (not spikes) for get_data_cpu
        ix = torch.zeros(n_templates, dtype=torch.bool)
        ix[iunq] = True
        parts = [tmpl_groups[int(t)] for t in iunq if int(t) in tmpl_groups]
        if not parts:
            continue
        if len(parts) == 1:
            igood_arr = parts[0]
        else:
            igood_arr = np.sort(np.concatenate(parts))
        # Get PC features for all spikes detected with those templates (Xd),
        # and the indices in tF where those spikes occur (igood).
        Xd, igood, ichan = get_data_cpu(
            ops, xy, iC, spike_templates_t, tF, None, None,
            dmin=ops['dmin'], dminx=ops['dminx'], ix=ix, merge_dim=False,
            igood=torch.as_tensor(igood_arr, dtype=torch.long),
            )
        # Cluster with no matching templates/channels: skip rather than crash
        # Phy export on edge-case remaps.
        if Xd is None or igood is None or len(igood) == 0:
            continue

        # Take mean of features across spikes, find channels w/ largest norm
        spike_mean = Xd.mean(0)
        chan_norm = torch.linalg.norm(spike_mean, dim=1)
        sorted_chans, ind = torch.sort(chan_norm, descending=True)
        # Local neighborhood can be narrower than nearest_chans (sparse probes /
        # merged multi-template clusters). Clamp so we never IndexError; pad
        # feature_ind with zeros for unused slots (Phy-safe).
        n_use = min(int(n_chans), int(Xd.shape[1]), int(ind.numel()))
        if n_use <= 0:
            continue
        tF[igood, :n_use] = Xd[:, ind[:n_use], :]
        feature_ind[i, :n_use] = ichan[ind[:n_use]].cpu().numpy()

    # Swap last 2 dimensions to get ordering Phy expects
    tF = torch.permute(tF, (0, 2, 1))

    return tF, feature_ind
