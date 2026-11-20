import gc
import os
import logging
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks
from scipy.cluster.vq import kmeans
import faiss
from tqdm import tqdm 

from kilosort import fast_kpp, hierarchical, swarmsplitter
from kilosort.utils import (group_indices_by_label, log_performance,
                            is_cuda_device)

logger = logging.getLogger(__name__)


# Query rows per chunk for the GPU kNN. Bounds the (KNN_CHUNK x n_nodes)
# distance block: n_nodes is capped by max_sub=25000, so at 4096 this is
# ~410 MB peak extra device memory.
KNN_CHUNK = 4096


def _knn_gpu(Xd, Xsub, n_neigh, device):
    """Exact brute-force kNN, ranked the way faiss.IndexFlatL2 ranks.

    faiss ranks by -2<x,y> + ||y||^2, dropping the per-row-constant ||x||^2
    because it cannot change the ordering. We compute the same expression in
    the same float32 precision, so rounding behaviour on near-duplicate spikes
    is comparable rather than merely "close". Tie-breaking between exactly
    equidistant neighbors is not guaranteed identical to faiss (both answers
    are correct kNN); validated empirically on full-length sorts.

    Returns kn as int64 (n_samples, n_neigh), indices into Xsub, nearest first.
    """
    # On Ampere, float32 matmul may silently run in TF32 (10-bit mantissa).
    # That is a real loss of precision in the distances and would change which
    # neighbors are selected for spikes that sit close together. Force true
    # fp32 for the duration.
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        q = torch.from_numpy(Xd).to(device)
        b = torch.from_numpy(Xsub).to(device)
        bsq = (b * b).sum(1)

        out = torch.empty((q.shape[0], n_neigh), dtype=torch.int64, device=device)
        for i in range(0, q.shape[0], KNN_CHUNK):
            blk = q[i:i + KNN_CHUNK]
            score = blk @ b.T
            score.mul_(2.0).sub_(bsq)
            out[i:i + KNN_CHUNK] = torch.topk(score, n_neigh, dim=1,
                                              largest=True, sorted=True).indices
        return out.cpu().numpy()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def neigh_mat(Xd, nskip=1, n_neigh=10, max_sub=25000, device=None):
    # Xd is spikes by PCA features in a local neighborhood
    # finding n_neigh neighbors of each spike to a subset of every nskip spike

    # n_samples is the number of spikes, dim is number of features
    n_samples, dim = Xd.shape

    # Downsample feature matrix by selecting every `nskip`-th spike
    Xsub = Xd[::nskip]
    n1 = Xsub.shape[0]
    # If the downsampled matrix is still larger than max_sub,
    # downsample it further by selecting `max_sub` evenly distributed spikes.
    if (max_sub is not None) and (n1 > max_sub):
        n2 = n1 - max_sub
        idx, rev_idx = subsample_idx(n1, n2)
        Xsub = Xsub[idx]
    else:
        rev_idx = None

    # n_nodes are the # subsampled spikes
    n_nodes = Xsub.shape[0]
    if n_nodes == 0:
        raise ValueError('neigh_mat: empty neighbor subset (n_nodes==0)')
    # topk / faiss require k <= n_nodes; tiny centers can undershoot n_neigh.
    n_neigh = int(min(n_neigh, n_nodes))

    # search is much faster if array is contiguous
    Xd = np.ascontiguousarray(Xd)
    Xsub = np.ascontiguousarray(Xsub)

    # exact neighbor search ("brute force")
    # kn is n_spikes by n_neigh, contains integer indices into Xsub
    # Honor caller's device: pure-CPU fieldlab must not jump onto CUDA just
    # because a GPU is visible (OOM / non-repro "CPU" runs).
    use_gpu = (
        device is not None
        and getattr(device, 'type', None) == 'cuda'
        and torch.cuda.is_available()
    )
    if use_gpu:
        kn = _knn_gpu(Xd, Xsub, n_neigh, device)
    else:
        index = faiss.IndexFlatL2(dim)   # build the index
        index.add(Xsub)    # add vectors to the index
        _, kn = index.search(Xd, n_neigh)     # actual search

    # create sparse matrix version of kn with ones where the neighbors are
    # M is n_samples by n_nodes, adjacency matrix.
    # Avoid materializing a full ones(kn.shape) slab + 2D tile: one repeat +
    # ravel matches the old CSR contents exactly.
    # Self-edges (subset spike → its own node) are dropped before CSR build.
    # Historical path built CSR then M[skip_idx, j] = 0; scipy CSR __setitem__
    # is O(nnz) per write and dominated clustering setup on large centers.
    # Omitting structural zeros is identical for sum / SpMV (Mstats, maketree).
    skip_idx = np.arange(0, n_samples, nskip)
    if rev_idx is not None:
        skip_idx = skip_idx[rev_idx]
    rows = np.repeat(np.arange(n_samples, dtype=np.int64), n_neigh)
    cols = kn.ravel().astype(np.int64, copy=False)
    node_of_row = np.full(n_samples, -1, dtype=np.int64)
    node_of_row[skip_idx] = np.arange(n_nodes, dtype=np.int64)
    keep = node_of_row[rows] != cols
    M = csr_matrix(
        (np.ones(int(keep.sum()), np.float32),
         (rows[keep], cols[keep])),
        shape=(n_samples, n_nodes),
    )

    return kn, M



def Mstats(M, device=torch.device('cuda')):
    m = M.sum()
    ki = np.array(M.sum(1)).flatten()
    kj = np.array(M.sum(0)).flatten()
    # All-zero adjacency (e.g. single spike after self-edges removed) used to
    # produce 0/0 → NaN and poison hierarchical prepare.
    ki_sum = float(ki.sum())
    kj_sum = float(kj.sum())
    if ki_sum <= 0 or kj_sum <= 0 or float(m) == 0:
        ki = np.zeros_like(ki, dtype=np.float64)
        kj = np.zeros_like(kj, dtype=np.float64)
        m = 0.0
    else:
        ki = m * ki / ki_sum
        kj = m * kj / kj_sum

    ki = torch.from_numpy(ki).to(device)
    kj = torch.from_numpy(kj).to(device)
    
    return m, ki, kj


# Convergence is tested every this many iterations in cluster(). The test
# needs a GPU->CPU sync (~50 us), so it is amortized rather than run every
# iteration; the loop typically converges long before the 200-iter budget.
CHECK_EVERY = 5


def _veto_on(ops):
    """Is the refractory merge veto on for this run, and who said so?

    KS4_REFRAC_VETO exists because the arm scripts that first measured the veto
    used it, and for a while nothing read it: the confirmation sweep set it on
    every arm while the code took the value from the setting, so a "veto off"
    arm and a "veto on" arm were the same run. That failure was silent, which is
    the only reason it survived a whole sweep. The env var now wins outright and
    says so in the log, so a stale one can never quietly agree with you again.
    """
    val = bool(ops['settings'].get('refractory_merge_veto',
                                   swarmsplitter.REFRAC_VETO))
    env = os.environ.get('KS4_REFRAC_VETO')
    if env is not None:
        override = env.strip().lower() not in ('0', 'false', 'no', '')
        if override != val:
            logger.info('refractory merge veto: %s (KS4_REFRAC_VETO=%s '
                        'overrides the setting)', override, env)
        val = override
    return val
# Rounds of alternating assignment before the tree gets the labels; see the
# call site in run(). 200 is stock (run to the fixed point).
CLUSTER_ITERS = int(os.environ.get('KS4_CLUSTER_ITERS', 200))


def _counts_into(buf, idx_flat, ones, pen_row, pen_col, scale):
    """buf[r, c] = count of (r, c) in idx_flat, minus scale * pen_row[r] * pen_col[c].

    Mirrors `coo(...).to_dense() - scale * (pen_row.unsqueeze(-1) * pen_col)`
    exactly, but writes the penalty into the reused buffer and accumulates the
    counts on top of it instead of allocating intermediates. (-scale)*x ==
    -(scale*x) in IEEE, so folding the sign in is exact.
    """
    if pen_row is None:
        buf.zero_()
    else:
        torch.mul(pen_row.unsqueeze(-1), pen_col, out=buf)
        buf.mul_(-scale)
    buf.view(-1).scatter_add_(0, idx_flat, ones)
    return buf


# Rows k-means++ never assigned: [rows whose label the graph step changed,
# rows clustered from k-means++ labels]. run() resets it and logs it once.
_UNASSIGNED_STATS = [0, 0]

# Upper bound on the (rows x nclust) vote buffer in _relabel_unassigned.
_RELABEL_CHUNK_BYTES = 200 * 2**20


def _relabel_unassigned(iclust, unassigned, kn, nsub, nclust):
    """Give the rows no k-means++ seed took the label their graph nodes hold.

    kmeans_plusplus starts every row at label 0 and overwrites it only when a
    seed explains the row better than before, so a row no seed ever explains
    keeps 0 -- the label of seed 0's own rows. Two unrelated groups then start
    with one label, and the alternating assignment in cluster() never separates
    groups that start together. Measured on a real centre: ~5,900 of 54,616
    rows (low-amplitude spikes of one neuron) shared label 0 with 614 rows of a
    different neuron, and the tree got one leaf holding both.

    a. each subset node takes the majority label of the ASSIGNED rows that
       point to it (one vote per edge r -> kn[r, k]); ties go to the lowest
       label, and a node no assigned row points to has no label;
    b. each unassigned row takes the majority label of its neighbour nodes that
       have one (ties: lowest label). A row with no such neighbour keeps 0,
       which is what stock gives it.

    Plain neighbour votes, no modularity penalty: this only picks a starting
    label, the alternating loop does the rest. Returns (new iclust, number of
    rows whose label changed); iclust's dtype and device are kept.
    """
    device = iclust.device
    n_spikes = kn.shape[0]
    if n_spikes == 0:
        return iclust, 0
    lab = iclust.long()
    kn = kn.long()
    # Column nclust is a sink for votes that must not count, so no boolean
    # indexing (and no host sync) is needed to drop them.
    width = nclust + 1

    # a. node labels from the assigned rows
    src = torch.where(unassigned, torch.full_like(lab, nclust), lab)
    flat = (kn * width + src.unsqueeze(-1)).reshape(-1)
    votes = torch.bincount(flat, minlength=nsub * width).view(nsub, width)
    votes = votes[:, :nclust]
    node_has = votes.sum(1) > 0
    node_label = torch.argmax(votes, 1)
    del votes, flat, src

    # b. unassigned rows from their labelled neighbour nodes, in chunks
    rows = torch.nonzero(unassigned).squeeze(1)
    n_u = int(rows.numel())
    if n_u == 0:
        return iclust, 0
    chunk = max(1, _RELABEL_CHUNK_BYTES // (8 * width))
    new = iclust.clone()
    for i in range(0, n_u, chunk):
        r = rows[i:i + chunk]
        nb = kn[r]
        lab_nb = torch.where(node_has[nb], node_label[nb],
                             torch.full_like(nb, nclust))
        local = torch.arange(r.numel(), device=device).unsqueeze(-1)
        flat = (local * width + lab_nb).reshape(-1)
        v = torch.bincount(flat, minlength=r.numel() * width)
        v = v.view(r.numel(), width)[:, :nclust]
        has = v.sum(1) > 0
        pick = torch.where(has, torch.argmax(v, 1), lab[r])
        new[r] = pick.to(new.dtype)
    n_changed = int((new[rows] != iclust[rows]).sum())
    return new, n_changed


# Iterations at which the alternating-assignment loop's partition is captured
# for KS4_CLUSTER_TRACE. The loop starts at `nclust` k-means++ seeds and
# collapses; the final labels are 12.6% refractorily impossible and nothing
# downstream can subdivide them, so the question is whether the collapse ever
# passes through a partition that is finer AND cleaner on its way down.
_SNAP_ITERS = (0, 1, 2, 3, 5, 7, 10, 15, 25, 50, 100)


def cluster(Xd, iclust=None, kn=None, M=None, nskip=1, n_neigh=10, max_sub=25000,
            nclust=200, seed=1, niter=200, lam=0, device=torch.device('cuda'),
            verbose=False, snapshots=None, relabel_unassigned=True):
    # Numerically exact rewrite of the alternating-assignment loop:
    # scatter_add_ into two preallocated float64 buffers replaces the per-call
    # COO build/coalesce/densify (float64 matches the promotion stock gets
    # from ki/kj being numpy doubles, so results are bit-identical), and the
    # loop exits early once iclust reaches a fixed point -- the map
    # iclust -> isub -> iclust is deterministic, so every later iteration is
    # a no-op.
    #
    # relabel_unassigned: when the labels come from kmeans_plusplus, rows that
    # no seed ever took are given their graph neighbours' label before the
    # loop (see _relabel_unassigned); without it they share label 0 with seed
    # 0's rows. iclust_init is returned AFTER that step. The check-only switch
    # KILOSORT_NO_UNASSIGNED_RELABEL=1 restores the old labels.
    if kn is None:
        # kn: n_spikes by n_neigh with integer indices into the spike subset
        #     used for neighbor-finding determined by nskip.
        # M:  n_spikes by nsub, adjacency matrix representation of kn.
        kn, M = neigh_mat(
            Xd, nskip=nskip, n_neigh=n_neigh, max_sub=max_sub, device=device
        )
    elif M is None:
        # neigh_mat returns kn and M together and Mstats needs M, so a caller
        # that supplies precomputed neighbours must supply both. Without this
        # the next line raised UnboundLocalError, which named neither the
        # cause nor the fix. Upstream has the same hole; no in-tree caller
        # passes kn, so this path has never run in production.
        raise ValueError(
            'cluster(kn=...) also needs M=..., the adjacency matrix that '
            'neigh_mat returns alongside kn.')
    m, ki, kj = Mstats(M, device=device)

    if verbose:
        logger.debug(f'ki: {ki.nbytes / (2**20):.2f} MB, shape: {ki.shape}')
        logger.debug(f'kj: {kj.nbytes / (2**20):.2f} MB, shape: {kj.shape}')
        log_performance(logger, header='clustering_qr.cluster, after Mstats')

    Xg = Xd.to(device)
    kn = torch.from_numpy(kn).to(device)
    n_spikes, n_neigh = kn.shape
    nsub = M.shape[1]  # number of spikes in neighbor-finding subset

    if iclust is None:
        relabel = (relabel_unassigned and
                   not os.environ.get('KILOSORT_NO_UNASSIGNED_RELABEL'))
        if relabel:
            iclust_init, unassigned = kmeans_plusplus(
                Xg, niter=nclust, seed=seed, device=device, verbose=verbose,
                return_unassigned=True)
            iclust_init, n_changed = _relabel_unassigned(
                iclust_init, unassigned, kn, nsub, nclust)
            del unassigned
            _UNASSIGNED_STATS[0] += n_changed
        else:
            iclust_init =  kmeans_plusplus(Xg, niter=nclust, seed=seed,
                                           device=device, verbose=verbose)
        _UNASSIGNED_STATS[1] += n_spikes
        iclust = iclust_init.clone()
    else:
        iclust_init = iclust.clone()

    # Reused across all 2*niter assignments.
    bufS = torch.empty((nsub, nclust), dtype=torch.float64, device=device)
    bufN = torch.empty((n_spikes, nclust), dtype=torch.float64, device=device)
    ones_e = torch.ones(n_spikes * n_neigh, dtype=torch.float64, device=device)
    rows_off = torch.arange(n_spikes, device=device).unsqueeze(-1) * nclust

    # m==0 (no edges): lam/m is undefined; disable the modularity penalty so
    # assignments reduce to pure neighbor votes (and stay finite).
    use_lam = (lam > 0) and (float(m) != 0)
    scale = (lam / m) if use_lam else 0.0
    prev = None
    # The exit test compares iclust against its value CHECK_EVERY iterations
    # earlier, which detects any cycle of period p dividing CHECK_EVERY. That
    # is exact as long as CHECK_EVERY divides niter: the sequence is periodic
    # from the detection point on, and p divides the remaining iterations, so
    # the value stock would land on at index niter is the one we already have.
    can_exit = (niter % CHECK_EVERY == 0)

    for t in range(niter):
        # given iclust, reassign isub (rows are subset nodes, cols clusters)
        idxS = (kn * nclust + iclust.unsqueeze(-1)).flatten()
        kN = torch.bincount(iclust, minlength=nclust).double() if use_lam else None
        _counts_into(bufS, idxS, ones_e,
                     kj if use_lam else None, kN, scale)
        isub = torch.argmax(bufS, 1)

        # given isub, reassign iclust (rows are spikes, cols clusters)
        idxN = (rows_off + isub[kn]).flatten()
        kN = torch.bincount(isub, minlength=nclust).double() if use_lam else None
        _counts_into(bufN, idxN, ones_e,
                     ki if use_lam else None, kN, scale)
        iclust = torch.argmax(bufN, 1)

        if snapshots is not None and t in _SNAP_ITERS:
            snapshots.append(
                (t, torch.unique(iclust, return_inverse=True)[1].cpu().numpy())
            )

        if can_exit and (t + 1) % CHECK_EVERY == 0:
            if prev is not None and torch.equal(prev, iclust):
                break
            prev = iclust.clone()

    if verbose and niter > 0:
        logger.debug(f'isub: {isub.nbytes / (2**20):.2f} MB, shape: {isub.shape}')
        log_performance(logger, header='clustering_qr.cluster, after isub loop')

    del bufN
    _, iclust = torch.unique(iclust, return_inverse=True)
    nclust = int(iclust.max()) + 1

    # Final isub at the reduced cluster count, same as stock's trailing call.
    bufS = bufS[:, :nclust].contiguous()
    idxS = (kn * nclust + iclust.unsqueeze(-1)).flatten()
    kN = torch.bincount(iclust, minlength=nclust).double() if use_lam else None
    _counts_into(bufS, idxS, ones_e,
                 kj if use_lam else None, kN, scale)
    isub = torch.argmax(bufS, 1)

    return iclust.cpu().numpy(), isub.cpu().numpy(), M, iclust_init


def kmeans_plusplus(Xg, niter=200, seed=1, device=torch.device('cuda'),
                    verbose=False, return_unassigned=False):
    """k-means++ seeding. 44.5% of clustering_qr.run's time lives below here.

    return_unassigned=True returns (iclust, unassigned) instead of iclust:
    `unassigned` is a bool tensor on `device`, True for rows that no seed ever
    explained better than the previous ones. Those rows keep the initial label
    0, which is also the label of seed 0's own rows, so the two cannot be told
    apart from iclust alone. Labels and RNG use are the same either way.

    That share used to read "78-87%" and was stale: re-measured 2026-09-06 by
    wrapping whole functions over a real sort, run() splits as kmeans_plusplus
    44.5%, swarmsplitter.split 32.1%, neigh_mat 6.4%, the alternating-
    assignment loop ~8.3%. The number moved because fast_kpp and the CUDA-graph
    capture (§4, §5) took most of it out. Do not re-plan against the old figure.

    The body is unchanged and lives in _kmeans_plusplus_stock. fast_kpp runs
    the same loop without its two per-iteration host reads and returns None
    whenever it cannot show it took the branches stock would have, in which
    case the stock body runs and this is a no-op. See kilosort/fast_kpp.py.
    """
    def stock():
        return _kmeans_plusplus_stock(Xg, niter, seed, device, verbose)

    def stock_full():
        return _kmeans_plusplus_stock(Xg, niter, seed, device, verbose,
                                      return_unassigned=return_unassigned)

    # Both paths below call torch.manual_seed(seed) and np.random.seed(seed),
    # which reseed the PROCESS generators -- once per cluster centre, so a few
    # hundred times per sort. Stock does that, and the fast paths reproduce it
    # deliberately: fast_kpp's bit-identity argument is stated in terms of the
    # global stream, so the stream INSIDE this call must not change. Do not
    # swap in a local torch.Generator here; that is a different stream and it
    # would invalidate that argument in three places at once.
    #
    # What can change is what the CALLER sees. Reseeding a process generator
    # from inside a library call is a silent side effect on everything else
    # that draws from it. So save the state, let the body reseed exactly as it
    # always has, and hand the caller's state back on the way out.
    torch_state = torch.random.get_rng_state()
    numpy_state = np.random.get_state()
    cuda_states = (torch.cuda.get_rng_state_all()
                   if torch.cuda.is_available() else None)
    try:
        fast = fast_kpp.try_run(Xg, niter, seed, device, stock,
                                return_unassigned=return_unassigned)
        if fast is not None:
            return fast
        return stock_full()
    finally:
        torch.random.set_rng_state(torch_state)
        np.random.set_state(numpy_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _kmeans_plusplus_stock(Xg, niter=200, seed=1, device=torch.device('cuda'),
                           verbose=False, return_unassigned=False):
    # Xg is number of spikes by number of features.
    # We are finding cluster centroids and assigning each spike to a centroid.
    vtot = torch.norm(Xg, 2, dim=1)**2

    n1 = vtot.shape[0]
    if n1 > 2**24:
        # This subsampling step is just for the candidate spikes to be considered
        # as new centroids. Sometimes need to subsample v2 since
        # torch.multinomial doesn't allow more than 2**24 elements. We're just
        # using this to sample some spikes, so it's fine to not use all of them.
        n2 = n1 - 2**24   # number of spikes to remove before sampling
        idx, rev_idx = subsample_idx(n1, n2)
        rev_idx = torch.from_numpy(rev_idx).to(device)
        subsample = True
    else:
        subsample = False

    torch.manual_seed(seed)
    np.random.seed(seed)

    # Number of candidate cluster centroids to test on each iteration. The
    # fast path's guard is checked against this same number; keep them equal.
    ntry = fast_kpp.NTRY
    n_spikes = Xg.shape[0]
    # Track the best variance explained so far for each spike (vexp0) and its
    # cluster (iclust). The centroid matrix (mu) was stored but never read.
    vexp0 = torch.zeros(n_spikes, device = device)
    iclust = torch.zeros((n_spikes,), dtype = torch.int, device = device)

    if verbose:
        log_performance(logger, header='clustering_qr.kpp, after var init')

    # On every iteration we choose one new centroid to keep.
    # We track how well n centroids so far explain each spike.
    # We ask, if we were to add another centroid, which spikes would that
    # increase the explained variance for and by how much?
    # We use ntry candidates on each iteration.
    for j in range(niter):
        # v2 is the un-explained variance so far for each spike
        v2 = torch.relu(vtot - vexp0)

        # Sample up to ntry candidate centroids weighted by residual variance.
        # multinomial(..., replacement=False) requires enough positive mass and
        # enough positive-weight rows; late iters on low-rank MEA patches often
        # have n_pos < ntry (or sum==0) and used to raise RuntimeError.
        weights = v2[idx] if subsample else v2
        if float(weights.sum()) <= 0:
            break
        n_pos = int((weights > 0).sum().item())
        if n_pos <= 0:
            break
        n_draw = min(ntry, n_pos)
        draws = torch.multinomial(weights, n_draw, replacement=False)
        isamp = rev_idx[draws] if subsample else draws

        try:
            # The new centroids to be tested, sampled from the spikes in Xg.
            Xc = Xg[isamp]
            # Variance explained for each spike for the new centroids.
            vexp = 2 * Xg @ Xc.T - (Xc**2).sum(1)
            # Difference between variance explained for new centroids
            # and best explained variance so far across all iterations.
            # This gets relu-ed, since only the positive increases will actually
            # re-assign a spike to this new cluster
            dexp = torch.relu(vexp - vexp0.unsqueeze(1))
            # Sum all positive increases to determine additional explained variance
            # for each candidate centroid.
            vsum = dexp.sum(0)
            # Pick the candidate which increases explained variance the most 
            imax = torch.argmax(vsum)

            # For that centroid (Xc[imax]), determine which spikes actually get
            # more variance from it
            ix = dexp[:, imax] > 0

            iclust[ix] = j    # assign new cluster identity
            # Update variance explained for the spikes assigned to cluster j
            vexp0[ix] = vexp[ix, imax]

            # Delete large variables between iterations
            # to prevent excessive memory reservation.
            del(vexp)
            del(dexp)

        except torch.cuda.OutOfMemoryError:
            logger.debug(f"OOM in kmeans_plus_plus iter {j}, nsp: {Xg.shape[0]}, "
                         f"Xg size: {Xg.nbytes / (2**20):.2f} MB.")
            raise

    if verbose:
        log_performance(logger, header='clustering_qr.kpp, after loop')

    # NOTE: For very large datasets, we may end up needing to subsample Xg.
    # If the clustering above is done on a subset of Xg,
    # then we need to assign all Xgs here to get an iclust 
    # for ii in range((len(Xg)-1)//nblock +1):
    #     vexp = 2 * Xg[ii*nblock:(ii+1)*nblock] @ mu.T - (mu**2).sum(1)
    #     iclust[ii*nblock:(ii+1)*nblock] = torch.argmax(vexp, dim=-1)

    if return_unassigned:
        # vexp0 is written only where vexp > vexp0 >= 0, so a row still at 0
        # was never written: no seed took it, and its label 0 is the initial
        # value, not seed 0. Same test as fast_kpp._unassigned.
        return iclust, vexp0 == 0
    return iclust


def subsample_idx(n1, n2):
    """Get boolean mask and reverse mapping for evenly distributed subsample.
    
    Parameters
    ----------
    n1 : int
        Size of index. Index is assumed to be sequential and not contain any
        missing values (i.e. 0, 1, 2, ... n1-1).
    n2 : int
        Number of indices to remove to create a subsample. Removed indices are
        evenly spaced across 
    
    Returns
    -------
    idx : np.ndarray
        Boolean mask, True for indices to be included in the subset.
    rev_idx : np.ndarray
        Map between subset indices and their position in the original index.

    Examples
    --------
    >>> subsample_idx(6, 3)
    array([False,  True, False,  True,  True, False], dtype=bool),
    array([1, 3, 4], dtype=int64)

    """

    remove = np.round(np.linspace(0, n1-1, n2)).astype(int)
    idx = np.ones(n1, dtype=bool)
    idx[remove] = False
    # Also need to map the indices from the subset back to indices for
    # the full tensor.
    rev_idx = idx.nonzero()[0]

    return idx, rev_idx


def xy_templates(ops):
    iU = ops['iU'].cpu().numpy()
    iC = ops['iCC'][:, ops['iU']]
    # Normal templates use iU as physical-channel indices.  Residual
    # templates append virtual iCC columns, so their iU values are no longer
    # valid indices into xc/yc; registration stores the corresponding centers
    # explicitly in _template_xy.
    if '_template_xy' in ops:
        xy = torch.as_tensor(ops['_template_xy'], dtype=torch.float64)
    else:
        xcup, ycup = ops['xc'][iU], ops['yc'][iU]
        xy = torch.from_numpy(np.vstack((xcup, ycup)))
    if xy.shape[1] != iC.shape[1]:
        raise ValueError('template coordinates and channel maps have different counts')

    return xy, iC


def xy_up(ops):
    xcup, ycup = ops['xcup'], ops['ycup']
    xy = np.vstack((xcup, ycup))
    xy = torch.from_numpy(xy)
    iC = ops['iC'] 

    return xy, iC


def x_centers(ops):
    k = ops.get('x_centers', None)
    if k is not None:
        # Use this as the input for k-means, either a number of centers
        # or initial guesses.
        approx_centers = k
    else:
        # NOTE: This automated method does not work well for 2D array probes.
        #       We recommend specifying `x_centers` manually for that case.

        # Originally bin_width was set equal to `dminx`, but decided it's better
        # to not couple this behavior with that setting. A bin size of 50 microns
        # seems to work well for NP1 and 2, tetrodes, and 2D arrays. We can make
        # this a parameter later on if it becomes a problem.
        bin_width = 50
        min_x = ops['xc'].min()
        max_x = ops['xc'].max()

        # Make histogram of x-positions with bin size roughly equal to dminx,
        # with a bit of padding on either end of the probe so that peaks can be
        # detected at edges.
        num_bins = int((max_x-min_x)/(bin_width)) + 4
        bins = np.linspace(min_x - bin_width*2, max_x + bin_width*2, num_bins)
        hist, edges = np.histogram(ops['xc'], bins=bins)
        # Apply smoothing to make peak-finding simpler.
        smoothed = gaussian_filter(hist, sigma=0.5)
        peaks, _ = find_peaks(smoothed)
        # peaks are indices, translate back to position in microns
        approx_centers = [edges[p] for p in peaks]

        # Use these as initial guesses for centroids in k-means to get
        # a more accurate value for the actual centers. If there's one or none,
        # just look for one centroid.
        if len(approx_centers) <= 1: approx_centers = 1

    centers, distortion = kmeans(ops['xc'], approx_centers, seed=5330)

    # TODO: Maybe use distortion to raise warning if it seems too large?
    # "The mean (non-squared) Euclidean distance between the observations passed
    #  and the centroids generated. Note the difference to the standard definition
    #  of distortion in the context of the k-means algorithm, which is the sum of
    #  the squared distances."

    # For example, could raise a warning if this is greater than dminx*2?
    # Most probes should satisfy that criteria.

    return centers


def y_centers(ops):
    ycup = ops['ycup']
    dmin = ops['dmin']

    if os.environ.get('KS4_YCENTER_FIX', '') not in ('', '0'):
        # Symmetric tiling of the ACTUAL span. See the bug note below: the stock
        # grid anchors its first centre but not its last, which orphans the top
        # electrode row on some geometries. Tile the span into the whole number
        # of intervals closest to the requested 2*dmin spacing and take the
        # midpoints -- no centre is ever off-array, both edge rows are treated
        # alike, and the spacing stays within ~10% of 2*dmin.
        ymin, ymax = float(ycup.min()), float(ycup.max())
        span = ymax - ymin
        if span <= 0:
            return np.array([ymin])
        n = max(1, int(round(span / (2*dmin))))
        edges = np.linspace(ymin, ymax, n+1)
        return 0.5*(edges[:-1] + edges[1:])

    # BUG (measured 2026-08-18, ks4-validation): the first centre is pinned
    # dmin-1 above the bottom of the array so the bottom tile straddles the edge
    # correctly, but nothing anchors the LAST centre. It lands ~dmin-1 um off
    # the array, and when the span is close to a whole number of 2*dmin tiles
    # the top electrode row spills into a tile containing nothing but itself.
    # On the 512-ch 30x60 um array (y -450..450) at dmin 90 the groups hold
    # [3,3,3,3,3,1] electrode rows: row y=+450 is clustered alone against a
    # centre 89 um off-array. Cells there are destroyed -- a six-arm dmin sweep
    # on ratW10 lost 7 cells in total and ALL 7 sat on y=+450, 4 of the 8 cells
    # on that row at dmin 90, while dmin 60 (which tiles 900 um exactly and
    # orphans nothing) lost none. Varying dminx does not rescue them; only dmin
    # does, which is what identifies the y grid as the cause.
    #
    # Note the stock TODO below does NOT fix this: subtracting dmin/2 shifts
    # every centre but still leaves the last one unanchored and the top row
    # alone. Set KS4_YCENTER_FIX=1 for the symmetric tiling above.
    #
    # BUT THE FIX DOES NOT RESCUE THE LOST CELLS, so the orphaned group is NOT
    # the cause of the loss. A/B on ratW10 with KS4_YCENTER_FIX=1: at dmin 90
    # the same four cells die (ids 67, 57, 51, 63, all on y=+450), and at dmin
    # 75 the same one. Byte-different sorts, identical casualties. Giving row
    # +450 a proper four-row group changes nothing, which points upstream of
    # clustering entirely -- `spikedetect.template_centers` steps the universal
    # template grid `yup` by dmin/2, so dmin halves template density in y before
    # clustering runs, and an edge row has candidate templates on one side only.
    # The grid fix is kept because it is correct on its own terms and because
    # dmin 60 measured better with it (0.9755 vs 0.9698 spikes-in-good-units,
    # 71 vs 69 clean, both 0 lost), but it must not be described as fixing the
    # edge-cell loss.
    #
    # TODO: May want to add the -dmin/2 in the future to center these, but
    #       this changes the results for testing so we need to wait until we can
    #       check it with simulations.
    centers = np.arange(ycup.min()+dmin-1, ycup.max()+dmin+1, 2*dmin)# - dmin/2

    return centers


def get_nearest_centers(xy, xcent, ycent):
    # Get positions of all grouping centers
    ycent_pos, xcent_pos = np.meshgrid(ycent, xcent)
    ycent_pos = torch.from_numpy(ycent_pos.flatten())
    xcent_pos = torch.from_numpy(xcent_pos.flatten())
    # Compute distances from templates
    center_distance = (
        (xy[0,:] - xcent_pos.unsqueeze(-1))**2
        + (xy[1,:] - ycent_pos.unsqueeze(-1))**2
        )
    # Add some randomness in case of ties
    center_distance += 1e-20*torch.rand(center_distance.shape)
    # Get flattened index of x-y center that is closest to template
    minimum_distance = torch.min(center_distance, 0).indices

    return minimum_distance, xcent_pos, ycent_pos


# Centers whose CPU split step (maketree + split + new_clusters + templates)
# runs at once in run(). The results are applied in center order, so the
# output does not depend on this number. Not a setting. 8 was fastest on the
# data019 slice (first clustering 25.9 -> 20.3 s; 2 workers 20.7 s).
SPLIT_WORKERS = min(8, max(1, (os.cpu_count() or 2) // 2))


def run(ops, st, tF, mode='template', device=torch.device('cuda'),
        progress_bar=None, clear_cache=False, verbose=False):

    _UNASSIGNED_STATS[:] = [0, 0]

    if mode == 'template':
        xy, iC = xy_templates(ops)
        iclust_template = st[:,1].astype('int32')
        xcup, ycup = ops['xcup'], ops['ycup']
    else:
        xy, iC = xy_up(ops)
        iclust_template = st[:,5].astype('int32')
        xcup, ycup = ops['xcup'], ops['ycup']

    dmin = ops['dmin']
    dminx = ops['dminx']
    nskip = ops['settings']['cluster_downsampling']
    n_neigh = ops['settings']['cluster_neighbors']
    max_sub = ops['settings']['max_cluster_subset']
    seed = ops['settings']['cluster_init_seed']
    ycent = y_centers(ops)
    xcent = x_centers(ops)
    nsp = st.shape[0]
    nearest_center, _, _ = get_nearest_centers(xy, xcent, ycent)
    # get_data_cpu converts PID every center; hoist once (long tensor).
    iclust_template_t = torch.as_tensor(iclust_template).long()
    # Membership set: `ii not in nearest_center` on a torch tensor is a full
    # linear scan every empty lattice point (common on sparse MEA grids).
    # Also precompute boolean ix masks once so each occupied center does not
    # re-scan nearest_center (O(n_templates) per lattice point).
    occupied_centers = set(nearest_center.unique().tolist())
    total_centers = len(occupied_centers)
    n_templates = int(nearest_center.numel())
    center_ix = {}
    nearest_center_np = nearest_center.cpu().numpy()
    for lab, idxs in group_indices_by_label(nearest_center_np).items():
        ix = torch.zeros(n_templates, dtype=torch.bool)
        ix[idxs] = True
        center_ix[lab] = ix
    # Spike indices of each center, grouped once. get_data_cpu found them with
    # ix[PID].nonzero(), a pass over every spike for every center. The groups
    # are ascending, the order nonzero() returned.
    center_igood = {
        lab: torch.from_numpy(idxs.astype(np.int64, copy=False))
        for lab, idxs in group_indices_by_label(
            nearest_center_np[iclust_template]).items()}
    no_spikes = torch.zeros(0, dtype=torch.long)

    clu = np.zeros(nsp, 'int32')
    # Collect per-center templates then cat once — avoids O(n_centers)
    # quadratic realloc from repeated torch.cat on a growing Wall.
    wall_parts = []
    Nfilt = None
    nearby_chans_empty = 0
    nmax = 0
    prog = tqdm(np.arange(len(xcent)), miniters=20 if progress_bar else None,
                mininterval=10 if progress_bar else None)
    t = 0
    v = False
    n_pcs = ops['settings']['n_pcs']
    Nchan = ops['Nchan']

    split_ccg_thresh = ops['settings'].get(
        'split_ccg_threshold', swarmsplitter.SPLIT_CCG_THRESHOLD)
    refrac_veto = _veto_on(ops)
    refrac_veto_ratio = float(ops['settings'].get(
        'refractory_veto_ratio', swarmsplitter.REFRAC_VETO_RATIO))
    refrac_veto_alpha = float(ops['settings'].get(
        'refractory_veto_alpha', swarmsplitter.REFRAC_VETO_ALPHA))
    # The veto ignores double detections the export deletes anyway, using the
    # same window as that export step. Not a setting. The check-only switch
    # KILOSORT_NO_VETO_DEDUP=1 restores the old count (every interval).
    refrac_veto_dup = float(ops['settings'].get(
        'duplicate_spike_ms', swarmsplitter.REFRAC_VETO_DUP * 1000)) / 1000.0
    if os.environ.get('KILOSORT_NO_VETO_DEDUP'):
        refrac_veto_dup = 0.0

    def _postprocess(Xd, iclust, iclust0, M, st0, snaps, iclust_init_np,
                     igood, ichan):
        """Tree build + split + relabel + templates for one center.

        This runs on a worker thread while the main thread holds the GPU, so
        it must not touch CUDA at all. `kmeans_plusplus` captures a CUDA graph
        per center, and during a capture no other thread may issue a CUDA
        call -- not even the allocator free that dropping the last reference
        to a CUDA tensor triggers. Every argument here is a CPU tensor, a
        numpy array, or a scipy matrix. Keep it that way, and keep
        `log_performance` out: it reads `torch.cuda.memory_allocated`.
        """
        if snaps is not None:
            swarmsplitter.write_trace_stats(st0, snaps, iclust)
        if iclust_init_np is not None:
            swarmsplitter.write_init_stats(st0, iclust, iclust_init_np)

        xtree, tstat, my_clus = hierarchical.maketree(M, iclust, iclust0)
        xtree, tstat = swarmsplitter.split(
            Xd.numpy(), xtree, tstat, iclust, my_clus, meta=st0,
            split_ccg_threshold=split_ccg_thresh,
            refrac_veto=refrac_veto,
            refrac_veto_ratio=refrac_veto_ratio,
            refrac_veto_alpha=refrac_veto_alpha,
            refrac_veto_dup=refrac_veto_dup)
        iclust = swarmsplitter.new_clusters(iclust, my_clus, xtree, tstat)

        if st0 is not None and os.environ.get('KS4_SPLIT_STATS'):
            swarmsplitter.write_post_stats(st0, iclust)

        wall_part = mean_cluster_templates(Xd, iclust, ichan, Nchan, n_pcs)

        return iclust, igood, wall_part

    def _collect_pending(fut):
        """Apply a completed _postprocess result to clu/nmax/wall_parts."""
        nonlocal nmax, Nfilt
        iclust_r, igood_r, wall_r = fut.result()
        clu[igood_r] = iclust_r + nmax
        Nfilt = int(iclust_r.max() + 1)
        nmax += Nfilt
        wall_parts.append(wall_r)

    # The split step of several centers runs at once on CPU threads while the
    # main thread clusters the next centers on the GPU. Results are applied
    # strictly in center order (a FIFO of futures), so clu / nmax / wall_parts
    # come out exactly as in the serial loop. KS4_SPLIT_STATS and
    # KS4_CLUSTER_TRACE append per-center rows from the worker, so with either
    # on there is one worker and the rows keep their order.
    n_workers = (1 if (os.environ.get('KS4_SPLIT_STATS')
                       or os.environ.get('KS4_CLUSTER_TRACE'))
                 else max(1, int(SPLIT_WORKERS)))
    cpu_pool = ThreadPoolExecutor(n_workers)
    pending = deque()

    def _drain(keep):
        """Apply finished centers from the front of the queue, in center
        order; wait on the oldest while more than `keep` are queued."""
        while pending and (len(pending) > keep or pending[0].done()):
            _collect_pending(pending.popleft())

    try:
        for jj in prog:
            for kk in np.arange(len(ycent)):
                # Get data for all templates that were closest to this x,y center.
                ii = kk + jj*ycent.size
                if ii not in occupied_centers:
                    # No templates are nearest to this center, skip it.
                    continue
                else:
                    t += 1
                ix = center_ix[ii]
                ntemp = int(ix.sum())

                v = False
                if t % 10 == 0:
                    log_performance(
                        logger,
                        header=f'Cluster center: {ii} ({t}/{total_centers})'
                        )
                    if verbose:
                        v = True

                # The join for the previous center is NOT here. Joining before
                # this center's GPU work made the pool serial: the submit sat
                # at the bottom of the loop body and the join at the top, with
                # only bookkeeping between them, so nothing overlapped. Each
                # branch below joins immediately before it needs `nmax`.
                Xd, igood, ichan = get_data_cpu(
                    ops, xy, iC, iclust_template_t, tF, ycent[kk], xcent[jj],
                    dmin=dmin, dminx=dminx, ix=ix,
                    igood=center_igood.get(ii, no_spikes),
                    )
                if Xd is None:
                    nearby_chans_empty += 1
                    continue

                logger.debug(f'Center {ii} | Xd shape: {Xd.shape} | ntemp: {ntemp}')
                if verbose and Xd.nelement() > 10**8:
                    logger.info(f'Resetting cuda memory stats for Center {ii}')
                    # `device == torch.device('cuda')` is False for a real
                    # device, which is `cuda:0`, so that form never fired.
                    # Guard on the device TYPE, and never on
                    # torch.cuda.is_available() -- that reports the host, not
                    # the run, and passing a cpu device to a torch.cuda call
                    # raises. See kilosort.utils.is_cuda_device.
                    if is_cuda_device(device):
                        torch.cuda.reset_peak_memory_stats(device)
                    v = True
                if Xd.shape[0] < 1000:
                    # One cluster. Queued as an already finished result, so it
                    # is applied (clu, nmax, wall_parts) after the centers
                    # before it, in center order.
                    iclust = np.zeros(Xd.shape[0], dtype=np.int32)
                    done = Future()
                    done.set_result((iclust, igood, mean_cluster_templates(
                        Xd, iclust, ichan, Nchan, n_pcs)))
                    pending.append(done)
                    _drain(n_workers)
                else:
                    if mode == 'template':
                        st0 = st[igood,0]/ops['fs']
                    else:
                        st0 = None

                    snaps = [] if (st0 is not None and
                                   os.environ.get('KS4_CLUSTER_TRACE')) else None
                    iclust, iclust0, M, iclust_init = cluster(
                        Xd, nskip=nskip, n_neigh=n_neigh, max_sub=max_sub,
                        lam=1, seed=seed, device=device, verbose=v,
                        niter=CLUSTER_ITERS, snapshots=snaps
                        )

                    # iclust_init is on the GPU. The worker thread must never
                    # hold it: dropping the last reference frees it through
                    # the caching allocator, and that is a CUDA call. Read it
                    # here, on the main thread, and only when it gets used.
                    iclust_init_np = None
                    if st0 is not None and os.environ.get('KS4_SPLIT_STATS'):
                        iclust_init_np = (
                            iclust_init.cpu().numpy()
                            if hasattr(iclust_init, 'cpu')
                            else np.asarray(iclust_init))
                    iclust_init = None

                    if clear_cache:
                        if v:
                            log_performance(logger, header='clustering_qr before gc')
                        gc.collect()
                        if (getattr(device, 'type', None) == 'cuda'
                                and torch.cuda.is_available()):
                            torch.cuda.empty_cache()
                        if v:
                            log_performance(logger, header='clustering_qr after gc')

                    # Earlier centers' split steps ran while get_data_cpu and
                    # cluster held the GPU. Queue this one; apply the finished
                    # ones in center order and wait only when more than
                    # n_workers are queued.
                    pending.append(cpu_pool.submit(
                        _postprocess, Xd, iclust, iclust0, M, st0,
                        snaps, iclust_init_np, igood, ichan))
                    _drain(n_workers)
                    if v:
                        # On the main thread: this reads CUDA memory stats.
                        log_performance(
                            logger, header='clustering_qr.run, after iclust')

                if progress_bar is not None:
                    progress_bar.emit(int((kk+1) / len(ycent) * 100))

        _drain(0)
    except:
        logger.exception(f'Error in clustering_qr.run on center {ii}')
        try:
            logger.debug(f'Xd shape: {Xd.shape}')
        except (UnboundLocalError, NameError):
            logger.debug('Xd not yet assigned')
        logger.debug(f'Nfilt: {Nfilt}')
        logger.debug(f'num spikes: {nsp}')
        try:
            logger.debug(f'iclust shape: {iclust.shape}')
        except (UnboundLocalError, NameError):
            logger.debug('iclust not yet assigned')
        raise
    finally:
        cpu_pool.shutdown(wait=False)

    logger.info(f'unexplained seed rows relabelled: {_UNASSIGNED_STATS[0]} '
                f'of {_UNASSIGNED_STATS[1]} spikes'
                + (' (off: KILOSORT_NO_UNASSIGNED_RELABEL)'
                   if os.environ.get('KILOSORT_NO_UNASSIGNED_RELABEL') else ''))

    if nearby_chans_empty == total_centers:
        raise ValueError(
            f'`get_data_cpu` never found suitable channels in `clustering_qr.run`.'
            f'\ndmin, dminx, and xcenter are: {dmin, dminx, xcup.mean()}'
        )

    if not wall_parts:
        raise ValueError(
            'Wall is empty after `clustering_qr.run`, cannot continue clustering.'
        )
    Wall = torch.cat(wall_parts, 0)
    if Wall.sum() == 0:
        # Wall is empty, unspecified reason
        raise ValueError(
            'Wall is empty after `clustering_qr.run`, cannot continue clustering.'
        )

    return clu, Wall


def mean_cluster_templates(Xd, iclust, ichan, n_chan, n_pcs):
    """Mean features per cluster label → (Nfilt, n_chan, n_pcs) templates.

    Numerically matches the historical loop
    ``for j in range(Nfilt): W[j, ichan] = Xd[iclust==j].mean(0).reshape(...)``
    including empty-cluster NaNs from a zero-row mean.
    """
    if isinstance(iclust, torch.Tensor):
        iclust_np = iclust.detach().cpu().numpy()
    else:
        iclust_np = np.asarray(iclust)
    iclust_np = iclust_np.astype(np.int64, copy=False)
    Nfilt = int(iclust_np.max()) + 1 if iclust_np.size else 0
    W = torch.zeros((Nfilt, n_chan, n_pcs), dtype=Xd.dtype)
    if Nfilt == 0:
        return W

    # Fill occupied labels only; empty clusters get a single empty-mean NaN
    # slab (matches Xd[:0].mean(0)) without scanning missing ids per call.
    groups = group_indices_by_label(iclust_np)
    for j, idxs in groups.items():
        w = Xd[idxs].mean(0)
        W[j, ichan, :] = torch.reshape(w, (-1, n_pcs))
    if len(groups) < Nfilt:
        empty_mean = torch.reshape(Xd[:0].mean(0), (-1, n_pcs))
        for j in range(Nfilt):
            if j not in groups:
                W[j, ichan, :] = empty_mean
    return W


def get_data_cpu(ops, xy, iC, PID, tF, ycenter, xcenter, dmin=20, dminx=32,
                 ix=None, merge_dim=True, igood=None):
    # igood: the spike indices with ix[PID] True, ascending (run() groups them
    # once for all centers). None: found here.
    # Accept numpy or tensor spike/template ids (export path often tensors).
    # clustering_qr.run hoists a long tensor once; skip redundant conversion.
    if not isinstance(PID, torch.Tensor):
        PID = torch.as_tensor(PID).long()
    elif PID.dtype != torch.long:
        PID = PID.long()

    #iU = ops['iU'].cpu().numpy()
    #iC = ops['iCC'][:, ops['iU']]    
    #xcup, ycup = ops['xc'][iU], ops['yc'][iU]
    #xy = np.vstack((xcup, ycup))
    #xy = torch.from_numpy(xy)
    
    y0 = ycenter # xy[1].mean() - ycenter
    x0 = xcenter #xy[0].mean() - xcenter

    if ix is None:
        ix = torch.logical_and(
            torch.abs(xy[1] - y0) < dmin,
            torch.abs(xy[0] - x0) < dminx
            )
    if igood is None:
        igood = ix[PID].nonzero()[:,0]

    if len(igood) == 0:
        return None, None, None

    pid = PID[igood]
    data = tF[igood]
    nspikes, _, nfeatures = data.shape
    # iC[:, ix] with bool ix; torch.unique on the selected columns.
    ichan, imap = torch.unique(iC[:, ix], return_inverse=True)
    nchan = ichan.nelement()

    # Vectorized scatter: map each spike's template id to its column in imap,
    # then place (nchanraw) raw-channel slots into the unique-channel tensor.
    # Matches the historical per-template loop:
    #   for k, j in enumerate(ix.nonzero()[:, 0]):
    #       ij = torch.nonzero(pid == j)[:, 0]
    #       dd[ij.unsqueeze(-1), imap[:, k]] = data[ij]
    # Real nearest-channel maps have unique slots per template column; duplicate
    # slots keep the same last-write-wins advanced-index semantics as the loop.
    sel = ix.nonzero()[:, 0]
    lookup = torch.full((ix.numel(),), -1, dtype=torch.long)
    lookup[sel] = torch.arange(sel.numel(), dtype=torch.long)
    k_per = lookup[pid]
    # cols[s, c] = unique-channel slot for spike s, raw-channel c.
    # Index with arange broadcast (no materialize of nspikes×nchanraw rows).
    cols = imap[:, k_per].T
    dd = torch.zeros((nspikes, nchan, nfeatures), dtype=data.dtype)
    dd[torch.arange(nspikes, dtype=torch.long).unsqueeze(1), cols] = data

    if merge_dim:
        Xd = torch.reshape(dd, (nspikes, -1))
    else:
        # Keep channels and features separate
        Xd = dd

    return Xd, igood, ichan

