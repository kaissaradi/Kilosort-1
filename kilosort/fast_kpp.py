"""CUDA-graphed k-means++ initialization bit-identical to stock."""
import logging
import os

import numpy as np
import torch

logger = logging.getLogger(__name__)

NTRY = 100
_CHOICE = None
_POOL = None
_CAPTURE_STREAMS = {}
_PREV_GRAPH = None


def _unassigned(vexp0):
    return vexp0 == 0


def _draw_noise(niter, n_spikes, device):
    """Draw `niter` exponential vectors row-by-row to match `torch.multinomial` RNG order."""
    Q = torch.empty(niter, n_spikes, device=device)
    for j in range(niter):
        Q[j].exponential_()
    return Q


def _graph_loop(Xg, niter, seed, device, return_unassigned=False):
    """CUDA-graph-captured k-means++ loop using the exponential-race multinomial identity."""
    global _POOL, _PREV_GRAPH

    n_spikes = Xg.shape[0]
    vtot = torch.norm(Xg, 2, dim=1) ** 2

    torch.manual_seed(seed)
    np.random.seed(seed)
    Q = _draw_noise(niter, n_spikes, device)

    Xg2 = 2 * Xg
    vexp0 = torch.zeros(n_spikes, device=device)
    iclust = torch.zeros((n_spikes,), dtype=torch.int, device=device)
    jt = torch.zeros(1, dtype=torch.int64, device=device)
    jt32 = torch.zeros((), dtype=torch.int32, device=device)

    def body():
        v2 = torch.relu(vtot - vexp0)
        q = Q.index_select(0, jt).view(-1)
        isamp = torch.topk(v2 / q, NTRY).indices
        Xc = Xg.index_select(0, isamp)
        vexp = Xg2 @ Xc.T - (Xc ** 2).sum(1)
        dexp = torch.relu(vexp - vexp0.unsqueeze(1))
        imax = torch.argmax(dexp.sum(0), dim=0, keepdim=True)
        ix = dexp.index_select(1, imax).squeeze(1) > 0
        torch.where(ix, jt32, iclust, out=iclust)
        torch.where(ix, vexp.index_select(1, imax).squeeze(1), vexp0, out=vexp0)
        jt.add_(1)
        jt32.add_(1)

    def reset():
        vexp0.zero_()
        iclust.zero_()
        jt.zero_()
        jt32.zero_()

    cur = torch.cuda.current_stream(device)
    s = torch.cuda.Stream(device=device)
    s.wait_stream(cur)
    with torch.cuda.stream(s):
        for _ in range(3):
            body()
    cur.wait_stream(s)
    reset()

    cap_stream = _CAPTURE_STREAMS.get(device)
    if cap_stream is None:
        cap_stream = torch.cuda.Stream(device=device)
        _CAPTURE_STREAMS[device] = cap_stream
    if _POOL is None:
        _POOL = torch.cuda.graph_pool_handle()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(cap_stream):
        g.capture_begin(_POOL, capture_error_mode='thread_local')
        try:
            body()
        except BaseException:
            try:
                g.capture_end()
            except BaseException:
                pass
            raise
        g.capture_end()
    _PREV_GRAPH = g

    reset()
    for _ in range(niter):
        g.replay()

    n_pos_final = torch.count_nonzero(torch.relu(vtot - vexp0))
    if return_unassigned:
        return iclust, n_pos_final, _unassigned(vexp0)
    return iclust, n_pos_final


def _eligible(Xg, niter, device):
    if os.environ.get('KILOSORT_NO_FAST_KPP'):
        return False
    if not (Xg.is_cuda and Xg.dtype == torch.float32):
        return False
    if getattr(device, 'type', None) != 'cuda':
        return False
    return NTRY <= Xg.shape[0] <= 2 ** 24 and niter > 0


def try_run(Xg, niter, seed, device, stock_loop, return_unassigned=False):
    """Run CUDA-graphed k-means++ if verified bit-identical to `stock_loop`."""
    global _CHOICE

    if _CHOICE is False or not _eligible(Xg, niter, device):
        if _CHOICE is None and os.environ.get('KILOSORT_NO_FAST_KPP'):
            _CHOICE = False
            logger.info('fast kmeans_plusplus disabled by KILOSORT_NO_FAST_KPP')
        return None

    try:
        out = _graph_loop(Xg, niter, seed, device, return_unassigned=return_unassigned)
    except RuntimeError as e:
        logger.debug(f'fast kmeans_plusplus fell back: {e}')
        return None

    if return_unassigned:
        iclust, n_pos_final, unassigned = out
    else:
        iclust, n_pos_final = out

    if int(n_pos_final) < NTRY:
        return None

    if _CHOICE is None:
        ref = stock_loop()
        if torch.equal(ref, iclust):
            _CHOICE = True
            logger.info(f'fast kmeans_plusplus enabled (graph): identical on {iclust.numel():,} labels')
        else:
            _CHOICE = False
            logger.info('fast kmeans_plusplus disabled: differs from stock loop on this device')
            return None

    return (iclust, unassigned) if return_unassigned else iclust
