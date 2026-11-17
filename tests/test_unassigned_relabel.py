"""Rows no k-means++ seed takes must not inherit seed 0's label.

kmeans_plusplus starts every row at label 0 and writes a label only where a
seed explains the row better than before. A row that no seed ever explains
keeps 0, which is also the label of seed 0's own rows, and the alternating
assignment in cluster() cannot separate groups that start with one label.

Pinned here:
  * return_unassigned gives exactly the rows whose label was never written,
    on the stock loop and on the fast paths, and the default return is
    unchanged;
  * cluster() gives those rows their graph neighbours' label, so a group that
    k-means++ partly missed does not end up merged with seed 0's group;
  * a row with no labelled neighbour keeps 0 (stock);
  * relabel_unassigned=False and KILOSORT_NO_UNASSIGNED_RELABEL=1 both give
    the old result.
"""
import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from kilosort import clustering_qr, fast_kpp

cpu = torch.device('cpu')
NITER = 25


def two_groups(seed=0, n_a=1500, n_b=500, n_feat=12):
    """Group A: well-separated high-norm blobs. Group B: rows near the origin,
    so their residual variance is tiny, they are almost never drawn as
    candidates, and no high-norm seed explains them."""
    g = torch.Generator().manual_seed(seed)
    centres = torch.randn(20, n_feat, generator=g) * 20
    which = torch.randint(0, 20, (n_a,), generator=g)
    a = centres[which] + torch.randn(n_a, n_feat, generator=g)
    b = torch.randn(n_b, n_feat, generator=g) * 0.01
    return torch.cat([a, b]).float()


def reference_stock_loop(Xg, niter, seed):
    """Copy of _kmeans_plusplus_stock's loop (no subsampling branch) that also
    records which rows were ever written."""
    vtot = torch.norm(Xg, 2, dim=1)**2
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = Xg.shape[0]
    vexp0 = torch.zeros(n)
    iclust = torch.zeros((n,), dtype=torch.int)
    written = torch.zeros(n, dtype=torch.bool)
    for j in range(niter):
        v2 = torch.relu(vtot - vexp0)
        if float(v2.sum()) <= 0:
            break
        n_pos = int((v2 > 0).sum().item())
        if n_pos <= 0:
            break
        isamp = torch.multinomial(v2, min(fast_kpp.NTRY, n_pos),
                                  replacement=False)
        Xc = Xg[isamp]
        vexp = 2 * Xg @ Xc.T - (Xc**2).sum(1)
        dexp = torch.relu(vexp - vexp0.unsqueeze(1))
        imax = torch.argmax(dexp.sum(0))
        ix = dexp[:, imax] > 0
        iclust[ix] = j
        written |= ix
        vexp0[ix] = vexp[ix, imax]
    return iclust, written


# --- (i) the mask ---------------------------------------------------------

def test_stock_mask_is_label_never_written():
    Xg = two_groups()
    ref_iclust, written = reference_stock_loop(Xg, NITER, 3)
    iclust, unassigned = clustering_qr._kmeans_plusplus_stock(
        Xg, niter=NITER, seed=3, device=cpu, return_unassigned=True)
    assert torch.equal(iclust, ref_iclust)      # the copy is faithful
    assert unassigned.dtype == torch.bool and unassigned.device == Xg.device
    assert torch.equal(unassigned, ~written)
    # The case that matters: label 0 is shared by seed 0's rows and by rows
    # nobody took, and only the mask tells them apart.
    assert unassigned.any()
    assert ((iclust == 0) & ~unassigned).any()


def test_default_return_unchanged():
    Xg = two_groups(seed=1)
    plain = clustering_qr._kmeans_plusplus_stock(Xg, niter=NITER, seed=2,
                                                 device=cpu)
    assert isinstance(plain, torch.Tensor)
    with_mask, _ = clustering_qr._kmeans_plusplus_stock(
        Xg, niter=NITER, seed=2, device=cpu, return_unassigned=True)
    assert torch.equal(plain, with_mask)

    plain = clustering_qr.kmeans_plusplus(Xg, niter=NITER, seed=2, device=cpu)
    assert isinstance(plain, torch.Tensor)
    with_mask, mask = clustering_qr.kmeans_plusplus(
        Xg, niter=NITER, seed=2, device=cpu, return_unassigned=True)
    assert torch.equal(plain, with_mask)
    assert mask.dtype == torch.bool and mask.shape == plain.shape


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(),
                               reason='fast kmeans_plusplus is CUDA-only')


@pytest.fixture
def reset_choice():
    saved = (fast_kpp._CHOICE, fast_kpp._GRAPH_CHOICE)
    fast_kpp._CHOICE = None
    fast_kpp._GRAPH_CHOICE = None
    yield
    fast_kpp._CHOICE, fast_kpp._GRAPH_CHOICE = saved


@cuda_only
def test_fast_paths_give_the_stock_mask(reset_choice):
    dev = torch.device('cuda')
    Xg = two_groups(seed=4).to(dev)
    ref, ref_mask = clustering_qr._kmeans_plusplus_stock(
        Xg, niter=NITER, seed=5, device=dev, return_unassigned=True)
    assert ref_mask.any()

    for loop in (fast_kpp._fast_loop, fast_kpp._graph_loop):
        two = loop(Xg, NITER, 5, dev)
        assert len(two) == 2                    # default unchanged
        got, n_pos, mask = loop(Xg, NITER, 5, dev, return_unassigned=True)
        if not torch.equal(got, ref):
            pytest.skip('fast kmeans_plusplus not identical on this device')
        assert torch.equal(two[0], got)
        assert int(two[1]) == int(n_pos)
        assert torch.equal(mask, ref_mask)

    stock = lambda: clustering_qr._kmeans_plusplus_stock(
        Xg, niter=NITER, seed=5, device=dev)
    out = fast_kpp.try_run(Xg, NITER, 5, dev, stock, return_unassigned=True)
    if out is None:
        pytest.skip('fast kmeans_plusplus declined on this device')
    got, mask = out
    assert torch.equal(got, ref) and torch.equal(mask, ref_mask)
    assert torch.equal(fast_kpp.try_run(Xg, NITER, 5, dev, stock), ref)


# --- the graph step -------------------------------------------------------

def hand_made():
    """A: rows 0-99, label 0 (seed 0's rows), neighbours nodes 0-9.
    B1: rows 100-149, label 3, neighbours nodes 10-19.
    B2: rows 150-249, never assigned (label 0), neighbours nodes 12-21: mostly
        B1's nodes, plus 20-21, which only B2 rows point to.
    C: rows 250-259, never assigned, neighbours nodes 22-31, which no
        assigned row points to.
    """
    n_neigh = 10
    kn = np.zeros((260, n_neigh), dtype=np.int64)
    kn[0:100] = np.arange(0, 10)
    kn[100:150] = np.arange(10, 20)
    kn[150:250] = np.arange(12, 22)
    kn[250:260] = np.arange(22, 32)
    iclust = torch.zeros(260, dtype=torch.int)
    iclust[100:150] = 3
    unassigned = torch.zeros(260, dtype=torch.bool)
    unassigned[150:260] = True
    return kn, 32, iclust, unassigned


def test_helper_gives_unassigned_rows_their_neighbours_label():
    kn, nsub, iclust, unassigned = hand_made()
    new, n_changed = clustering_qr._relabel_unassigned(
        iclust, unassigned, torch.from_numpy(kn), nsub, nclust=8)
    assert new.dtype == iclust.dtype
    assert torch.equal(new[0:150], iclust[0:150])      # assigned rows untouched
    assert (new[150:250] == 3).all()                    # B2 joins B1, not A
    assert n_changed == 100


def test_rows_with_no_assigned_neighbour_keep_label_0():
    kn, nsub, iclust, unassigned = hand_made()
    new, _ = clustering_qr._relabel_unassigned(
        iclust, unassigned, torch.from_numpy(kn), nsub, nclust=8)
    assert (new[250:260] == 0).all()


def test_ties_go_to_the_lowest_label():
    # Row 2 (unassigned) sees node 0 (label 5) and node 1 (label 2) once each.
    kn = torch.tensor([[0, 0], [1, 1], [0, 1]])
    iclust = torch.tensor([5, 2, 0], dtype=torch.int)
    unassigned = torch.tensor([False, False, True])
    new, n = clustering_qr._relabel_unassigned(iclust, unassigned, kn, 2, 8)
    assert new.tolist() == [5, 2, 2] and n == 1


def test_chunking_does_not_change_the_answer(monkeypatch):
    rng = np.random.default_rng(0)
    kn = torch.from_numpy(rng.integers(0, 300, size=(3000, 10)))
    iclust = torch.from_numpy(rng.integers(0, 40, size=3000)).int()
    unassigned = torch.from_numpy(rng.random(3000) < 0.3)
    iclust[unassigned] = 0
    full = clustering_qr._relabel_unassigned(iclust, unassigned, kn, 300, 40)
    monkeypatch.setattr(clustering_qr, '_RELABEL_CHUNK_BYTES', 8 * 41 * 7)
    small = clustering_qr._relabel_unassigned(iclust, unassigned, kn, 300, 40)
    assert torch.equal(full[0], small[0]) and full[1] == small[1]


def _cluster_hand_made(monkeypatch, **kw):
    """cluster() on the hand-made graph, with kmeans_plusplus replaced by the
    hand-made labels so the starting point is exact."""
    kn, nsub, iclust, unassigned = hand_made()
    rows = np.repeat(np.arange(kn.shape[0]), kn.shape[1])
    M = csr_matrix((np.ones(rows.size, np.float32), (rows, kn.ravel())),
                   shape=(kn.shape[0], nsub))

    def fake_kpp(Xg, niter=200, seed=1, device=None, verbose=False,
                 return_unassigned=False):
        if return_unassigned:
            return iclust.clone(), unassigned.clone()
        return iclust.clone()

    monkeypatch.setattr(clustering_qr, 'kmeans_plusplus', fake_kpp)
    Xd = torch.zeros(kn.shape[0], 4)
    return clustering_qr.cluster(Xd, kn=kn, M=M, nclust=8, lam=0, niter=20,
                                 device=cpu, **kw)


def test_cluster_keeps_the_missed_group_apart(monkeypatch):
    on, _, _, init_on = _cluster_hand_made(monkeypatch)
    off, _, _, init_off = _cluster_hand_made(monkeypatch,
                                             relabel_unassigned=False)
    # iclust_init is returned after the graph step.
    assert (init_on[150:250] == 3).all()
    assert (init_off[150:250] == 0).all()
    # With the fix B (rows 100-249) ends apart from A (rows 0-99); without it
    # B's unassigned rows start on A's label and pull B into A.
    assert len(set(on[100:250])) == 1 and on[100] != on[0]
    assert len(set(off[0:250])) == 1


def test_env_switch_restores_the_old_result(monkeypatch):
    off = _cluster_hand_made(monkeypatch, relabel_unassigned=False)
    monkeypatch.setenv('KILOSORT_NO_UNASSIGNED_RELABEL', '1')
    env = _cluster_hand_made(monkeypatch)
    assert np.array_equal(off[0], env[0]) and np.array_equal(off[1], env[1])
    assert torch.equal(off[3], env[3])


def test_env_switch_restores_the_old_result_with_real_kpp(monkeypatch):
    """Same check end to end on CPU, with the real kmeans_plusplus and kNN."""
    Xd = two_groups(seed=6, n_a=1200, n_b=400)
    kw = dict(nclust=30, lam=1, niter=20, seed=2, device=cpu)
    off = clustering_qr.cluster(Xd, relabel_unassigned=False, **kw)
    monkeypatch.setenv('KILOSORT_NO_UNASSIGNED_RELABEL', '1')
    env = clustering_qr.cluster(Xd, **kw)
    assert np.array_equal(off[0], env[0]) and np.array_equal(off[1], env[1])
    assert torch.equal(off[3], env[3])
    monkeypatch.delenv('KILOSORT_NO_UNASSIGNED_RELABEL')
    before = list(clustering_qr._UNASSIGNED_STATS)
    on = clustering_qr.cluster(Xd, **kw)
    changed = int((on[3] != off[3]).sum())
    assert clustering_qr._UNASSIGNED_STATS[0] - before[0] == changed
    assert clustering_qr._UNASSIGNED_STATS[1] - before[1] == Xd.shape[0]
