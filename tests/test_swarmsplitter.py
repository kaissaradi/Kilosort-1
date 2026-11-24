import numpy as np

from kilosort.swarmsplitter import (
    bimod_score,
    check_CCG,
    check_split,
    labels_in,
    new_clusters,
)


def test_labels_in_matches_numpy_isin():
    labels = np.array([0, 1, 2, 1, 4, 0, 3], dtype=np.int64)
    members = [1, 3, 9]
    np.testing.assert_array_equal(labels_in(labels, members),
                                  np.isin(labels, members))
    # Empty edges
    np.testing.assert_array_equal(labels_in(labels, []),
                                  np.isin(labels, []))
    np.testing.assert_array_equal(labels_in(np.array([], dtype=np.int64), members),
                                  np.isin(np.array([], dtype=np.int64), members))


def test_labels_in_handles_negative_ids_like_isin():
    # Skeptic case: negatives must match np.isin, not be silently dropped.
    labels = np.array([-1, 0, 1], dtype=np.int64)
    members = [-1, 1]
    np.testing.assert_array_equal(labels_in(labels, members),
                                  np.isin(labels, members))
    labels2 = np.array([-5, -1, 2, 7], dtype=np.int64)
    members2 = [-5, 2, 99]
    np.testing.assert_array_equal(labels_in(labels2, members2),
                                  np.isin(labels2, members2))


def test_labels_in_large_spike_vector_matches_isin():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 500, size=50_000)
    members = rng.choice(500, size=40, replace=False)
    np.testing.assert_array_equal(labels_in(labels, members),
                                  np.isin(labels, members))
    # Mixed-sign random ids still match isin
    labels_n = rng.integers(-50, 50, size=20_000)
    members_n = rng.choice(np.arange(-50, 50), size=30, replace=False)
    np.testing.assert_array_equal(labels_in(labels_n, members_n),
                                  np.isin(labels_n, members_n))


def _reference_new_clusters(iclust, my_clus, xtree):
    """Isin-based remapping oracle for non-empty trees.

    Empty-tree policy: preserve labels (stock zeros was a multi-cluster collapse
    bug; tests assert the fixed behavior explicitly).
    """
    if len(xtree) == 0:
        return np.asarray(iclust).copy()

    xtree = np.array(xtree, copy=True)
    nc = xtree.max() + 1
    isleaf = np.zeros(2 * nc - 1,)
    isleaf[xtree[:, 0]] = 1
    isleaf[xtree[:, 1]] = 1
    isleaf[xtree[:, 2]] = 0
    ind = np.nonzero(isleaf)[0]
    iclust1 = np.asarray(iclust).copy()
    for j in range(len(ind)):
        ix = np.isin(iclust1 if False else iclust, my_clus[ind[j]])
        # Match original: mask from the input labels, write into copy
        ix = np.isin(iclust, my_clus[ind[j]])
        iclust1[ix] = j
        xtree[xtree[:, 0] == ind[j], 0] = j
        xtree[xtree[:, 1] == ind[j], 1] = j
    return iclust1, xtree


def test_new_clusters_matches_isin_reference():
    # Keep both base merges as the current tree. Leaves are original children
    # 0,1,2,3 (parents 4,5 are non-leaves). Remap is identity-shaped but still
    # exercises the dense remap path vs historical isin.
    xtree = np.array([
        [0, 1, 4],
        [2, 3, 5],
    ], dtype=np.int32)
    my_clus = [
        [0], [1], [2], [3],
        [1, 0], [3, 2],
    ]
    iclust = np.array([0, 0, 1, 1, 2, 2, 3, 3, 0, 2], dtype=np.int64)

    expected, expected_tree = _reference_new_clusters(iclust, my_clus, xtree)
    xtree_shipped = xtree.copy()
    got = new_clusters(iclust, my_clus, xtree_shipped, tstat=None)

    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(xtree_shipped, expected_tree)


def test_new_clusters_collapses_merged_leaf_membership():
    # Pruned tree keeps only the deeper merge. Leaves are intermediate node 3
    # (originals 0 and 1) and original 2 — matching post-split cleanup shape.
    xtree = np.array([[3, 2, 4]], dtype=np.int32)
    my_clus = [
        [0], [1], [2],
        [1, 0],
        [2, 1, 0],
    ]
    iclust = np.array([0, 1, 1, 2, 0, 2], dtype=np.int64)

    expected, expected_tree = _reference_new_clusters(iclust, my_clus, xtree)
    xtree_shipped = xtree.copy()
    got = new_clusters(iclust, my_clus, xtree_shipped, tstat=None)

    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(xtree_shipped, expected_tree)
    # Originals 0 and 1 share the leaf that owns [1, 0]; 2 is the other leaf.
    assert got[0] == got[1] == got[2] == got[4]
    assert got[3] == got[5]
    assert got[0] != got[3]


def test_new_clusters_empty_tree_is_one_cluster():
    """split() returns an empty tree only when it keeps the root merged, so the
    whole center is one cluster (stock behaviour)."""
    iclust = np.array([0, 1, 0, 1, 2], dtype=np.int64)
    got = new_clusters(iclust, my_clus=[[0], [1], [2]], xtree=[], tstat=None)
    np.testing.assert_array_equal(got, np.zeros_like(iclust))
    assert got is not iclust


def test_split_fully_split_tree_is_not_empty():
    """Every node split (modularity gate) keeps every node: never an empty tree."""
    from kilosort.swarmsplitter import split
    rng = np.random.default_rng(0)
    iclust = rng.integers(0, 3, 300)
    Xd = rng.standard_normal((300, 5)).astype(np.float32)
    xtree = np.array([[0, 1, 3], [3, 2, 4]])
    my_clus = [[0], [1], [2], [0, 1], [0, 1, 2]]
    tstat = np.zeros((2, 3))          # modularity < 0.2 -> split at both nodes
    xt, _ = split(Xd, xtree, tstat, iclust, my_clus, meta=None)
    assert len(xt) == 2
    np.testing.assert_array_equal(new_clusters(iclust, my_clus, xt, None), iclust)


def test_check_CCG_zero_span_returns_false():
    # All equal times → T==0; must not nan / throw.
    st = np.array([1.0, 1.0, 1.0])
    is_ref, cross = check_CCG(st, st)
    assert bool(is_ref) is False
    assert bool(cross) is False


def test_check_CCG_empty_returns_false():
    is_ref, cross = check_CCG(np.array([]), np.array([0.1, 0.2]))
    assert bool(is_ref) is False
    assert bool(cross) is False


def test_check_CCG_acg_no_copy_matches_explicit_pair():
    # Clean refractory unit: regular spikes with large ISI.
    st = np.arange(0.0, 2.0, 0.02)
    is_ref_acg, cross_acg = check_CCG(st)
    is_ref_pair, cross_pair = check_CCG(st, st.copy())
    assert is_ref_acg == is_ref_pair
    assert cross_acg == cross_pair
    assert bool(is_ref_acg) is True


def test_check_CCG_contaminated_not_refractory():
    # Burst-like contamination near 0 lag.
    rng = np.random.default_rng(0)
    base = np.sort(rng.uniform(0, 5, size=200))
    contaminated = np.sort(np.concatenate([base, base + 0.0005]))
    is_ref, cross = check_CCG(contaminated)
    assert bool(is_ref) is False


def test_check_CCG_assume_sorted_matches_unsorted_path():
    st1 = np.array([0.1, 0.5, 1.2, 2.0, 3.1])
    st2 = np.array([0.11, 0.49, 1.25, 2.05])
    a = check_CCG(st1, st2, assume_sorted=True)
    b = check_CCG(st1[::-1].copy(), st2[::-1].copy(), assume_sorted=False)
    assert a == b


def test_bimod_score_finite_on_empty_and_normal():
    # All mass outside hist range / flat → no crash, finite non-bimodal score.
    s0 = bimod_score(np.zeros(50))
    assert np.isfinite(s0)
    # Clear bimodal projection: two peaks around ±1
    left = np.random.default_rng(0).normal(-1.0, 0.15, size=400)
    right = np.random.default_rng(1).normal(1.0, 0.15, size=400)
    s1 = bimod_score(np.concatenate([left, right]))
    assert np.isfinite(s1)
    assert s1 > s0


def test_check_split_empty_membership_returns_zero_score():
    """No spikes in parent leaf → score 0, no linalg crash."""
    Xd = np.random.default_rng(0).standard_normal((20, 5)).astype(np.float64)
    iclust = np.zeros(20, dtype=np.int64)
    # Tree node 2 is parent of leaves 0,1 but members list empty for leaf 0
    xtree = np.array([[0, 1, 2]], dtype=np.int32)
    my_clus = [[], [1], []]  # parent membership empty → ixy all False
    xproj, score = check_split(Xd, 0, xtree, iclust, my_clus)
    assert score == 0.0
    assert xproj.size == 0


def test_check_split_single_class_returns_zero_score():
    """All spikes on one side of a proposed split → non-bimodal."""
    rng = np.random.default_rng(2)
    Xd = rng.standard_normal((30, 6)).astype(np.float64)
    iclust = np.zeros(30, dtype=np.int64)  # all label 0
    xtree = np.array([[0, 1, 2]], dtype=np.int32)
    my_clus = [[0], [1], [0, 1]]  # parent has 0 and 1; only 0 present in data
    xproj, score = check_split(Xd, 0, xtree, iclust, my_clus)
    assert score == 0.0
    assert xproj.shape == (30,)


def test_check_split_member_tables_match_labels_in_path():
    """Precomputed membership tables must match the labels_in path bit-wise."""
    from kilosort.swarmsplitter import _member_bool_tables

    rng = np.random.default_rng(7)
    n = 80
    Xd = rng.standard_normal((n, 8)).astype(np.float64)
    iclust = rng.integers(0, 4, size=n)
    xtree = np.array([[0, 1, 4], [2, 3, 5], [4, 5, 6]], dtype=np.int32)
    my_clus = [
        [0], [1], [2], [3],
        [0, 1], [2, 3],
        [0, 1, 2, 3],
    ]
    tables = _member_bool_tables(my_clus, n_labels=4)
    for kk in range(xtree.shape[0]):
        x0, s0 = check_split(Xd, kk, xtree, iclust, my_clus)
        x1, s1 = check_split(
            Xd, kk, xtree, iclust, my_clus, member_tables=tables
        )
        assert s0 == s1
        np.testing.assert_array_equal(x0, x1)


def test_split_with_sorted_meta_runs():
    """split() with time-sorted meta uses membership tables + assume_sorted."""
    from kilosort.swarmsplitter import split
    from kilosort.hierarchical import maketree
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(3)
    n = 200
    # Toy adjacency + labels so maketree produces a real hierarchy.
    iclust = rng.integers(0, 6, size=n).astype(np.int64)
    iclust0 = iclust[::5]
    nsub = iclust0.shape[0]
    rows = np.arange(n)
    cols = rng.integers(0, nsub, size=n)
    M = csr_matrix(
        (np.ones(n, np.float32), (rows, cols)), shape=(n, nsub)
    )
    # Ensure some self-free edges exist for modularity
    Xd = rng.standard_normal((n, 10)).astype(np.float64)
    meta = np.sort(rng.uniform(0, 10, size=n))
    xtree, tstat, my_clus = maketree(M, iclust, iclust0)
    if len(xtree) == 0:
        return  # degenerate toy; nothing to assert
    xt2, ts2 = split(
        Xd, xtree, tstat, iclust, my_clus, verbose=False,
        meta=meta, meta_sorted=True,
    )
    assert xt2.shape[1] == 3
    assert ts2.shape[1] == 3
    assert len(xt2) <= len(xtree)


def test_size_aware_split_one_gaussian_vs_small_distinct_group():
    from kilosort.swarmsplitter import _size_aware_split

    rng = np.random.default_rng(0)
    # One neuron cut at random: no split.
    x = rng.standard_normal(300)
    labels = rng.choice([-1, 1], size=300)
    assert not _size_aware_split(x, labels)
    # A 90-spike neuron 4 SD from a 3000-spike one: split.
    x = np.concatenate([rng.standard_normal(3000), 4 + rng.standard_normal(90)])
    labels = np.r_[-np.ones(3000), np.ones(90)]
    assert _size_aware_split(x, labels)


_NODE_TREE = np.array([[0, 1, 2]], dtype=np.int32)
_NODE_CLUS = [[0], [1], [0, 1]]


def _old_insample_score(Xd, labels):
    """The pre-fix check_split, written out: in-sample ridge fit + bimod_score."""
    Xs = Xd.copy()
    Xs[:, -1] = 1
    pos, neg = labels > 0, labels < 0
    n = float(labels.shape[0])
    w = np.empty((Xs.shape[0], 1), dtype=np.float64)
    w[pos, 0] = np.count_nonzero(neg) / n
    w[neg, 0] = np.count_nonzero(pos) / n
    Xw = Xs * w
    CC = Xs.T @ Xw + .01 * np.eye(Xs.shape[1])
    xproj = Xs @ np.linalg.solve(CC, labels @ Xw)
    return xproj, bimod_score(xproj)


def _split_test_inputs():
    rng = np.random.default_rng(0)
    # 60 spikes of one neuron in 30-D: the in-sample fit separates noise.
    one = (rng.standard_normal((60, 30)), np.repeat([0, 1], 30))
    # 90 spikes 4 SD from 3000 on one feature: the old score misses them.
    two = rng.standard_normal((3090, 10))
    two[3000:, 0] += 4
    return one, (two, np.r_[np.zeros(3000, int), np.ones(90, int)])


def test_check_split_heldout_fixes_both_failures(monkeypatch):
    monkeypatch.delenv('KILOSORT_NO_HELDOUT_SPLIT', raising=False)
    one, two = _split_test_inputs()
    assert check_split(one[0], 0, _NODE_TREE, one[1], _NODE_CLUS)[1] < .6
    assert check_split(two[0], 0, _NODE_TREE, two[1], _NODE_CLUS)[1] >= .6


def test_no_heldout_split_switch_restores_insample_test(monkeypatch):
    monkeypatch.setenv('KILOSORT_NO_HELDOUT_SPLIT', '1')
    one, two = _split_test_inputs()
    for Xd, iclust in (one, two):
        labels = 2 * (iclust == 0) - 1          # leaf 0 is the + side
        x_ref, s_ref = _old_insample_score(Xd, labels)
        x_got, s_got = check_split(Xd, 0, _NODE_TREE, iclust, _NODE_CLUS)
        assert s_got == s_ref
        np.testing.assert_array_equal(x_got, x_ref)
    # ... and the old test does make both mistakes on these inputs.
    assert check_split(one[0], 0, _NODE_TREE, one[1], _NODE_CLUS)[1] >= .6
    assert check_split(two[0], 0, _NODE_TREE, two[1], _NODE_CLUS)[1] < .6


def _timing_node(gain2, sparse=True):
    """One merge node whose timing test keeps it merged; half 2 scaled by gain2.

    sparse: 2 x 20 spikes 2.5 s apart, so the CCG holds no pairs and the
    node is kept merged only by the Q00 < .25 clause (too few spikes).
    Otherwise one 50 Hz train with a 3 ms dead time cut in two: a real
    refractory dip, kept merged by the Q12 < .05 clause.
    """
    rng = np.random.default_rng(5)
    if sparse:
        meta = 1.0 + 2.5 * np.arange(40)
    else:
        meta = np.cumsum(0.003 + rng.exponential(0.017, size=5000))
    n = meta.size
    iclust = np.tile([0, 1], n // 2).astype(np.int64)
    Xd = np.zeros((n, 10))
    Xd[:, 0] = 5.0
    Xd[:, :9] += 0.1 * rng.standard_normal((n, 9))
    Xd[iclust == 1, :9] *= gain2
    # Last column is excluded from the norm: make it differ wildly.
    Xd[:, -1] = np.where(iclust == 1, 100.0, 1.0)
    tstat = np.array([[0.5, 0.0, 0.5]])
    return Xd, tstat, iclust, meta


def _run_timing_node(monkeypatch, gain2, sparse=True):
    import kilosort.swarmsplitter as sw

    calls = []

    def spy(*args, **kwargs):          # bimodality gate: always says split
        calls.append(1)
        return np.zeros(0), 1.0

    monkeypatch.setattr(sw, 'check_split', spy)
    infos = []
    real_check_CCG = sw.check_CCG

    def ccg_spy(*args, **kwargs):      # keep the info dict split() passes
        infos.append(kwargs.get('info'))
        return real_check_CCG(*args, **kwargs)

    monkeypatch.setattr(sw, 'check_CCG', ccg_spy)
    Xd, tstat, iclust, meta = _timing_node(gain2, sparse)
    xt, _ = sw.split(Xd, _NODE_TREE.copy(), tstat, iclust, _NODE_CLUS,
                     meta=meta)
    L = dict(infos[-1])
    assert L['R12'] < sw.SPLIT_CCG_THRESHOLD
    if sparse:
        assert L['Q12'] >= .05 and L['Q00'] < .25
    else:
        assert L['Q12'] < .05
    nrm = np.linalg.norm(Xd[:, :-1], axis=1)
    dp = sw._amp_dprime(nrm[iclust == 0], nrm[iclust == 1])
    kept_merged_by_timing = (len(xt) == 0 and not calls)
    return kept_merged_by_timing, dp


def test_amp_gate_too_few_spikes_needs_equal_amplitude(monkeypatch):
    monkeypatch.delenv('KILOSORT_NO_AMP_GATE', raising=False)
    kept, dp = _run_timing_node(monkeypatch, gain2=1.0)
    assert dp < 2.0 and kept
    kept, dp = _run_timing_node(monkeypatch, gain2=2.0)
    assert dp > 2.0 and not kept


def test_amp_gate_leaves_timing_evidence_alone(monkeypatch):
    monkeypatch.delenv('KILOSORT_NO_AMP_GATE', raising=False)
    kept, dp = _run_timing_node(monkeypatch, gain2=2.0, sparse=False)
    assert dp > 2.0 and kept


def test_no_amp_gate_switch_restores_old_timing_rule(monkeypatch):
    monkeypatch.setenv('KILOSORT_NO_AMP_GATE', '1')
    kept, dp = _run_timing_node(monkeypatch, gain2=2.0)
    assert dp > 2.0 and kept


def test_clean_tree_parent_edges_matches_scan():
    """Indexed clean_tree must zero the same valid_merge edges as full scan."""
    from kilosort.swarmsplitter import clean_tree, _parent_edge_lists

    # Synthetic binary hierarchy: leaves 0..3, internal 4,5,6
    xtree = np.array([
        [0, 1, 4],
        [2, 3, 5],
        [4, 5, 6],
    ], dtype=np.int32)
    parent_edges = _parent_edge_lists(xtree)

    for inode in (4, 5, 6, 0, 99):
        vm0 = np.ones(xtree.shape[0], dtype=bool)
        vm1 = np.ones(xtree.shape[0], dtype=bool)
        clean_tree(vm0, xtree, inode, parent_edges=None)
        clean_tree(vm1, xtree, inode, parent_edges=parent_edges)
        np.testing.assert_array_equal(vm0, vm1)


def test_gmm_split_numba_matches_python_reference():
    """Numba nogil _gmm_split matches the Python 1-D EM reference to float64 noise."""
    from kilosort.swarmsplitter import _gmm_split, _gmm_ll

    def ref(x, labels, iters=60):
        x = np.asarray(x, float)
        n = x.size
        pos = labels > 0
        ll1 = _gmm_ll(x, [1.0], [x.mean()], [max(x.std(), 1e-6)]).sum()
        w = np.array([pos.mean(), 1 - pos.mean()])
        mu = np.array([x[pos].mean(), x[~pos].mean()])
        sd = np.array([max(x[pos].std(), 1e-3), max(x[~pos].std(), 1e-3)])
        for _ in range(iters):
            r = np.stack([w[k] * np.exp(-0.5 * ((x - mu[k]) / sd[k]) ** 2) / sd[k]
                          for k in range(2)]) + 1e-300
            r /= r.sum(0)
            nk = r.sum(1)
            w = nk / n
            mu = (r @ x) / nk
            sd = np.sqrt(np.maximum((r * (x - mu[:, None]) ** 2).sum(1) / nk, 1e-6))
        ll2 = _gmm_ll(x, w, mu, sd).sum()
        sep = abs(mu[0] - mu[1]) / max(min(sd), 1e-6)
        return 2 * (ll2 - ll1) - 3 * np.log(n), float(min(w) * n), float(sep)

    rng = np.random.default_rng(17)
    for shift in (0.0, 1e5):
        x = rng.standard_normal(800) + shift
        labels = np.r_[-np.ones(550), np.ones(250)]
        x[550:] += 3.2
        r0 = ref(x, labels)
        r1 = _gmm_split(x, labels)
        for a, b in zip(r0, r1):
            assert abs(a - b) < 1e-8, (shift, r0, r1)
