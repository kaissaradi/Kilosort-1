"""graph_peel must match the run_matching loop bit for bit, or step aside."""
import pytest
import torch

from kilosort import graph_peel
from kilosort.template_matching import prepare_matching, run_matching

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not graph_peel._HAVE_TRITON, reason='needs CUDA and Triton')
DEV = torch.device('cuda')


def _case(max_peels=40, Th=4.0, n_units=70, n_batches=8, spikes=60):
    """Localised templates planted in noise."""
    torch.manual_seed(0)
    n_chan, nt, n_pcs, NT = 48, 21, 3, 3000
    W = torch.linalg.qr(torch.randn(nt, n_pcs))[0].T.contiguous()
    U = torch.zeros(n_units, n_pcs, n_chan)
    for i in range(n_units):
        c = int(torch.randint(0, n_chan - 6, (1,)))
        U[i, :, c:c + 6] = torch.randn(n_pcs, 6)
    U = U / U.norm(dim=(1, 2), keepdim=True) * 12
    waves = torch.einsum('ijk, jl -> ikl', U, W)
    Xs = []
    for _ in range(n_batches):
        X = torch.randn(n_chan, NT)
        for t, y in zip(torch.randint(50, NT - 50, (spikes,)), torch.randint(0, n_units, (spikes,))):
            X[:, t - nt // 2: t + nt // 2 + 1] += waves[y]
        Xs.append(X.to(DEV))
    ops = {'Th_learned': Th, 'nt': nt, 'max_peels': max_peels, 'wPCA': W.to(DEV)}
    return ops, Xs, U.to(DEV)


def _run(ops, Xs, U):
    ctc, uc = prepare_matching(ops, U, return_cache=True)
    out = [[t.clone() for t in run_matching(ops, X.clone(), U, ctc, device=DEV, unit_cache=uc)] for X in Xs]
    return out, uc


def _same(a, b):
    return len(a) == len(b) and all(torch.equal(p, q) for x, y in zip(a, b) for p, q in zip(x, y)) \
        and all(p.shape == q.shape for x, y in zip(a, b) for p, q in zip(x, y))


def _loop(monkeypatch, *case):
    monkeypatch.setenv('KILOSORT_NO_GRAPH_PEEL', '1')
    ref, uc = _run(*case)
    assert uc['graph_peel'] is False
    monkeypatch.delenv('KILOSORT_NO_GRAPH_PEEL')
    return ref, uc


@pytest.mark.parametrize('max_peels', [100, 40, 7, 1])
def test_identical_to_the_loop(monkeypatch, max_peels):
    case = _case(max_peels)
    ref, uc0 = _loop(monkeypatch, *case)
    got, uc = _run(*case)
    assert graph_peel.trusted(uc)                 # checked, then really used
    assert sum(len(r[0]) for r in ref) > 100
    assert _same(ref, got)
    assert uc0.get('n_max_peels', 0) == uc.get('n_max_peels', 0)


def test_stops_early_when_no_peaks_are_left(monkeypatch):
    ops, Xs, U = _case(max_peels=100, Th=9.0, spikes=5)
    ref, _ = _loop(monkeypatch, ops, Xs, U)
    got, uc = _run(ops, Xs, U)
    assert graph_peel.trusted(uc) and _same(ref, got)
    assert int(uc['graph_peel'].r) < 100


def test_tied_peaks_are_redone_by_the_loop(monkeypatch):
    ops, Xs, U = _case()
    nt = ops['nt']
    wave = torch.einsum('jk, jl -> kl', U[0], ops['wPCA'])
    X = torch.zeros_like(Xs[0])
    for t in (500, 500 + nt // 2):                # two equal peaks inside one window
        X[:, t - nt // 2: t + nt // 2 + 1] += wave
    B0 = torch.zeros((U.shape[0], X.shape[1]), device=DEV)
    B0[0, 500] = B0[0, 500 + nt // 2] = 20.0
    ctc, uc = prepare_matching(ops, U, return_cache=True)
    assert graph_peel.run(uc, X, B0, ctc, nt, ops['Th_learned'], 40) is None
    assert uc['n_graph_ties'] == 1 and uc['graph_peel'] is not False
    batches = Xs[:6] + [X] + Xs[6:]
    assert _same(_loop(monkeypatch, ops, batches, U)[0], _run(ops, batches, U)[0])


@pytest.mark.parametrize('where', ['__init__', 'peel'])
def test_a_failure_falls_back_to_the_loop(monkeypatch, where):
    case = _case()
    ref, _ = _loop(monkeypatch, *case)

    def boom(self, *a, **k):
        raise RuntimeError('no kernel')
    monkeypatch.setattr(graph_peel.GraphPeel, where, boom)
    got, uc = _run(*case)
    assert uc['graph_peel'] is False and _same(ref, got)


def test_a_wrong_result_is_caught_and_never_returned(monkeypatch):
    case = _case()
    ref, _ = _loop(monkeypatch, *case)
    peel = graph_peel.GraphPeel.peel

    def wrong(self, X, B):
        st, a, *rest = peel(self, X, B)
        return (st, a * 1.0001, *rest)
    monkeypatch.setattr(graph_peel.GraphPeel, 'peel', wrong)
    got, uc = _run(*case)
    assert uc['graph_peel'] is False and _same(ref, got)


def test_without_triton(monkeypatch):
    case = _case(n_batches=2)
    ref, _ = _loop(monkeypatch, *case)
    monkeypatch.setattr(graph_peel, '_HAVE_TRITON', False)
    got, uc = _run(*case)
    assert uc['graph_peel'] is False and _same(ref, got)
