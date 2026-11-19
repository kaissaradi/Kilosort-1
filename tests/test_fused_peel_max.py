"""fused_peel_max must return exactly torch.max(B, 0), value bits and index,
after any sequence of peel subtracts it is told about.

The delicate parts: the lowest-index tie-break across groups, -0.0 vs +0.0
(equal as numbers, different bits), NaN (torch.max returns the lowest-index
NaN), and refreshing only the live groups of each spike's unit.
"""
import pytest
import torch

from kilosort import fused_peel, fused_peel_max

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not fused_peel_max._HAVE_TRITON,
    reason='needs CUDA and Triton')

NT_ = 10   # nt: windows are 2nt+1 wide


@pytest.fixture(autouse=True)
def validating():
    saved = (fused_peel_max._CHOICE, fused_peel_max._VALIDATED)
    fused_peel_max._CHOICE = True          # check every result here ourselves
    yield
    fused_peel_max._CHOICE, fused_peel_max._VALIDATED = saved
    fused_peel._LUT_CACHE.clear()


def problem(seed, n_units=300, NT=700, quantize=False):
    g = torch.Generator(device='cpu').manual_seed(seed)
    B = torch.randn(n_units, NT, generator=g)
    if quantize:
        B = (B * 2).round() / 2            # dense exact ties, signed zeros
    # ctc_p[y, r, t]: unit y touches a band of rows around y, zero elsewhere
    ctc = torch.zeros(n_units, n_units, 2 * NT_ + 1)
    for y in range(n_units):
        lo, hi = max(0, y - 40), min(n_units, y + 40)
        ctc[y, lo:hi] = torch.randn(hi - lo, 2 * NT_ + 1, generator=g) * 0.1
    return B.cuda(), ctc.cuda()


def assert_same(cm, B):
    V, I = cm.get(B)
    rV, rI = torch.max(B, 0)
    assert torch.equal(V.view(torch.int32), rV.view(torch.int32))
    assert torch.equal(I, rI)


def subtract(B, ctc_p, pos, yi, amp):
    """The stock subtract with disjoint windows (what peel_subtract does)."""
    tr = torch.arange(-NT_, NT_ + 1, device=B.device)
    for p, y, a in zip(pos.tolist(), yi.tolist(), amp.tolist()):
        cols = p + tr
        ok = (cols >= 0) & (cols < B.shape[1])
        B[:, cols[ok]] -= a * ctc_p[y][:, ok]


@pytest.mark.parametrize('seed,quantize', [(0, False), (1, True), (2, True)])
def test_matches_torch_max_through_peels(seed, quantize):
    B, ctc_p = problem(seed, quantize=quantize)
    cm = fused_peel_max.ColMax(B, ctc_p)
    assert_same(cm, B)
    g = torch.Generator(device='cpu').manual_seed(100 + seed)
    for _ in range(12):
        pos = torch.arange(5, B.shape[1] - 5, 3 * NT_)[:20]
        pos = pos + torch.randint(0, NT_, (len(pos),), generator=g)
        yi = torch.randint(0, B.shape[0], (len(pos),), generator=g)
        amp = torch.rand(len(pos), generator=g) + 0.1
        if quantize:
            amp = torch.ones_like(amp)
        subtract(B, ctc_p, pos, yi, amp)
        iX = pos.cuda().view(-1, 1)
        iY = yi.cuda().view(-1, 1)
        cm.update(B, iX, iY, True, NT_)
        assert_same(cm, B)


def test_full_refresh_when_not_only_live_rows():
    B, ctc_p = problem(3)
    cm = fused_peel_max.ColMax(B, ctc_p)
    B[:, 100:200] = torch.randn(B.shape[0], 100, device=B.device)  # anything
    cm.update(B, torch.zeros((1, 1), dtype=torch.int64, device=B.device),
              torch.zeros((1, 1), dtype=torch.int64, device=B.device), False, NT_)
    assert_same(cm, B)


def test_signed_zero_and_nan():
    B, ctc_p = problem(4, quantize=True)
    B[:, 7] = 0.0
    B[150:, 7] = -0.0                      # equal maxima of both signs
    B[:, 9] = -0.0
    B[200, 11] = float('nan')
    B[250, 11] = float('nan')
    B[:, 13] = float('-inf')
    cm = fused_peel_max.ColMax(B, ctc_p)
    V, I = cm.get(B)
    rV, rI = torch.max(B, 0)
    keep = torch.ones(B.shape[1], dtype=torch.bool, device=B.device)
    keep[11] = False                       # NaN: compare index and NaN-ness
    assert torch.equal(V[keep].view(torch.int32), rV[keep].view(torch.int32))
    assert torch.equal(I, rI)
    assert bool(torch.isnan(V[11])) and int(I[11]) == 200


def test_gate_turns_off_on_a_mismatch():
    B, ctc_p = problem(5)
    fused_peel_max._CHOICE = None
    fused_peel_max._VALIDATED = 0
    cm = fused_peel_max.start(B, ctc_p)
    assert cm is not None
    B[:, 50] += 100.0                      # change B without telling cm
    V, I = cm.get(B)
    rV, rI = torch.max(B, 0)
    assert torch.equal(V, rV) and torch.equal(I, rI)   # gate hands back stock
    assert fused_peel_max._CHOICE is False
    assert fused_peel_max.start(B, ctc_p) is None
