"""The fused peak-extraction tail must never be used unless it is identical."""
import pytest
import torch
from torch.nn.functional import max_pool1d

from kilosort import fused_peaks

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not fused_peaks._HAVE_TRITON,
    reason='fused peaks needs CUDA and Triton')

NFILT, NT, NT_, NT0, NC2 = 96, 1024, 61, 20, 12


def stock(As, Amaxs, nt, nt0, Th):
    Am = Amaxs.clone()
    Am[:, :nt] = 0
    Am[:, -nt:] = 0
    Am = max_pool1d(Am.unsqueeze(0), (2 * nt0 + 1), stride=1,
                    padding=nt0).squeeze(0)
    return torch.logical_and(Am == As, As > Th)


def nbr_problem(seed, nfilt=NFILT, nt_len=NT, quantize=False):
    g = torch.Generator(device='cpu').manual_seed(seed)
    As = torch.randn(nfilt, nt_len, generator=g).abs()
    if quantize:
        As = (As * 4).round() / 4
    As = As.cuda()
    others = torch.randint(0, nfilt, (NC2 - 1, nfilt), generator=g)
    iC2 = torch.cat((torch.arange(nfilt)[None], others), 0).cuda()
    Amaxs = torch.max(As[iC2.reshape(-1)].view(NC2, nfilt, -1), 0)[0]
    return As, Amaxs, iC2.reshape(-1).contiguous()


@pytest.fixture
def fresh_peaks_nbr():
    saved = (fused_peaks._PEAKS_NBR_CHOICE, fused_peaks._PEAKS_NBR_SIG)
    fused_peaks._PEAKS_NBR_CHOICE = None
    fused_peaks._PEAKS_NBR_SIG = None
    yield
    fused_peaks._PEAKS_NBR_CHOICE, fused_peaks._PEAKS_NBR_SIG = saved


@pytest.mark.parametrize('seed,quantize,th', [(60, False, 0.8), (61, True, 1.0),
                                              (62, False, 2.5), (63, False, 1e9)])
def test_peaks_nbr_equals_stock_nonzero(fresh_peaks_nbr, seed, quantize, th):
    As, Amaxs, iC2_flat = nbr_problem(seed, quantize=quantize)
    ref = stock(As, Amaxs, NT_, NT0, th).nonzero()
    for cfg in fused_peaks._PEAKS_NBR_CONFIGS:
        P = torch.empty_like(As)
        xy = fused_peaks._run_peaks_nbr(
            As, P, iC2_flat, NC2, NT_, NT0, th, cfg, scratch={})
        assert torch.equal(xy, ref), f'cfg {cfg}: {xy.shape} vs {ref.shape}'


def test_peaks_nbr_buffer_overflow_grows_without_truncation(fresh_peaks_nbr):
    As, Amaxs, iC2_flat = nbr_problem(64, quantize=False)
    ref = stock(As, Amaxs, NT_, NT0, 0.1).nonzero()
    assert len(ref) > 32
    scratch = {
        '_peaks_buf': (
            torch.empty((8,), dtype=torch.int32, device=As.device),
            torch.empty((8,), dtype=torch.int32, device=As.device),
            torch.empty((1,), dtype=torch.int32, device=As.device),
        )
    }
    xy = fused_peaks.try_peaks_nbr(
        As, Amaxs, iC2_flat, NC2, NT_, NT0, 0.1, scratch=scratch)
    assert xy is not None and torch.equal(xy, ref)
    if fused_peaks._has_atomics(As.device):  # the mask kernel has no buffer
        assert scratch['_peaks_buf'][0].numel() >= len(ref)


def test_peaks_mask_kernel_equals_stock(fresh_peaks_nbr, monkeypatch):
    """Exercise the no-atomics path used before sm_70 on any card."""
    monkeypatch.setattr(fused_peaks, '_has_atomics', lambda device: False)
    for seed, quantize, th in ((60, False, 0.8), (61, True, 1.0), (63, False, 1e9)):
        As, Amaxs, iC2_flat = nbr_problem(seed, quantize=quantize)
        ref = stock(As, Amaxs, NT_, NT0, th).nonzero()
        xy = fused_peaks._run_peaks_nbr(
            As, torch.empty_like(As), iC2_flat, NC2, NT_, NT0, th,
            fused_peaks._PEAKS_NBR_CONFIGS[0])
        assert torch.equal(xy, ref)


def test_try_peaks_nbr_gate_sets_nbr_ready_and_skips_amaxs(fresh_peaks_nbr):
    As, Amaxs, iC2_flat = nbr_problem(65)
    assert not fused_peaks.nbr_ready(As, iC2_flat, NC2, NT_, NT0)
    scratch = {}
    got = fused_peaks.try_peaks_nbr(
        As, Amaxs, iC2_flat, NC2, NT_, NT0, 0.8, scratch=scratch)
    assert got is not None
    assert torch.equal(got, stock(As, Amaxs, NT_, NT0, 0.8).nonzero())
    assert fused_peaks.nbr_ready(As, iC2_flat, NC2, NT_, NT0)
    As2, Amaxs2, iC2_2 = nbr_problem(66)
    ref2 = stock(As2, Amaxs2, NT_, NT0, 0.8).nonzero()
    garbage = torch.full_like(As2, float('nan'))
    got2 = fused_peaks.try_peaks_nbr(
        As2, garbage, iC2_2, NC2, NT_, NT0, 0.8, scratch=scratch)
    assert torch.equal(got2, ref2)


def test_try_peaks_nbr_env_switch(fresh_peaks_nbr, monkeypatch):
    monkeypatch.setenv('KILOSORT_NO_FUSED_PEAKS', '1')
    As, Amaxs, iC2_flat = nbr_problem(67)
    assert fused_peaks.try_peaks_nbr(
        As, Amaxs, iC2_flat, NC2, NT_, NT0, 0.8) is None
    assert not fused_peaks.nbr_ready(As, iC2_flat, NC2, NT_, NT0)
