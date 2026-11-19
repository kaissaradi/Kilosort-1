"""fused_conv.conv1d_same must return cuDNN's conv1d bit for bit, or call it.

The gate decides per input signature; whatever it decides, the returned
tensor must equal the stock statement exactly.
"""
import pytest
import torch
from torch.nn.functional import conv1d

from kilosort import fused_conv

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not fused_conv._HAVE_TRITON,
    reason='needs CUDA and Triton')


@pytest.fixture(autouse=True)
def fresh():
    saved = dict(fused_conv._CHOICE)
    fused_conv._CHOICE.clear()
    yield
    fused_conv._CHOICE.clear()
    fused_conv._CHOICE.update(saved)


def stock(X, W):
    return conv1d(X.unsqueeze(1), W.unsqueeze(1), padding=W.shape[1] // 2)


@pytest.mark.parametrize('C,NT,NO,NTAP', [(64, 2000, 10, 61), (33, 1001, 6, 61),
                                          (8, 300, 3, 21)])
def test_equals_stock_first_and_later_calls(C, NT, NO, NTAP):
    g = torch.Generator(device='cpu').manual_seed(C)
    W = torch.randn(NO, NTAP, generator=g).cuda()
    for seed in range(3):
        X = torch.randn(C, NT, generator=torch.Generator().manual_seed(seed)).cuda()
        got = fused_conv.conv1d_same(X, W)
        assert torch.equal(got.view(torch.int32), stock(X, W).view(torch.int32))


def test_every_config_where_enabled():
    g = torch.Generator(device='cpu').manual_seed(9)
    X = torch.randn(40, 1500, generator=g).cuda()
    W = torch.randn(10, 61, generator=g).cuda()
    fused_conv.conv1d_same(X, W)
    if not any(v for v in fused_conv._CHOICE.values()):
        pytest.skip('cuDNN uses a different order on this setup; stock is used')
    ref = stock(X, W)
    for cfg in fused_conv._CONFIGS:
        out = fused_conv._run(X, W, cfg)
        assert torch.equal(out.view(torch.int32), ref.view(torch.int32)), cfg


def test_env_switch(monkeypatch):
    monkeypatch.setenv('KILOSORT_NO_FUSED_CONV', '1')
    X = torch.randn(4, 100).cuda()
    W = torch.randn(2, 5).cuda()
    out = fused_conv.conv1d_same(X, W)
    assert torch.equal(out, stock(X, W))
    assert not fused_conv._CHOICE
