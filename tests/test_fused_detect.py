"""The fused detection kernel must never be used unless it is bit-identical.

fused_detect replaces template_match's inner loop with a Triton kernel that is
6.9x faster and, on the development machine, exactly equal to the stock loop.
"Exactly equal" is a property of cuBLAS's K-split, Triton's codegen and the
block size -- BLOCK_M=128 matched on an RTX 4000 Ada while 64 and 32 did not --
so it cannot be assumed anywhere else. The whole design rests on the runtime
gate in try_fill discarding configs that disagree.

These tests pin the gate, not the kernel: whatever try_fill decides, the
buffers it leaves behind must equal the stock loop's, on the batch it
validated against AND on a later batch it did not. A gate that enabled a
config which only happened to agree on batch 0 would pass a smoke test and
silently corrupt a sort, so the second batch is the point of this file.

The small shapes below are not a scaled-down version of the same situation:
they reject BLOCK_M=128 -- the config verified at production shapes -- and the
gate falls through to (64, 2). That is the intended behaviour and the reason
the fallback ladder exists, so do not "simplify" these shapes to match
production and do not assert a particular config.

Skipped without CUDA or without Triton, which is the fallback case anyway.
"""
import numpy as np
import pytest
import torch

from kilosort import fused_detect, spikedetect

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not fused_detect._HAVE_TRITON,
    reason='fused detection needs CUDA and Triton')


NCHAN, NK, NT, NFILT, NC, NC2, NS = 64, 10, 512, 128, 10, 20, 5


def make_problem(seed):
    """Production-shaped but small. Real detection state is not needed -- the
    kernel only cares about shapes, dtypes and the index tables."""
    dev = torch.device('cuda')
    g = torch.Generator(device='cpu').manual_seed(seed)
    B = torch.randn(NCHAN, NK, NT, generator=g).to(dev)
    weigh = torch.randn(NS, NC, NFILT, generator=g).to(dev)
    iC = torch.randint(0, NCHAN, (NC, NFILT), generator=g).to(dev)
    iC2 = torch.randint(0, NFILT, (NC2, NFILT), generator=g).to(dev)
    return B, weigh, iC, iC2.reshape(-1).contiguous()


def buffers():
    dev = torch.device('cuda')
    return (torch.empty((NFILT, NT), device=dev),
            torch.empty((NFILT, NT), dtype=torch.int32, device=dev),
            torch.empty((NFILT, NT), device=dev))


def stock(B, weigh, iC, iC2_flat, As, imaxs, Amaxs):
    """The stock body, untiled -- tiling is irrelevant here and the fused path
    is untiled by construction."""
    Aa, imax, Amax = spikedetect._template_match_body(
        B, weigh, iC, iC2_flat, NC2, NFILT)
    As.copy_(Aa)
    imaxs.copy_(imax.to(torch.int32))
    Amaxs.copy_(Amax)


@pytest.fixture(autouse=True)
def reset_choice():
    """_CHOICE is process-global and sticky by design; tests must not inherit
    each other's verdict."""
    saved = fused_detect._CHOICE
    saved_sig = fused_detect._CHOICE_SIG
    fused_detect._CHOICE = None
    fused_detect._CHOICE_SIG = None
    yield
    fused_detect._CHOICE = saved
    fused_detect._CHOICE_SIG = saved_sig


def test_gate_result_matches_stock_on_the_validated_batch():
    B, weigh, iC, iC2_flat = make_problem(0)
    As, imaxs, Amaxs = buffers()
    filled = fused_detect.try_fill(
        B, weigh, iC, iC2_flat, NC2, NFILT, As, imaxs, Amaxs,
        lambda: stock(B, weigh, iC, iC2_flat, As, imaxs, Amaxs))
    assert filled, 'first call must leave the buffers filled'

    rA, rI, rM = buffers()
    stock(B, weigh, iC, iC2_flat, rA, rI, rM)
    assert torch.equal(As, rA)
    assert torch.equal(imaxs, rI)
    assert torch.equal(Amaxs, rM)


def test_enabled_config_still_matches_on_a_later_batch():
    B, weigh, iC, iC2_flat = make_problem(0)
    As, imaxs, Amaxs = buffers()
    fused_detect.try_fill(
        B, weigh, iC, iC2_flat, NC2, NFILT, As, imaxs, Amaxs,
        lambda: stock(B, weigh, iC, iC2_flat, As, imaxs, Amaxs))
    if not fused_detect._CHOICE:
        pytest.skip('no bit-identical config on this device; stock is used')

    # Fresh data the gate never saw. Same weigh/iC so the kernel keeps the
    # shapes it validated at, which is what a real sort does batch to batch.
    B2 = torch.randn(NCHAN, NK, NT,
                     generator=torch.Generator().manual_seed(7)).cuda()
    filled = fused_detect.try_fill(
        B2, weigh, iC, iC2_flat, NC2, NFILT, As, imaxs, Amaxs,
        lambda: pytest.fail('stock_fill must not be called after the gate '
                            'has chosen a config'))
    assert filled

    rA, rI, rM = buffers()
    stock(B2, weigh, iC, iC2_flat, rA, rI, rM)
    assert torch.equal(As, rA), 'enabled config diverged on an unvalidated batch'
    assert torch.equal(imaxs, rI)
    assert torch.equal(Amaxs, rM)


def test_env_switch_forces_stock(monkeypatch):
    monkeypatch.setenv('KILOSORT_NO_FUSED_DETECT', '1')
    B, weigh, iC, iC2_flat = make_problem(1)
    As, imaxs, Amaxs = buffers()
    called = []
    filled = fused_detect.try_fill(
        B, weigh, iC, iC2_flat, NC2, NFILT, As, imaxs, Amaxs,
        lambda: called.append(1))
    assert filled is False, 'caller must be told to run the stock loop itself'
    assert not called, 'try_fill must not run stock_fill when disabled'
    assert fused_detect._CHOICE is False


def test_ineligible_dtypes_fall_back():
    B, weigh, iC, iC2_flat = make_problem(2)
    As, _, Amaxs = buffers()
    imaxs64 = torch.empty((NFILT, NT), dtype=torch.int64, device='cuda')
    filled = fused_detect.try_fill(
        B, weigh, iC, iC2_flat, NC2, NFILT, As, imaxs64, Amaxs,
        lambda: pytest.fail('stock_fill must not run during eligibility check'))
    assert filled is False


def test_a_cached_choice_is_not_reused_on_different_shapes():
    """_CHOICE outlives one sort, and which config is bit-identical is
    shape-dependent. A second run_kilosort() in the same process, on an array
    with a different channel count, must not inherit the first array's block
    size without checking it."""
    B, weigh, iC, iC2_flat = make_problem(3)
    As, imaxs, Amaxs = buffers()
    fused_detect.try_fill(
        B, weigh, iC, iC2_flat, NC2, NFILT, As, imaxs, Amaxs,
        lambda: stock(B, weigh, iC, iC2_flat, As, imaxs, Amaxs))
    if not fused_detect._CHOICE:
        pytest.skip('no bit-identical config on this device; stock is used')

    # Same problem with a different NT. Real second sorts differ by more, but
    # one changed dimension is enough to invalidate a validated block size.
    dev = torch.device('cuda')
    g = torch.Generator(device='cpu').manual_seed(11)
    nt2 = NT // 2
    B2 = torch.randn(NCHAN, NK, nt2, generator=g).to(dev)
    A2 = torch.empty((NFILT, nt2), device=dev)
    I2 = torch.empty((NFILT, nt2), dtype=torch.int32, device=dev)
    M2 = torch.empty((NFILT, nt2), device=dev)

    revalidated = []
    fused_detect.try_fill(
        B2, weigh, iC, iC2_flat, NC2, NFILT, A2, I2, M2,
        lambda: (revalidated.append(1),
                 stock(B2, weigh, iC, iC2_flat, A2, I2, M2))[1])
    assert revalidated, ('a new shape must be validated against the stock '
                         'loop, not run on the previous shape\'s config')

    r2A, r2I, r2M = (torch.empty_like(A2), torch.empty_like(I2),
                     torch.empty_like(M2))
    stock(B2, weigh, iC, iC2_flat, r2A, r2I, r2M)
    assert torch.equal(A2, r2A)
    assert torch.equal(I2, r2I)
    assert torch.equal(M2, r2M)


def test_a_cached_choice_does_not_send_a_cpu_tensor_to_the_kernel():
    """_eligible used to run only on the first call, so a CPU B reaching a
    process that had already chosen a config went straight to the Triton
    launch."""
    B, weigh, iC, iC2_flat = make_problem(4)
    As, imaxs, Amaxs = buffers()
    fused_detect.try_fill(
        B, weigh, iC, iC2_flat, NC2, NFILT, As, imaxs, Amaxs,
        lambda: stock(B, weigh, iC, iC2_flat, As, imaxs, Amaxs))
    if not fused_detect._CHOICE:
        pytest.skip('no bit-identical config on this device; stock is used')

    cpu = dict(B=B.cpu(), weigh=weigh.cpu(), iC=iC.cpu(),
               iC2=iC2_flat.cpu(), As=As.cpu(), imaxs=imaxs.cpu(),
               Amaxs=Amaxs.cpu())
    filled = fused_detect.try_fill(
        cpu['B'], cpu['weigh'], cpu['iC'], cpu['iC2'], NC2, NFILT,
        cpu['As'], cpu['imaxs'], cpu['Amaxs'],
        lambda: pytest.fail('stock_fill must not run during an eligibility '
                            'check'))
    assert filled is False, 'a CPU input must fall back to the stock loop'


def test_rows_configs_match_the_tile_kernel():
    """The 'rows' kernel does the same FMAs in the same order as the 'tile'
    kernel; where a tile config is bit-identical to stock, every rows config
    must agree with it exactly."""
    B, weigh, iC, iC2_flat = make_problem(4)
    rA, rI, rM = buffers()
    stock(B, weigh, iC, iC2_flat, rA, rI, rM)
    tiles = []
    for cfg in fused_detect._CONFIGS:
        if cfg[0] != 'tile':
            continue
        A, I, M = buffers()
        fused_detect._run(B, weigh, iC, iC2_flat, NC2, NFILT, A, I, M, cfg)
        if torch.equal(A, rA) and torch.equal(I, rI):
            tiles.append((A, I))
    if not tiles:
        pytest.skip('no tile config is bit-identical at these shapes')
    for cfg in fused_detect._CONFIGS:
        if cfg[0] != 'rows':
            continue
        A, I, M = buffers()
        fused_detect._run(B, weigh, iC, iC2_flat, NC2, NFILT, A, I, M, cfg)
        assert torch.equal(A, rA), cfg
        assert torch.equal(I, rI), cfg


@pytest.mark.parametrize('cfg', fused_detect._OLD_GPU_CONFIGS)
def test_lane_configs_match_the_rows2_kernel(cfg):
    """The old-GPU 'lane' kernel does the same FMAs in the same order as
    'rows2', so the two must agree exactly whatever stock does here. NT is cut
    to an odd length to cover the row padding."""
    B, weigh, iC, iC2_flat = make_problem(4)
    B = B[:, :, :NT - 11].contiguous()
    ref = [b[:, :NT - 11].contiguous() for b in buffers()]
    got = [torch.empty_like(b) for b in ref]
    fused_detect._run(B, weigh, iC, iC2_flat, NC2, NFILT, *ref, ('rows2', 128, 1))
    fused_detect._run(B, weigh, iC, iC2_flat, NC2, NFILT, *got, cfg)
    for g, r in zip(got, ref):
        assert torch.equal(g, r)


@pytest.mark.parametrize('major,first', [(5, 'lane'), (6, 'lane'), (7, 'rows2'),
                                         (8, 'rows2')])
def test_lane_is_only_offered_before_volta(monkeypatch, major, first):
    B, weigh, _, _ = make_problem(4)
    monkeypatch.setattr(torch.cuda, 'get_device_capability',
                        lambda device=None: (major, 0))
    ladder = fused_detect._configs_for(weigh, B)
    if not any(c[0] == 'rows2' for c in ladder):
        pytest.skip('rows kernels are not eligible at these shapes')
    assert ladder[0][0] == first


def test_need_amax_false_leaves_amaxs_alone():
    B, weigh, iC, iC2_flat = make_problem(5)
    As, imaxs, Amaxs = buffers()
    fused_detect.try_fill(
        B, weigh, iC, iC2_flat, NC2, NFILT, As, imaxs, Amaxs,
        lambda: stock(B, weigh, iC, iC2_flat, As, imaxs, Amaxs))
    if not fused_detect._CHOICE:
        pytest.skip('no bit-identical config on this device; stock is used')
    Amaxs.fill_(-7.0)
    fused_detect.try_fill(B, weigh, iC, iC2_flat, NC2, NFILT, As, imaxs, Amaxs,
                          lambda: pytest.fail('no stock_fill after the gate'),
                          need_amax=False)
    assert bool((Amaxs == -7.0).all())
    rA, rI, rM = buffers()
    stock(B, weigh, iC, iC2_flat, rA, rI, rM)
    assert torch.equal(As, rA) and torch.equal(imaxs, rI)
