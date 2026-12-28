import os
import torch
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.interpolate import interp1d
from torch.fft import fft, rfft, irfft, fftshift


def whitening_from_covariance(CC):
    """ZCA whitening matrix for a covariance matrix CC."""
    E, D, _ = torch.linalg.svd(CC)
    eps = 1e-6
    return (E / (D + eps) ** 0.5) @ E.T


def whitening_local(CC, xc, yc, nrange=32, device=torch.device('cuda')):
    """Compute whitening filter for each channel based on nearest channels."""
    Nchan = CC.shape[0]
    Wrot = torch.zeros((Nchan, Nchan), device=device, dtype=CC.dtype)
    xc = np.asarray(xc, dtype=np.float64)
    yc = np.asarray(yc, dtype=np.float64)
    ds = (xc[:, None] - xc[None, :]) ** 2 + (yc[:, None] - yc[None, :]) ** 2
    nrange = int(min(nrange, Nchan))
    nearest = np.argsort(ds, axis=1)[:, :nrange]

    for j in range(Nchan):
        ix = nearest[j]
        wrot = whitening_from_covariance(CC[np.ix_(ix, ix)])
        Wrot[j, ix] = wrot[0]
    return Wrot


def kernel2D_torch(x, y, sig=1):
    """Simple Gaussian kernel for two sets of coordinates x and y."""
    ds = ((x.unsqueeze(1) - y) ** 2).sum(-1)
    return torch.exp(-ds / (2 * sig ** 2))


def get_drift_matrix(ops, dshift, device=torch.device('cuda')):
    """For given dshift drift, compute linear drift matrix for interpolation."""
    yblk = ops['yblk']
    if ops['nblocks'] == 1:
        shifts = dshift
    else:
        finterp = interp1d(yblk, dshift, fill_value="extrapolate", kind='linear')
        shifts = finterp(ops['probe']['yc'])

    xp = np.vstack((ops['probe']['xc'], ops['probe']['yc'])).T
    yp = xp.copy()
    yp[:, 1] -= shifts

    xp = torch.from_numpy(xp).to(device)
    yp = torch.from_numpy(yp).to(device)
    Kyx = kernel2D_torch(yp, xp, ops['settings']['sig_interp'])
    return Kyx @ ops['iKxx']


def get_whitening_matrix(f, xc, yc, nskip=25, nrange=32):
    """Get the whitening matrix using every nskip batches."""
    n_chan = len(f.chan_map)
    CC = torch.zeros((n_chan, n_chan), device=f.device)
    k = 0
    n_scan = max(1, int(f.n_batches) - 1)
    batch_ids = list(range(0, n_scan, nskip))
    if getattr(f, '_iter_batches_supports_ids', False):
        batches = f.iter_batches(batch_ids=batch_ids)
    else:
        batches = (f.padded_batch_to_torch(j) for j in batch_ids)
    for X in batches:
        X = X[:, f.nt:-f.nt]
        CC = CC + (X @ X.T) / X.shape[1]
        k += 1

    if k == 0:
        raise ValueError(
            f'get_whitening_matrix found no batches to average; n_batches={f.n_batches}'
        )
    CC = CC / k
    return whitening_local(CC, xc, yc, nrange=nrange, device=f.device)


def get_highpass_filter(fs=30000, cutoff=300, device=torch.device('cuda')):
    """Filter impulse response for high-pass filtering."""
    NT = 30122
    b, a = butter(3, cutoff, fs=fs, btype='high')
    x = np.zeros(NT)
    x[NT // 2] = 1
    hp_filter = filtfilt(b, a, x).copy()
    return torch.from_numpy(hp_filter).to(device).float()


def _pad_or_crop_filter(hp_filter, NT):
    """Pad/crop the time-domain high-pass impulse response to length NT."""
    device = hp_filter.device
    ft = int(hp_filter.shape[0])
    NT = int(NT)
    if ft < NT:
        pad = (NT - ft) // 2
        return torch.cat((
            torch.zeros(pad, device=device, dtype=hp_filter.dtype),
            hp_filter,
            torch.zeros(pad + (NT - pad * 2 - ft), device=device, dtype=hp_filter.dtype),
        ))
    if ft > NT:
        crop = (ft - NT) // 2
        return hp_filter[crop:crop + NT]
    return hp_filter


def fft_highpass(hp_filter, NT=30122):
    """Complex FFT of the high-pass impulse response (length NT)."""
    return fft(_pad_or_crop_filter(hp_filter, NT))


def rfft_highpass(hp_filter, NT=30122):
    """Real-FFT of the high-pass impulse response (length NT//2+1 complex)."""
    return rfft(_pad_or_crop_filter(hp_filter, NT))


FAST_FFT_MIN_PAD = 512


def fast_highpass_len(NT):
    """Smallest even 2-3-5-smooth length with >= FAST_FFT_MIN_PAD samples of
    circular context on both sides of NT; 0 when NT itself is already smooth."""
    def smooth(n):
        for p in (2, 3, 5):
            while n % p == 0:
                n //= p
        return n == 1
    if smooth(NT) or os.environ.get('KILOSORT_NO_FAST_FFT') or NT < 4 * FAST_FFT_MIN_PAD:
        return 0
    n = NT + 2 * FAST_FFT_MIN_PAD
    n += n % 2
    while not smooth(n):
        n += 2
    return n


def apply_highpass_fast(X, fwav_r, n):
    """Same circular filter as apply_highpass_rfft at X's own length, computed at
    the FFT-friendly length n.

    Batch lengths such as 10162 = 2 * 5081 have a large prime factor and take the
    slow FFT route. X is extended by its own circular continuation, so the result
    differs only where the impulse response reaches past the padding, which is
    below float32 rounding at FAST_FFT_MIN_PAD samples (300 Hz high-pass).
    fwav_r: rfft_highpass(filter, NT=n).
    """
    NT = int(X.shape[-1])
    p = (n - NT) // 2
    Z = torch.cat((X[:, NT - p:], X, X[:, :n - NT - p]), 1)
    Y = irfft(rfft(Z) * torch.conj(fwav_r), n=n)
    # fftshift, then drop the padding
    return torch.roll(Y, n // 2, -1)[:, p:p + NT].contiguous()


def apply_highpass_rfft(X, fwav_r, NT=None):
    """Apply a precomputed rfft_highpass filter along the last dim of X."""
    if NT is None:
        NT = int(X.shape[-1])
    Y = irfft(rfft(X) * torch.conj(fwav_r), n=NT)
    return fftshift(Y, dim=-1)
