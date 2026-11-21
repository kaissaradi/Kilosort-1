import os

from numba import njit
import numpy as np
import torch
from torch.nn.functional import conv1d
import math 
from scipy.special import pdtr
from tqdm import trange 

# cache=True: measured ~1.0 s of LLVM compilation inside swarmsplitter.split
# on every process (llvmlite ffi 0.751 s + deduplicate 0.195 s in a cProfile of
# one sort). Caching persists the compiled artifact instead of rebuilding it
# per run. Semantics are unchanged -- same function, same target, same result.
@njit(cache=True, nogil=True)
def compute_CCG(st1, st2, tbin = 1/1000, nbins = 500,
                assume_sorted=False):

    K = np.zeros(2*nbins+1,)
    # Empty trains: avoid st1.max() / st2.max() on zero-length arrays.
    # Callers treat T==0 as non-refractory (see check_CCG).
    if len(st1) == 0 or len(st2) == 0:
        return K, 0.0

    if not assume_sorted:
        st1 = np.sort(st1)
        st2 = np.sort(st2)

    dt = nbins * tbin
    T = np.maximum(st1.max(), st2.max()) - np.minimum(st1.min(), st2.min())

    ilow = 0
    ihigh = 0
    j = 0

    while j<len(st2):
        while (ihigh<len(st1)) and (st1[ihigh] <= st2[j]+dt):
            ihigh += 1
        while (ilow<len(st1))  and (st1[ilow] <= st2[j]-dt):
            ilow += 1
        if ilow >=len(st1):
            break
        if st1[ilow]>st2[j]+dt:
            j += 1
            continue;
        for k in range(ilow, ihigh):
            ibin = int(np.round((st2[j] - st1[k])/tbin))
            K[ibin+nbins] += 1
        j += 1
    return K, T

#@njit()
def CCG_metrics(st1, st2, K, T, nbins=None, tbin=None, cross=False):
    irange1 = np.hstack((np.arange(1,nbins//2), np.arange(3*nbins//2, 2*nbins)))
    irange2 = np.arange(nbins-50, nbins-10)
    irange3 = np.arange(nbins+10, nbins+50)

    R00 = K[irange1].sum() / (len(irange1) * tbin * len(st1) * len(st2) /T)
    R1 = K[irange2].sum() / (len(irange2) * tbin * len(st1) * len(st2) /T)
    R2 = K[irange3].sum() / (len(irange3) * tbin * len(st1) * len(st2) /T)
    R01 = np.maximum(R1, R2)

    Q00 = np.maximum(K[irange2].mean(), K[irange3].mean())
    Q00 = np.maximum(Q00, K[irange1].mean())

    a = K[nbins]
    K[nbins] = 0

    Ri = np.zeros(10,)
    Qi = np.zeros(10,)
    for i in range(1,11):
        irange = np.arange(nbins-i, nbins+i+1)
        Ri0 = K[irange].sum() / (2*i*tbin*len(st1)*len(st2)/T)
        Ri[i-1] = Ri0

        # An auto-correlogram counts each pair of spikes twice, at +lag and at
        # -lag, so half the window sum is the number of pairs. A
        # cross-correlogram counts each pair once, so the whole sum is the
        # number of pairs and its expectation is 2*i*Q00. The old code halved
        # both and so used half of the evidence for two different trains. On
        # a ground truth, a 317-spike fragment of a 4103-spike neuron with no
        # coincidence in the window got Q12 = 0.088 (merge needs < 0.05); the
        # exact Poisson value for the same counts is 0.025.
        # Callers ask for cross=True only through use_pair_count (opt-in).
        # pdtr(n, lam) is the Poisson lower tail P(X <= n), the same value as
        # scipy.stats.poisson.cdf for integer n but about 75 times faster.
        if cross:
            n = K[irange].sum()
            lam = 2 * Q00 * i
            p = 1.0 if lam == 0 else pdtr(n, lam)
        else:
            n = K[irange].sum()/2
            lam = Q00 * i

            p = 1/2 * (1 + math.erf((n-lam)/(1e-10 + 2*lam)**.5))

        Qi[i-1] = p

    K[nbins] = a

    # NOTE: The variable names R12 and Q12 are reversed here compared to past
    #       versions of Kilosort, but the code remains unchanged. This change
    #       was made to be consistent with the methods in the Kilosort4 paper.
    R12 = np.min(Ri) / (1e-10 + np.maximum(R00, R01))
    Q12 = np.min(Qi)

    #print('%4.2f, %4.2f, %4.2f'%(R00, Q12, R12))
    return R12, Q12, Q00

def use_pair_count(two_trains, pair_count):
    """Whether check_CCG uses the corrected cross test (CCG_metrics cross=True).

    Only for two different trains, and only when the caller opts in with
    pair_count=True. The default is the old halved test for every caller.
    KILOSORT_NO_CCG_PAIR_COUNT=1 turns the corrected test off everywhere.
    """
    if not two_trains or os.environ.get('KILOSORT_NO_CCG_PAIR_COUNT'):
        return False
    return bool(pair_count)

def check_CCG(st1, st2=None, nbins = 500, tbin  = 1/1000, acg_threshold=0.2,
              ccg_threshold=0.25, assume_sorted=False, pair_count=False):
    # NOTE: The default `acg_threshold=0.2` is different from the value of 0.1
    #       used for the Kilosort4 paper. We felt this better reflects common
    #       practice for determining 'good' units, but you can set
    #       `acg_threshold=0.1` in your run settings for stricter criteria.
    # ACG path: reuse the same array. compute_CCG rebinds sorted views and does
    # not mutate spike times in place, so a defensive copy is wasted memory.
    st1 = np.asarray(st1)
    # pair_count=True asks for the corrected cross test (see use_pair_count).
    # Decided before st2 is replaced by st1 for the auto case.
    cross = use_pair_count(st2 is not None, pair_count)
    if st2 is None:
        st2 = st1
    else:
        st2 = np.asarray(st2)
    # Empty / zero-span: CCG_metrics divides by T and by len(st)*len(st2).
    if st1.size == 0 or st2.size == 0:
        return False, False, np.nan
    K, T = compute_CCG(st1, st2, nbins=nbins, tbin=tbin,
                       assume_sorted=assume_sorted)
    if T == 0:
        return False, False, np.nan
    R12, Q12, Q00 = CCG_metrics(st1, st2, K, T,  nbins = nbins, tbin = tbin,
                                cross=cross)
    is_refractory    = R12<acg_threshold  and (Q12<.2)#  or Q00<.25)
    cross_refractory = R12<ccg_threshold and (Q12<.05)# or Q00<.25)
    return is_refractory, cross_refractory, R12

def coactivity(st1, st2, nbins=500, tbin=1/1000, assume_sorted=False):
    """How often two trains fire together, relative to independence.

    Uses the same CCG as check_CCG. Returns (ratio, expected):
    ratio = max(R00, R01) as CCG_metrics defines them (observed baseline
    coincidence rate / rate expected if the trains were independent);
    expected = expected number of pairs in the far range irange1 under
    independence. Empty trains or T == 0 give (nan, 0.0).
    """
    st1 = np.asarray(st1)
    st2 = np.asarray(st2)
    if st1.size == 0 or st2.size == 0:
        return np.nan, 0.0
    K, T = compute_CCG(st1, st2, nbins=nbins, tbin=tbin,
                       assume_sorted=assume_sorted)
    if T == 0:
        return np.nan, 0.0
    # Same ranges and expressions as CCG_metrics.
    irange1 = np.hstack((np.arange(1,nbins//2), np.arange(3*nbins//2, 2*nbins)))
    irange2 = np.arange(nbins-50, nbins-10)
    irange3 = np.arange(nbins+10, nbins+50)

    R00 = K[irange1].sum() / (len(irange1) * tbin * len(st1) * len(st2) /T)
    R1 = K[irange2].sum() / (len(irange2) * tbin * len(st1) * len(st2) /T)
    R2 = K[irange3].sum() / (len(irange3) * tbin * len(st1) * len(st2) /T)
    R01 = np.maximum(R1, R2)

    expected = len(irange1) * tbin * len(st1) * len(st2) / T
    return float(np.maximum(R00, R01)), float(expected)

def similarity(Wall, W, nt=61):
    WtW = conv1d(W.reshape(-1, 1,nt), W.reshape(-1, 1 ,nt), padding = nt) 
    WtW = torch.flip(WtW, [2,])
    # Empty-template NaNs → 0 so norms stay finite
    if not torch.isfinite(Wall).all():
        Wall = torch.nan_to_num(Wall, nan=0.0, posinf=0.0, neginf=0.0)
    mu = (Wall**2).sum((1,2), keepdims=True)**.5
    Wnorm = Wall / (1e-6 + mu)
    # Fuse UtU @ WtW (same as prepare_matching) so (nU,nU,nPC,nPC) is not
    # retained; then max over lag. Bit-close to two-step on float32.
    # Run the contraction on CPU. The fused einsum allocates an (nU,nU,nPC,nPC)
    # intermediate that OOMs a 12 GB card at MEA unit counts, and Wall/W can
    # arrive on different devices here, which raises a device-mismatch error.
    Wnorm = Wnorm.cpu()
    WtW = WtW.cpu()
    similar_templates = torch.einsum('ilk, jlm, kmt -> ijt', Wnorm, Wnorm, WtW)
    similar_templates = similar_templates.amax(dim=-1).cpu().numpy()
    return similar_templates

def isi_violation_rate(st_sec, refractory_s=0.0015):
    """Fraction of spikes that violate the refractory period.

    Parameters
    ----------
    st_sec : np.ndarray
        Sorted spike times in seconds.
    refractory_s : float
        Refractory period in seconds (default 1.5 ms).

    Returns
    -------
    float
        Fraction of spikes with an ISI shorter than ``refractory_s``.
    """
    if len(st_sec) < 2:
        return 0.0
    isi = np.diff(st_sec)
    return float(np.sum(isi < refractory_s)) / len(st_sec)


def refract(iclust2, st0, acg_threshold=0.2, ccg_threshold=0.25,
            isi_threshold=0.0, isi_min_spikes=500):
    """Estimate refractory labels and contamination for every cluster.

    A cluster is labeled "good" (refractory) when EITHER criterion passes:
      1. The ACG test: R12 < acg_threshold AND Q12 < 0.2  (original rule).
      2. The ISI fallback: fewer than ``isi_threshold`` of its spikes violate
         the 1.5 ms refractory period, AND it has at least ``isi_min_spikes``
         spikes.

    The ACG shape (R12) is noisy for sparse or bursty cells. The ISI fallback
    rescues single units whose ACG shape is borderline but whose spike-train
    purity is high. Set ``isi_threshold=0`` to disable the fallback.

    Kilosort's export path supplies spike times in chronological order. Grouping
    clusters with a stable sort preserves that order, avoiding both a full
    spike-vector comparison per cluster and redundant per-cluster time sorts.
    Unordered callers retain the original sorting behavior.
    """
    iclust2 = np.asarray(iclust2)
    st0 = np.asarray(st0)
    if iclust2.size == 0:
        return np.zeros(0, dtype=bool), np.zeros(0)

    # Dense 0..max table (export path). Negative / non-int labels used to make
    # bincount raise; shift into a non-negative table like remove_duplicates.
    labels = iclust2.astype(np.int64, copy=False)
    min_lab = int(labels.min())
    max_lab = int(labels.max())
    offset = -min_lab if min_lab < 0 else 0
    Nfilt = max_lab + offset + 1

    is_refractory = np.zeros(Nfilt, dtype=bool)
    R12 = np.zeros(Nfilt)

    shifted = labels + offset
    counts = np.bincount(shifted, minlength=Nfilt)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    order = np.argsort(shifted, kind='stable')
    assume_sorted = st0.size < 2 or np.all(st0[:-1] <= st0[1:])

    for kk in range(Nfilt):
        start, stop = offsets[kk], offsets[kk + 1]
        n_spikes = stop - start
        if n_spikes <= 10:
            continue
        st1 = st0[order[start:stop]]

        if (st1.max() - st1.min()) != 0:
            is_refractory[kk], _, R12[kk] = check_CCG(
                st1, acg_threshold=acg_threshold,
                ccg_threshold=ccg_threshold, assume_sorted=assume_sorted
            )

        if not is_refractory[kk] and isi_threshold > 0 and n_spikes >= isi_min_spikes:
            st_sorted = st1 if assume_sorted else np.sort(st1)
            if isi_violation_rate(st_sorted) < isi_threshold:
                is_refractory[kk] = True

    # When labels were non-negative and dense, Nfilt == max+1 as before.
    # With an offset, index 0 is min_lab; callers that index by raw label and
    # expect max+1 length only work for min_lab>=0 (production export).
    if offset == 0:
        return is_refractory, R12
    # Negative labels: return tables sized so index = label - min_lab.
    # Documented via tests; merging_function uses non-negative clu only.
    return is_refractory, R12
