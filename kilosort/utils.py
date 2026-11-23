import os, sys, tempfile, shutil, pathlib, psutil
import subprocess
import time
import urllib
import importlib.util
import logging
import pprint
logger = logging.getLogger(__name__)

import numpy as np
from tqdm import tqdm

import torch

# pynvml is an optional dependency for Pytorch cuda, so existing installations
# may or may not have it. It's not worth causing an interruption for this.
if importlib.util.find_spec('pynvml') is not None:
    _NVML_EXISTS = True
else:
    _NVML_EXISTS = False

_DOWNLOADS_DIR_ENV = os.environ.get("KILOSORT_LOCAL_DOWNLOADS_PATH")
_DOWNLOADS_DIR_DEFAULT = pathlib.Path.home().joinpath('.kilosort')
DOWNLOADS_DIR = pathlib.Path(_DOWNLOADS_DIR_ENV) if _DOWNLOADS_DIR_ENV else _DOWNLOADS_DIR_DEFAULT
PROBE_DIR = DOWNLOADS_DIR.joinpath('probes')
PROBE_URLS = {
    # Same as Linear16x1_kilosortChanMap.mat
    'Linear16x1_test.mat': 'https://osf.io/download/67f012cbc56bef203cb25416/',
    # Same as neuropixPhase3B1_kilosortChanMap.mat
    'NeuroPix1_default.mat': 'https://osf.io/download/67f012cc7e1fd38cad82980a/',
    # Same as NP2_kilosortChanMap.mat
    'NeuroPix2_default.mat': 'https://osf.io/download/67f012ce033d25194f829812/'
}


def get_spike_buffer_capacity(n_batches):
    """Return an initial spike-buffer size without overallocating short runs."""
    return min(10**6, max(10**4, 10**4 * n_batches))


def grow_spike_buffer_capacity(cur_cap, k, nsp, ibatch, n_batches):
    """Rate-predicted spike buffer growth for 80M+ spike scalability.

    Doubling from 1M to 128M on an 80M-spike recording triggers 7 full-buffer
    copies and overshoots by ~48M rows (~11.5 GB wasted for tF). Once a small
    prefix of batches has been processed, project the final spike count with a
    15% safety margin so huge recordings grow in 1-2 allocations instead of 7,
    and cap growth above 4M rows at 1.5x when the projection is smaller.
    """
    need = k + nsp
    if cur_cap >= 4_000_000:
        default_cap = max(need, cur_cap + cur_cap // 2)
    else:
        default_cap = max(need, cur_cap * 2)
    if ibatch >= 20 and n_batches > ibatch + 1 and need > 0:
        est = int(1.15 * need * (n_batches / float(ibatch + 1)))
        # Only jump ahead when the estimate fits within a reasonable bound
        # (protects against a bursty early prefix over-allocating wildly).
        est = min(est, max(default_cap, cur_cap * 8))
        if est > default_cap:
            return est
    return default_cap


def get_clip_buffer_capacity(n_batches, nskip=25):
    """Return initial snippet-buffer size for wPCA/wTEMP extraction.

    Long MEA recordings still cap at 500k clips (historical default). Short
    runs only sample every `nskip` batches, so a full 500k×nt float32 slab is
    wasted RAM on fieldlab-scale tests.
    """
    n_used = max(1, (int(n_batches) + int(nskip) - 1) // int(nskip))
    return min(500_000, max(10_000, n_used * 5_000))


def group_indices_by_label(labels):
    """Map each integer label to ascending spike indices (stable).

    Equivalent to
    ``{int(k): np.flatnonzero(labels == k) for k in np.unique(labels)}``
    but uses one stable argsort + split instead of a full vector scan per
    label. Insertion order of the returned dict follows sorted label order
    (same as ``np.unique``).

    Used by merge and PC-feature export hot paths where
    ``mask = labels == k`` is applied repeatedly.
    """
    labels = np.asarray(labels)
    n = labels.size
    if n == 0:
        return {}

    order = np.argsort(labels, kind='mergesort')
    sorted_lab = labels[order]
    cuts = np.flatnonzero(sorted_lab[1:] != sorted_lab[:-1]) + 1
    starts = np.empty(cuts.size + 1, dtype=np.intp)
    starts[0] = 0
    starts[1:] = cuts
    ends = np.empty_like(starts)
    ends[:-1] = cuts
    ends[-1] = n
    return {
        int(sorted_lab[s]): order[s:e]
        for s, e in zip(starts, ends)
    }


def template_path(basename='wTEMP.npz'):
    """ currently only one set of example templates to use"""
    return cache_template_path(basename)


def cache_template_path(basename):
    cached_file = os.fspath(DOWNLOADS_DIR.joinpath(basename)) 
    if not os.path.exists(cached_file):
        url = 'https://osf.io/download/6807fb5958b763aae139aa60/'
        logger.info('Downloading: "{}" to {}\n'.format(url, cached_file))
        download_url_to_file(url, cached_file, progress=True)
    return cached_file


def download_probes(probe_dir=None):
    if probe_dir is None:
        probe_dir = PROBE_DIR
    probe_dir.mkdir(parents=True, exist_ok=True)
    for probe_name, url in PROBE_URLS.items():
        cached_file = os.fspath(probe_dir.joinpath(probe_name)) 
        if not os.path.exists(cached_file):
            logger.info('Downloading: "{}" to {}\n'.format(url, cached_file))
            try:
                download_url_to_file(url, cached_file, progress=True)
            except urllib.error.HTTPError as e:
                logger.info(f'Unable to download probe {probe_name}, error:')
                logger.info(e)


def retry_download(func, n_tries=5):
    def retry(*args, **kwargs):
        i = 0
        while True:
            try:
                func(*args, **kwargs)
                break
            except urllib.error.HTTPError as e:
                # Try it several times, wait a couple seconds between attempts.
                if i < n_tries:
                    print(f'Download failed, retrying... {i}/{n_tries-1}')
                    i += 1
                    time.sleep(1)
                else:
                    raise e
    
    return retry


@retry_download
def download_url_to_file(url, dst, progress=True):
    r"""Download object at the given URL to a local path.
            Thanks to torch, slightly modified
    Args:
        url (string): URL of the object to download
        dst (string): Full path where object will be saved, e.g. `/tmp/temporary_file`
        progress (bool, optional): whether or not to display a progress bar to stderr
            Default: True
    """
    file_size = None
    import ssl
    ssl._create_default_https_context = ssl._create_unverified_context
    u = urllib.request.urlopen(url)
    meta = u.info()
    if hasattr(meta, 'getheaders'):
        content_length = meta.getheaders("Content-Length")
    else:
        content_length = meta.get_all("Content-Length")
    if content_length is not None and len(content_length) > 0:
        file_size = int(content_length[0])
    # We deliberately save it in a temp file and move it after
    dst = os.path.expanduser(dst)
    dst_dir = os.path.dirname(dst)
    f = tempfile.NamedTemporaryFile(delete=False, dir=dst_dir)
    try:
        with tqdm(total=file_size, disable=not progress,
                  unit='B', unit_scale=True, unit_divisor=1024) as pbar:
            while True:
                buffer = u.read(8192)
                if len(buffer) == 0:
                    break
                f.write(buffer)
                pbar.update(len(buffer))
        f.close()
        shutil.move(f.name, dst)
    finally:
        f.close()
        if os.path.exists(f.name):
            os.remove(f.name)


def is_cuda_device(device):
    """True only when `device` is a cuda device AND cuda is usable.

    `torch.cuda.is_available()` is the WRONG guard for a per-run cuda call: it
    reports whether the HOST has a GPU, not whether this run uses one. On a
    CUDA machine a run with `device='cpu'` still passed that guard, and then
    `torch.cuda.memory_stats('cpu')` raised
    `ValueError: Expected a cuda device, but got: cpu`, which took the entire
    CPU path down. See tests/test_full_pipeline.py.

    Also note `device == torch.device('cuda')` is not this test: a real device
    is `cuda:0`, which compares unequal, so that form silently never fires.
    """
    if device is None:
        return False
    try:
        d = device if isinstance(device, torch.device) else torch.device(device)
    except (TypeError, RuntimeError, ValueError):
        return False
    return d.type == 'cuda' and torch.cuda.is_available()


def cuda_memory_stats(device):
    """`torch.cuda.memory_stats(device)` when that is legal, else None.

    Diagnostic only. Returning None on a CPU run keeps the key out of `ops`
    rather than storing a misleading host-wide figure.
    """
    if not is_cuda_device(device):
        return None
    return torch.cuda.memory_stats(device)


def get_performance():
    """Get resource usage information.

    Returns
    -------
    perf : dict
        Dictionary of collected information on CPU and GPU resource usage,
        with the following keys: {
            'cpu': {'util', 'mem_avail', 'mem_total', 'mem_used', 'mem_pct'}
            'gpu': {'util', 'mem_avail', 'mem_total', 'mem_used', 'mem_pct',
                    'alloc', 'alloc_pct', 'max_alloc', 'max_alloc_pct'}
            }

    Notes
    -----
    Usage values include resources used by non-Kilosort processes. This is done
    so that, in the event of an error or crash, we can see if it was due to
    exceeding system resources regardless of whether Kilosort itself was using
    all of them.

    'util' and '_pct' entries are specified as a percentage. Other entries are
    specified in GB.
    
    """

    # CPU stats
    cpu = psutil.cpu_percent()
    memory = psutil.virtual_memory()
    avail = memory.available / 2**30
    total = memory.total / 2**30
    used = total - avail
    pct = memory.percent

    cpu_stats = {
        'util': cpu, 'mem_avail': avail, 'mem_total': total,
        'mem_used': used, 'mem_pct': pct
    }

    # GPU stats
    if torch.cuda.is_available():
        if _NVML_EXISTS:
            gpu = torch.cuda.utilization()
        else:
            gpu = None
        gpu_avail, gpu_total = torch.cuda.mem_get_info()
        gpu_avail /= (2**30)  # convert bytes -> gb
        gpu_total /= (2**30)
        gpu_used = gpu_total - gpu_avail
        gpu_pct = (gpu_used / gpu_total) * 100
        allocated = torch.cuda.memory_allocated() / 2**30
        alloc_pct = (allocated / gpu_total) * 100
        max_alloc = torch.cuda.max_memory_allocated() / 2**30
        max_pct = (max_alloc / gpu_total) * 100

        gpu_stats = {
            'util': gpu, 'mem_avail': gpu_avail, 'mem_total': gpu_total,
            'mem_used': gpu_used, 'mem_pct': gpu_pct, 'alloc': allocated,
            'alloc_pct': alloc_pct, 'max_alloc': max_alloc,
            'max_alloc_pct': max_pct
        }
    else:
        gpu_stats = None

    perf = {'cpu': cpu_stats, 'gpu': gpu_stats}
    return perf


def log_performance(log=None, level=None, header=None, reset=False):
    """Log usage information for cpu, memory, gpu, and gpu memory.

    Parameters
    ----------
    log : logging.Logger; optional.
        Logger object used to write the text. If not provided, the logger for
        `kilosort.utils` will be used.
    level : str; optional.
        Logging level to use. By default, 'debug' will be used. See documentation
        for the built-in `logging` module for information on logging levels.
    header : str; optional.
        Text to output before usage information. For example, an iteration number
        when logging within a loop.
    reset : bool; default=False.
        If True, reset peak cuda memory stats after logging report.

    Notes
    -----
    Usage values include resources used by non-Kilosort processes. This is done
    so that, in the event of an error or crash, we can see if it was due to
    exceeding system resources regardless of whether Kilosort itself was using
    all of them.

    """

    perf = get_performance()

    if log is None:
        log = logger
    if level is None:
        level = 'debug'
    if header is not None:
        getattr(log, level)(' ')
        getattr(log, level)(f'{header}')

    util = perf['cpu']['util']
    avail = perf['cpu']['mem_avail']
    total = perf['cpu']['mem_total']
    used = perf['cpu']['mem_used']
    pct = perf['cpu']['mem_pct']

    getattr(log, level)('*'*56)
    getattr(log, level)(f'CPU usage:    {util:5.2f} %')
    getattr(log, level)(f'Mem used:     {pct:5.2f} %     | {used:10.2f} GB')
    getattr(log, level)(f'Mem avail:    {avail:5.2f} / {total:5.2f} GB')
    getattr(log, level)('-'*54)

    if perf['gpu'] is not None:
        gpu_util = perf['gpu']['util']
        if gpu_util is not None:
            getattr(log, level)(f'GPU usage:    {gpu_util:5.2f} %')
        else:
            getattr(log, level)(f'GPU usage:    `conda install pynvml` for GPU usage')

        gpu_total = perf['gpu']['mem_total']
        gpu_used = perf['gpu']['mem_used']
        gpu_pct = perf['gpu']['mem_pct']
        allocated = perf['gpu']['alloc']
        alloc_pct = perf['gpu']['alloc_pct']
        max_alloc = perf['gpu']['max_alloc']
        max_pct = perf['gpu']['max_alloc_pct']

        getattr(log, level)(f'GPU memory:   {gpu_pct:5.2f} %     |{gpu_used:10.2f}   / {gpu_total:8.2f} GB')
        getattr(log, level)(f'Allocated:    {alloc_pct:5.2f} %     |{allocated:10.2f}   / {gpu_total:8.2f} GB')
        getattr(log, level)(f'Max alloc:    {max_pct:5.2f} %     |{max_alloc:10.2f}   / {gpu_total:8.2f} GB')
    else:
        getattr(log, level)('GPU usage:    N/A')
        getattr(log, level)('GPU memory:   N/A')

    getattr(log, level)('*'*56)

    if reset and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def log_cuda_details(log=None):
    """Log a detailed summary of cuda stats from `torch.cuda.memory_summary`."""
    if log is None: log = logger
    if torch.cuda.is_available():
        log.debug(f'\n\n{torch.cuda.memory_summary(abbreviated=True)}\n')


def log_sorting_summary(ops, log=None, level=None):
    """Log a summary of units found, runtime and resource usage after sorting.
    
    Parameters
    ----------
    ops : dict
        Dictionary storing settings and results for all algorithmic steps
        (see `kilosort.run_kilosort`). In particular, `ops` as returned by
        `run_kilosort` after sorting is finished, or loaded from an existing
        result from v4.0.38 or later.
    log : logging.Logger; optional.
        Logger object used to write the text. If not provided, the logger for
        `kilosort.utils` will be used.
    level : str; optional.
        Logging level to use. By default, 'debug' will be used. See documentation
        for the built-in `logging` module for information on logging levels.
    
    Notes
    -----
    Usage values include resources used by non-Kilosort processes. This is done
    so that, in the event of an error or crash, we can see if it was due to
    exceeding system resources regardless of whether Kilosort itself was using
    all of them.
        
    """

    if ops.get('runtime_postproc', None) is None:
        raise ValueError('Ops must contain runtime stats (v4.0.38 or later).')

    if log is None:
        log = logger
    if level is None:
        level = 'debug'
    log_fn = getattr(log, level)

    step_keys = {
        'preprocessing': 'preproc', 'drift corr': 'drift',
        'spike det. (univ)': 'st0', 'cluster (temp)': 'clu0',
        'spike det. (learn)': 'st', 'cluster (final)': 'clu',
        'cluster merge': 'merge', 'postprocessing': 'postproc'
    }

    log_fn(' ')
    log_fn('*'*56)
    log_fn('Sorting summary')
    log_fn('-'*56)
    log_fn(f"{'Total number of units:':<30}{ops['n_units_total']:>25}")
    log_fn(f"{'Number of good units:':<30}{ops['n_units_good']:>25}")
    log_fn(f"{'Number of spikes':<30}{ops['n_spikes']:>25}")
    log_fn(f"{'Mean abs. drift':<30}{ops['mean_drift']:>22.1f} um")
    log_fn(f"{'Total runtime':<30}{ops['runtime']:>24.2f}s")

    log_fn(' ')
    log_fn('Runtime by step')
    log_fn('-'*56)
    total = ops['runtime']
    rows = _runtime_rows(ops)
    for name, step in rows:
        log_fn(_format_runtime(total, name, step))
    log_fn(_format_runtime(total, 'sum of steps', sum(s for _, s in rows)))

    gpu = True if ops['usage_postproc']['gpu'] is not None else False
    log_fn(' ')
    log_fn('Memory usage by step')
    log_fn('-'*56)
    for name, key in step_keys.items():
        log_fn(_format_usage(ops, name, key, gpu))
    log_fn('*'*56)

def _runtime_rows(ops):
    """(name, seconds) for every timed step of the sort, in order.

    The rows cover the sort from its start to `ops['runtime']`, so they sum to
    the total up to logging between steps. A step this sort did not run has no
    key in `ops` and no row (older results have only the stock rows). The
    axonal labels are timed inside the export, so 'postprocessing' is the
    export without them; `ops['runtime_postproc']` itself is unchanged.
    """
    axonal = ops.get('axonal_label')
    axonal = axonal.get('runtime') if isinstance(axonal, dict) else None
    rows = [
        ('setup', ops.get('runtime_setup')),
        ('preprocessing', ops['runtime_preproc']),
        ('drift corr', ops['runtime_drift']),
        ('save preproc. copy', ops.get('runtime_preproc_copy')),
        ('plots', ops.get('runtime_plots')),
        ('spike det. (univ)', ops['runtime_st0']),
        ('cluster (temp)', ops['runtime_clu0']),
        ('template prep', ops.get('runtime_tprep')),
        ('spike det. (learn)', ops['runtime_st']),
        ('cluster (final)', ops['runtime_clu']),
        ('cluster merge', ops['runtime_merge']),
        ('coincidence merge', ops.get('runtime_coincidence_merge')),
        ('collision units', ops.get('runtime_collision')),
        ('residual recluster', ops.get('runtime_residual')),
        ('same-neuron merge', ops.get('runtime_same_neuron')),
        ('axonal labels', axonal),
        ('postprocessing', ops['runtime_postproc'] - (axonal or 0)),
    ]
    return [(name, step) for name, step in rows if step is not None]

def _format_runtime(total, name, step):
    pct = step / total * 100
    return f"{(name + ':'):<27} {step:>15.1f}s {('(' + f'{pct:.2f}' + ') %'):>10}"

def _format_usage(ops, name, key, gpu):
    s = (f"{(name + ':'):<23}"
         + f"sys  {ops['usage_' + key]['cpu']['mem_used']:>6.1f} GB  |  ")
    if gpu:
        s += f"gpu  {ops['usage_' + key]['gpu']['max_alloc']:>5.1f} GB"
    else:
        s += f"gpu  {'N/A':>7}   "
    return s


def log_thread_count(log=None):
    if log is None:
        log = logger

    if sys.platform == 'linux':
        result = subprocess.run(['ps', '-o', 'thcount', f'{os.getpid()}'], stdout=subprocess.PIPE)
        thread_count = result.stdout.decode('utf-8').replace('\n','').replace(' ','').strip('THCNT')
    else:
        thread_count = 'N/A (linux only)'

    log.debug('')
    log.debug('--------------------')
    log.debug(f'Process thread count: {thread_count}')
    log.debug(f'num torch threads: {torch.get_num_threads()}')
    log.debug('--------------------\n')


def probe_as_string(probe):
    """Format probe dictionary as copy-pasteable-to-code string."""

    # Set numpy to print full arrays
    opt = np.get_printoptions()
    np.set_printoptions(threshold=np.inf)
    
    p = pprint.pformat(probe, indent=4, sort_dicts=False)
    # insert `np.` so that text can be copied directly to code
    p = 'np.array'.join(p.split('array'))
    p = 'dtype=np.'.join(p.split('dtype='))
    probe_text = "probe = "
    # Put curly braces on separate lines
    probe_text += p[0] + '\n ' + p[1:-1] + '\n' + p[-1]

    # Revert numpy settings
    np.set_printoptions(**opt)

    return probe_text


def ops_as_string(ops):
    """Format ops dictionary as copy-pasteable-to-code string.
    
    Notes
    -----
    Keys for `settings` and `probe` are removed since they contain a lot of
    redundant information and are difficult to format in a nested way. See
    `probe_as_string` for printing probe information.
    
    """

    ops_copy = ops.copy()
    probe_keys = list(ops['probe'].keys())
    for k in ['settings', 'probe'] + probe_keys:
        _ = ops_copy.pop(k)
    if ops_copy['filename'] is not None:
        n_files = len(ops_copy['filename'])
        if n_files > 5:
            ops_copy['filename'] = ops_copy['filename'][:5] + [f'... ({n_files} total files)']

    ops_text = "ops = "
    p = pprint.pformat(ops_copy, indent=4, sort_dicts=False)
    # Put curly braces on separate lines
    ops_text += p[0] + '\n ' + p[1:-1] + '\n' + p[-1]

    return ops_text


try:
    from numba import njit as _njit

    @_njit(cache=True)
    def _permute_rows_2d_inplace(a, perm, visited):
        n, d = a.shape
        tmp = np.empty(d, dtype=a.dtype)
        for i in range(n):
            if visited[i]:
                continue
            p = perm[i]
            if p == i:
                visited[i] = 1
                continue
            for j in range(d):
                tmp[j] = a[i, j]
            cur = i
            while True:
                visited[cur] = 1
                nxt = perm[cur]
                if nxt == i:
                    for j in range(d):
                        a[cur, j] = tmp[j]
                    break
                for j in range(d):
                    a[cur, j] = a[nxt, j]
                cur = nxt
except Exception:  # pragma: no cover
    _permute_rows_2d_inplace = None


def permute_rows_inplace(arr, perm):
    """Apply row permutation `arr[perm]` in-place on a contiguous CPU tensor/ndarray.

    Bit-identical to `arr[perm]` while using only `len(perm)` bytes of auxiliary
    memory instead of allocating a full second copy of `arr` (~19.2 GB saved for
    an 80M-spike `tF` tensor). Falls back to out-of-place indexing for CUDA or
    non-contiguous inputs.
    """
    n = int(arr.shape[0])
    if n <= 1:
        return arr
    is_torch = torch.is_tensor(arr)
    if _permute_rows_2d_inplace is None or (is_torch and (arr.is_cuda or not arr.is_contiguous())):
        return arr[torch.from_numpy(perm).to(arr.device)] if is_torch else arr[perm]
    arr_np = arr.numpy() if is_torch else arr
    if not arr_np.flags['C_CONTIGUOUS'] or not arr_np.flags['WRITEABLE']:
        return arr[torch.from_numpy(perm)] if is_torch else arr[perm]
    perm_i64 = np.ascontiguousarray(perm, dtype=np.int64)
    flat = arr_np.reshape(n, -1)
    visited = np.zeros(n, dtype=np.uint8)
    _permute_rows_2d_inplace(flat, perm_i64, visited)
    return arr
