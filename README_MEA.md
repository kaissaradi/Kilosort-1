# Kilosort4, MEA fork: quick start

## 1. Sort Litke raw data directly (optional I/O, no `bin2py` or flat `.bin`)

```python
import torch
from kilosort import run_kilosort, io
from kilosort.litke import LitkeRecording

raw = ['/path/EXP/data003']                              # one or more dataXXX folders, in order
recs = [LitkeRecording(p) for p in raw]                  # drops electrode 0 (TTL)
data = recs[0] if len(recs) == 1 else io.BinaryFileGroup(file_objects=recs)
probe = io.load_probe('/path/to/LITKE_512_ARRAY.mat')

settings = {                                             # production, 60 um array (512 ch)
    'n_chan_bin': 512, 'fs': 20000, 'batch_size': 10000, 'nblocks': 0,
    'dmin': 60, 'dminx': 60, 'nearest_chans': 19, 'nt': 81, 'max_channel_distance': 66,
    'n_templates': 10, 'Th_single_ch': 5.0, 'x_centers': 10, 'whitening_range': 37,
    'ccg_threshold': 0.2, 'split_ccg_threshold': 0.4,
}
run_kilosort(settings, probe=probe, filename=str(recs[0].paths[0]), file_object=data,
             results_dir='out/kilosort4', data_dtype='int16', invert_sign=True, do_CAR=False,
             device=torch.device('cuda'), save_pc_features=False)
```

**30 µm array (519 ch):** use `LITKE_519_ARRAY_30UM.mat` and
`{'n_chan_bin': 519, 'fs': 20000, 'batch_size': 10000, 'nblocks': 0, 'dmin': 15, 'max_channel_distance': 33,
'n_templates': 10, 'Th_single_ch': 5.0, 'x_centers': 10, 'whitening_range': 37, 'ccg_threshold': 0.2,
'split_ccg_threshold': 0.4}`.

**Deterministic runs:** before importing `torch`, set `CUBLAS_WORKSPACE_CONFIG=:4096:8`, then call
`torch.use_deterministic_algorithms(True, warn_only=True)`.

## 2. Vision export (optional I/O)

```bash
python tools/export_vision.py out/kilosort4 /path/EXP/data003 -o out/vision/kilosort4 --mode exact
```

Writes `kilosort4.neurons`, `.globals`, `.ei`, and `vision_export.json` (`--mode exact` matches Java Vision bit-for-bit; `--mode accurate` skips `int16` truncation; `--good-only` exports `good` units only).

## 3. Sort a flat `int16` `.bin`

```bash
python tools/run_full_sort.py --data chunk.bin --results-dir out/kilosort4 --ops old_sort/ops.npy --deterministic
python tools/run_full_sort.py --data chunk.bin --results-dir out/kilosort4 --probe P.mat --settings S.json --invert-sign
```

## 4. Settings added in `kilosort/parameters.py`

| Setting | Default | Description |
|---|---|---|
| `split_ccg_threshold` | `0.25` | CCG threshold for tree splits (stock uses `ccg_threshold`). |
| `max_merge_sweeps` | `10` | Maximum sweeps of template-similarity duplicate merging. |
| `refractory_merge_veto` | `True` | Refuse a clustering merge whose union violates refractoriness. |
| `refractory_veto_ratio` | `0.35` | Max sub-refractory ISI ratio (vs. Poisson expectation) a merged cluster may have before `refractory_merge_veto` splits it. |
| `refractory_veto_alpha` | `0.01` | Poisson upper-tail significance required before `refractory_veto_ratio` vetoes a merge. |

## 5. Verification switches (check-only, not for production)

| Variable | Effect |
|---|---|
| `KILOSORT_NO_<X>=1` (`FUSED_DETECT`, `FUSED_PEEL`, `FUSED_PEAKS`, `FUSED_CONV`, `FAST_KPP`, `PEEL_COND`, `PEEL_STORE`, `PEEL_LUT`, `PEEL_COLMAX`, `SIDE_PROJECTION`) | Disable one GPU kernel optimization while preserving exact sort output. |
| `KILOSORT_NO_VETO_DEDUP=1` | Count sub-0.25 ms double detections as violations in the refractory veto. |
| `KILOSORT_NO_COLLISION_UNITS=1` | Disable pre-peel collision template filtering and post-peel collision unit resolution. |
| `KILOSORT_NO_PAIR_REFIT=1` | Disable two-spike collision refitting at the end of each peel batch. |
| `KILOSORT_NO_TIME_SPLIT_MERGE=1` | Disable final merging of non-coactive time-split fragments. |
| `KILOSORT_NO_CCG_PAIR_COUNT=1` | Use auto-correlogram pair halving on cross-correlogram tests of near-identical templates. |
| `KILOSORT_NO_UNASSIGNED_RELABEL=1` | Leave rows unclaimed by `kmeans_plusplus` seeds on label 0 instead of graph-neighbor relabeling. |
| `KILOSORT_NO_AMP_GATE=1` | Disable amplitude `d'` gating when spike counts are too low for tree-split CCG. |
| `KILOSORT_NO_RESPLIT=1` | Disable post-peel cluster resplitting. |
| `KILOSORT_NO_SAME_NEURON_MERGE=1` | Disable post-peel same-neuron merging and duplicate dropping. |
| `KILOSORT_NO_AXONAL_LABEL=1` | Disable axonal copy tagging on export. |
| `KILOSORT_NO_YUP_FIX=1` | Restore the stock template y-grid (`np.arange` can drop the top row; the fix appends `ymax`). |
| `KILOSORT_NO_COLLISION_REFRAC_GUARD=1` | Drop the refractory check on post-peel collision units (waveform rules only). |
| `KILOSORT_COLLISION_THREADS=1` | Resolve collision units serially (default: `min(8, cpu_count // 2)` threads; identical output). |
| `KILOSORT_NO_DIP_AMP_CHECK=1` | Skip the lag-aligned waveform check on `same_neuron` dip merges whose EI amplitudes disagree. |
| `KILOSORT_NO_BORDERLINE_DIP=1` | Disable the waveform-verified borderline-dip merge in `same_neuron`. |
| `KILOSORT_NO_PLOTS=1` | Skip `diagnostics.png` / `spike_positions.png` (drawn after results are saved; cannot change output). |
