"""Resolve "collision units": a unit that is the sum of two neighbouring units.

When two neighbouring neurons fire within a fraction of a millisecond, the
summed waveform is a consistent shape of its own. The template-matching peel
explains such an event with ONE template, so one spike is recorded where two
neurons fired, and the final clustering groups these events into a unit of
their own. Both neurons lose those spikes. On hybrid ground truth
(rat 2026-10-15-0/data001, injected pairs 60 um apart) this cost 25-50 % of
the spikes that fall within 0.25 ms of the partner's spike.

`resolve_collision_units` runs after the final merges. It finds each such
unit C and its pair (A, B), gives every C spike to A and to B at the fitted
shifts, and removes C.

A unit C is a collision unit when ALL of these hold, for some neighbours A, B:
  * C's mean waveform is fitted by shift(A) + shift(B) (least squares,
    |shift| <= MAX_SHIFT) with R2 >= R2_MIN and both weights in [W_LO, W_HI];
  * no single shifted neighbour fits C within GAIN of that R2;
  * fewer than PRESENT of C's spikes have a spike of A, or of B, where the
    fit puts it (the pair's spikes are missing exactly at C's events);
  * C has fewer than SIZE x min(n_A, n_B) spikes: a pair cannot collide more
    often than its rarer member fires. This keeps a real neuron whose shape
    happens to resemble two neighbours.

`drop_collision_templates` applies the waveform rules to the templates given
to the peel and removes the sum templates there. That is the main fix: the
first clustering makes one sum template per lag, and the peel gave each
collision to such a template (traced on the hybrids, 2026-11-12). The final
step stays for the collision units that still form in the final clustering.
"""
import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

NEIGHBOUR_UM = 200.0
MAX_SHIFT = 20          # samples
R2_MIN = 0.92
GAIN = 0.08
W_LO, W_HI = 0.5, 1.6
PRESENT = 0.30
TOL = 6                 # samples
SIZE = 0.5
MIN_SPIKES = 30
N_CHANNELS = 24         # strongest channels of C used for the fit
MAX_MEMBERS = 8         # candidate pair members per unit


def _shifted(x, shifts):
    """x: (nt, nc). Returns (len(shifts), nt * nc), zero padded."""
    out = np.zeros((len(shifts),) + x.shape, dtype=x.dtype)
    for k, s in enumerate(shifts):
        if s > 0:
            out[k, s:] = x[:-s]
        elif s < 0:
            out[k, :s] = x[-s:]
        else:
            out[k] = x
    return out.reshape(len(shifts), -1)


def _present(tc, tu, shift):
    if tu.size == 0 or tc.size == 0:
        return 0.0
    t = tc + shift
    k = np.searchsorted(tu, t)
    near = ((np.abs(t - tu[np.clip(k - 1, 0, tu.size - 1)]) <= TOL)
            | (np.abs(tu[np.clip(k, 0, tu.size - 1)] - t) <= TOL))
    return float(near.mean())


def _collision_refractory_ok(tc, tu, shift, fs):
    """Is C (shifted by `shift`) refractory with parent unit U?

    Every spike of a true collision unit C = A + B IS a spike of A (at
    t + shift_a) and of B (at t + shift_b), so C cannot fire within the
    refractory period of either parent. A real third neuron whose waveform
    resembles a linear combination of two neighbours fires independently of
    them and violates their refractory periods at ~1.0x chance rate.
    """
    from kilosort import same_neuron
    obs, exp = same_neuron.refractory_counts(tu, tc + int(shift), fs)
    if exp >= same_neuron.MIN_EXP:
        return obs <= same_neuron.DIP_RATIO * exp
    return same_neuron.no_excess(obs, exp)


# Threads for find_collision_templates. Each unit's search is independent and
# runs the same numpy calls on the same arrays; results are collected in unit
# order. While the pool runs, BLAS is limited to one thread per call, so the
# pool does not oversubscribe the cores. OpenBLAS splits a product over its
# output, not over the summed index, so a one-thread call computes each element
# with the same kernel and summation order -- checked, not assumed: on the 2088
# templates of the 20260505A/data019 peel, serial (default BLAS threads) and 8
# threads gave identical found and near-miss lists (68 + 861 entries, every
# field, floats compared exactly), 36.1 s -> 7.7 s.
# KILOSORT_COLLISION_THREADS=1 (check-only) runs serially as before.
def _n_workers():
    env = os.environ.get('KILOSORT_COLLISION_THREADS')
    if env:
        return max(1, int(env))
    return max(1, min(8, (os.cpu_count() or 1) // 2))


def _map_units(fn, items):
    n = _n_workers()
    if n <= 1 or len(items) < 2:
        return [fn(c) for c in items]
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return [fn(c) for c in items]
    from concurrent.futures import ThreadPoolExecutor
    with threadpool_limits(limits=1, user_api='blas'):
        with ThreadPoolExecutor(n) as ex:
            return list(ex.map(fn, items))


def find_collision_templates(waveforms, positions, trains=None, near_misses=None,
                             fs=0.0):
    """Indices of collision templates, with the pair that explains each.

    waveforms : (n_units, nt, n_channels) array, one common amplitude unit.
    positions : (n_channels, 2) array, um.
    trains    : list of sorted int64 spike-time arrays (samples), per unit.
    fs        : sampling rate in Hz. When > 0 with trains, also verifies that
                C is refractory with BOTH parents (A and B) at their fitted
                shifts so real intermediate neurons are never absorbed.

    Returns a list of dicts: unit, a, b, shift_a, shift_b, r2, r2_single, n.
    shift_x is where unit x's spike lies relative to C's spike time.
    near_misses : optional list; units whose best pair fit reaches R2 >= 0.80
    but which fail a rule are appended to it with the rule, for diagnosis.
    """
    wf = np.asarray(waveforms, dtype=np.float64)
    n_units = wf.shape[0]
    use_trains = trains is not None
    check_refrac = (use_trains and float(fs) > 0.0
                    and not os.environ.get('KILOSORT_NO_COLLISION_REFRAC_GUARD'))
    # Without spike trains (templates before the peel) only the waveform
    # rules apply: fit quality, gain over one template, and weights.
    counts = (np.array([t.size for t in trains]) if use_trains
              else np.full(n_units, MIN_SPIKES))
    ptp = wf.max(1) - wf.min(1)                       # (n_units, n_channels)
    main = ptp.argmax(1)
    live = np.flatnonzero((counts >= MIN_SPIKES) & (ptp.max(1) > 0))
    shifts = np.arange(-MAX_SHIFT, MAX_SHIFT + 1)
    nt = wf.shape[1]
    wf_ct = np.ascontiguousarray(wf.transpose(0, 2, 1))   # (unit, channel, time)
    def one(c):
        # One unit's search. Reads only shared arrays, so units run
        # independently (see _map_units); results are taken in unit order.
        dist = np.hypot(*(positions[main[live]] - positions[main[c]]).T)
        nb = live[(dist <= NEIGHBOUR_UM) & (live != c)
                  & ((counts[live] * SIZE > counts[c]) | (not use_trains))]
        if nb.size < 2:
            return None
        ch = np.argsort(-ptp[c])[:N_CHANNELS]
        y = wf[c][:, ch].ravel()
        yy = float(y @ y)
        if yy <= 0:
            return None
        y_back = (_shifted(wf[c][:, ch], -shifts)
                  .reshape(shifts.size, nt, ch.size)
                  .transpose(0, 2, 1).reshape(shifts.size, -1))
        # Keep the MAX_MEMBERS neighbours that fit C best on their own: both
        # members of a pair carry a large share of C. This bounds the cost.
        if nb.size > MAX_MEMBERS:
            # <shift_s(x), y> = <x, shift_-s(y)>: shift y once, not each x.
            xn = wf_ct[nb[:, None], ch[None, :]]               # (n, ch, nt)
            gs = xn.reshape(nb.size, -1) @ y_back.T            # (n, n_shifts)
            # |shift_s(x)|^2 is the energy of the samples the shift keeps.
            e = np.cumsum((xn * xn).sum(1), axis=1)            # (n, nt)
            e = np.concatenate([np.zeros((nb.size, 1)), e], axis=1)
            du = np.where(shifts >= 0, e[:, nt - np.abs(shifts)],
                          e[:, -1:] - e[:, np.abs(shifts)])
            single = (gs * gs / np.maximum(du, 1e-12)).max(1)
            nb = nb[np.sort(np.argsort(-single, kind='stable')[:MAX_MEMBERS])]
        X = np.concatenate([_shifted(wf[u][:, ch], shifts) for u in nb])
        owner = np.repeat(np.arange(nb.size), shifts.size)
        shift_of = np.tile(shifts, nb.size)
        g = X @ y
        G = X @ X.T
        dg = np.diag(G).copy()
        r1 = float((np.where(dg > 0, g * g / np.maximum(dg, 1e-12), 0.0)).max() / yy)
        det = dg[:, None] * dg[None, :] - G * G
        ok = ((det > 1e-9 * dg[:, None] * dg[None, :])
              & (owner[:, None] != owner[None, :]))
        safe = np.where(ok, det, 1.0)
        wi = (dg[None, :] * g[:, None] - G * g[None, :]) / safe
        wj = (dg[:, None] * g[None, :] - G * g[:, None]) / safe
        ok &= (wi >= W_LO) & (wi <= W_HI) & (wj >= W_LO) & (wj <= W_HI)
        r2 = np.where(ok, (wi * g[:, None] + wj * g[None, :]) / yy, -1.0)
        i, j = np.unravel_index(int(r2.argmax()), r2.shape)
        best = float(r2[i, j])
        if best < 0.80:
            return None
        a, b = int(nb[owner[i]]), int(nb[owner[j]])
        sa, sb = int(shift_of[i]), int(shift_of[j])
        row = dict(unit=int(c), a=a, b=b, shift_a=sa, shift_b=sb,
                   r2=best, r2_single=r1, n=int(counts[c]))
        if best < R2_MIN:
            why = 'r2'
        elif best - r1 < GAIN:
            why = 'gain'
        elif use_trains and not (
                _present(trains[c], trains[a], sa) < PRESENT
                and _present(trains[c], trains[b], sb) < PRESENT):
            why = 'present'
        elif check_refrac and not (
                _collision_refractory_ok(trains[c], trains[a], sa, float(fs))
                and _collision_refractory_ok(trains[c], trains[b], sb, float(fs))):
            why = 'refractory'
        else:
            return 'found', row
        return why, row

    found = []
    for res in _map_units(one, live):
        if res is None:
            continue
        why, row = res
        if why == 'found':
            found.append(row)
        elif near_misses is not None:
            near_misses.append(dict(row, failed=why))
    return found


def drop_collision_templates(ops, U):
    """Remove peel templates that are the sum of two other templates.

    U : (n_templates, n_pcs, n_channels), the templates given to the peel.
    The first clustering groups the collisions of two neighbours into
    templates of their own, one per lag. The peel then gives each collision
    to such a template and neither neuron gets its spike. Without the sum
    template the peel explains the event with the two neurons' templates.
    A template that is a member of a pair is never removed.
    Check-only switch: KILOSORT_NO_COLLISION_UNITS=1 skips the step.
    """
    ops['collision_templates'] = []
    if os.environ.get('KILOSORT_NO_COLLISION_UNITS'):
        return U
    import torch
    W = ops['wPCA'].to(U.device).float()
    wf = torch.einsum('ipc,pt->itc', torch.nan_to_num(U.float()), W)
    positions = np.stack([np.asarray(ops['xc']), np.asarray(ops['yc'])], axis=1)
    found = find_collision_templates(wf.cpu().numpy(), positions)
    members = {f['a'] for f in found} | {f['b'] for f in found}
    found = [f for f in found if f['unit'] not in members]
    ops['collision_templates'] = found
    logger.info(f'collision templates: removed {len(found)} of {U.shape[0]} '
                f'before the peel')
    if not found:
        return U
    keep = np.ones(U.shape[0], dtype=bool)
    keep[[f['unit'] for f in found]] = False
    return U[torch.as_tensor(keep, device=U.device)].contiguous()


def resolve_collision_units(ops, Wall, clu, st, tF):
    """Give each collision unit's spikes to the two units it is the sum of.

    Wall : (n_units, n_channels, n_pcs) cluster templates.
    clu, st, tF : labels, spike table (column 0 = sample) and features.
    Returns (Wall, clu, st, tF) with the collision units removed, labels
    renumbered and rows sorted by time. A C spike becomes an A spike at
    t + shift_a (the same row, relabelled) and a B spike at t + shift_b (a
    copy of the row); either is skipped where that unit already has a spike
    within TOL samples. The copy keeps the event's features, so its position
    estimate is the collision's, between the two neurons.
    Check-only switch: KILOSORT_NO_COLLISION_UNITS=1 skips the step.
    """
    ops['collision_units'] = []
    if os.environ.get('KILOSORT_NO_COLLISION_UNITS'):
        logger.info('collision units: skipped by KILOSORT_NO_COLLISION_UNITS')
        return Wall, clu, st, tF
    import torch
    n_units = int(Wall.shape[0])
    clu = np.asarray(clu)
    lab = clu.astype(np.int64)
    if lab.size == 0 or int(lab.max()) >= n_units:
        return Wall, clu, st, tF
    times = np.asarray(st)[:, 0].astype(np.int64)
    order = np.argsort(lab, kind='stable')
    edges = np.searchsorted(lab[order], np.arange(n_units + 1))
    rows = [order[edges[u]:edges[u + 1]] for u in range(n_units)]
    trains = [np.sort(times[r]) for r in rows]
    W = ops['wPCA'].to(Wall.device).float()
    wf = torch.einsum('icp,pt->itc', torch.nan_to_num(Wall.float()), W)
    # The fit uses the whitened waveforms as they are. A fit on unwhitened
    # waveforms was tried (2026-11-10): it caught no further known collision
    # unit on the hybrids and resolved 3 more units on recordings without
    # forced collisions, which could not be verified. Not adopted.
    positions = np.stack([np.asarray(ops['xc']), np.asarray(ops['yc'])], axis=1)
    near = []
    fs = float(ops.get('fs', 0.0))
    found = find_collision_templates(wf.cpu().numpy(), positions, trains,
                                     near_misses=near, fs=fs)
    # A unit named as a member of one pair cannot itself be resolved away.
    members = {f['a'] for f in found} | {f['b'] for f in found}
    near += [dict(f, failed='member') for f in found if f['unit'] in members]
    found = [f for f in found if f['unit'] not in members]
    ops['collision_units'] = found
    ops['collision_near_misses'] = near
    if not found:
        logger.info('collision units: none found')
        return Wall, clu, st, tF

    def has_spike(u, t):
        tu = trains[u]
        if tu.size == 0:
            return np.zeros(t.size, dtype=bool)
        k = np.searchsorted(tu, t)
        return ((np.abs(t - tu[np.clip(k - 1, 0, tu.size - 1)]) <= TOL)
                | (np.abs(tu[np.clip(k, 0, tu.size - 1)] - t) <= TOL))

    st = np.array(st, copy=True)
    new_lab = lab.copy()
    drop = np.zeros(lab.size, dtype=bool)
    copy_rows, copy_lab, copy_shift = [], [], []
    n_added = 0
    for f in found:
        r = rows[f['unit']]
        t = times[r]
        in_a = has_spike(f['a'], t + f['shift_a'])
        in_b = has_spike(f['b'], t + f['shift_b'])
        # the row itself becomes A's spike
        new_lab[r] = f['a']
        st[r, 0] += f['shift_a']
        drop[r[in_a]] = True
        # a copy becomes B's spike
        rb = r[~in_b]
        copy_rows.append(rb)
        copy_lab.append(np.full(rb.size, f['b'], dtype=np.int64))
        copy_shift.append(np.full(rb.size, f['shift_b'] - f['shift_a']))
        n_added += int((~in_a).sum()) + rb.size
    copy_rows = np.concatenate(copy_rows)
    st_copy = st[copy_rows].copy()
    st_copy[:, 0] += np.concatenate(copy_shift)
    keep = np.flatnonzero(~drop)
    take = np.concatenate([keep, copy_rows])
    st = np.concatenate([st[keep], st_copy])
    new_lab = np.concatenate([new_lab[keep], np.concatenate(copy_lab)])
    gone = np.zeros(n_units, dtype=bool)
    gone[[f['unit'] for f in found]] = True
    new_lab = (np.cumsum(~gone) - 1)[new_lab]
    Wall = Wall[torch.as_tensor(~gone, device=Wall.device)]
    by_time = np.argsort(st[:, 0], kind='stable')
    st = st[by_time]
    new_lab = new_lab[by_time].astype(clu.dtype)
    tF = tF[torch.as_tensor(take[by_time], device=tF.device)]
    logger.info(f'collision units: resolved {len(found)} units '
                f'({sum(f["n"] for f in found)} spikes) into '
                f'{n_added} spikes of their pairs')
    return Wall, new_lab, st, tF
