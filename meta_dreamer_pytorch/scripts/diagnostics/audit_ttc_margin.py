#!/usr/bin/env python3
"""Offline, training-location-only TTC margin sensitivity; never relabels data."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def ttc_nearest(z, margin):
    """Vectorized swept rectangles using stored 12 actors and isotropic padding."""
    objects = z['safety_nearby'].astype(np.float64)
    present = np.isfinite(objects[:, :, 0])
    objects = np.nan_to_num(objects, nan=0.0)
    ep = z['position_m'].astype(np.float64)[:, None, :]
    ev = z['safety_ego_velocity'].astype(np.float64)[:, None, :]
    eh = z['safety_ego_heading'].astype(np.float64)[:, None]
    ed = z['safety_ego_dimensions'].astype(np.float64)
    oh = objects[:, :, 5]
    ef = np.stack((np.cos(eh), np.sin(eh)), axis=-1)
    es = np.stack((-np.sin(eh), np.cos(eh)), axis=-1)
    of = np.stack((np.cos(oh), np.sin(oh)), axis=-1)
    os = np.stack((-np.sin(oh), np.cos(oh)), axis=-1)
    d, v = objects[:, :, 1:3] - ep, objects[:, :, 3:5] - ev
    dot = lambda a, b: (a * b).sum(axis=-1)
    along, side = dot(d, ef), dot(d, es)
    valid = present & (along <= 60.0) & (along >= -40.0) & (np.abs(side) <= 15.0)
    lo = np.zeros_like(along); hi = np.full_like(along, 10.0)
    for axis in (ef, es, of, os):
        extent = ((ed[:, 0, None] + 2*margin)*np.abs(dot(ef, axis))
                  + (ed[:, 1, None] + 2*margin)*np.abs(dot(es, axis))
                  + (objects[:, :, 6] + 2*margin)*np.abs(dot(of, axis))
                  + (objects[:, :, 7] + 2*margin)*np.abs(dot(os, axis))) / 2.0
        pos, vel = dot(d, axis), dot(v, axis)
        stationary = np.abs(vel) < 1e-6
        valid &= ~(stationary & (np.abs(pos) > extent))
        with np.errstate(divide='ignore', invalid='ignore'):
            t1 = np.where(stationary, -np.inf, (-extent-pos)/vel)
            t2 = np.where(stationary, np.inf, (extent-pos)/vel)
        lo = np.maximum(lo, np.minimum(t1, t2))
        hi = np.minimum(hi, np.maximum(t1, t2))
        valid &= lo <= hi
    values = np.min(np.where(valid, lo, np.inf), axis=1)
    return np.where(np.isfinite(values), values, np.nan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch', action='append', nargs=2, required=True, metavar=('SUMMARY', 'ROLLOUT_DIR'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    margins = (0., .25, .5)
    records = []
    checks = Counter()
    for summary_name, root in args.batch:
        batch = json.loads(Path(summary_name).read_text())
        for row in batch['rows']:
            if row['status'] not in ('completed', 'resumed'):
                raise ValueError('incomplete batch')
            job = row['job']
            if str(job['location_id']) not in ('0', '2', '4', '5', '6') or job['split'] != 'train':
                raise ValueError('held-out location in exploratory audit')
            with np.load(Path(root)/job['job_id']/f"{job['sample_id']}_pid_rollout.npz") as z:
                collision = np.flatnonzero(z['collision'])
                event = int(collision[0]) if len(collision) else None
                sequence = {str(m): ttc_nearest(z, m) for m in margins}
                stored = z['safety_swept_ttc']
                base = sequence['0.0']
                # Exact minima can differ when the true minimum is outside the
                # 12 stored actors; compare alarm status explicitly as well.
                checks['frames'] += len(stored)
                checks['baseline_alarm_disagreement_frames'] += int(np.sum((np.isfinite(base)&(base<1.5)) != (np.isfinite(stored)&(stored<1.5))))
                checks['baseline_value_mismatch_frames'] += int(np.sum((np.isfinite(base) != np.isfinite(stored)) | (np.isfinite(base)&np.isfinite(stored)&(np.abs(base-stored)>1e-3))))
                item = {'job_id': job['job_id'], 'sample_id': job['sample_id'], 'location_id': job['location_id'], 'collision': event is not None}
                for name, values in sequence.items():
                    window = values[max(0, event-50):event] if event is not None else values
                    hits = np.flatnonzero(np.isfinite(window) & (window < 1.5))
                    item[f'warn_m{name}'] = bool(len(hits))
                    item[f'first_lead_s_m{name}'] = float((len(window)-hits[0])/25) if event is not None and len(hits) else None
                records.append(item)
    coll = [r for r in records if r['collision']]
    safe = [r for r in records if not r['collision']]
    payload = {'schema_version': 1, 'kind': 'exploratory_stored_nearest_ttc_margin_sensitivity',
        'warning': 'Only 12 stored closest actors, not full online traffic. Constant velocity/heading, inflated rectangles; not an improved collision label, not synchronized contact time, and not a held-out evaluation. A noncollision alarm may be a near miss, not necessarily a false alarm.',
        'threshold_s': 1.5, 'collision_pre_event_window_s': 2.0, 'sources': args.batch,
        'comparison': {str(m): {'collisions_with_warning': sum(r[f'warn_m{m}'] for r in coll),
                                'noncollision_episodes_with_any_warning': sum(r[f'warn_m{m}'] for r in safe)} for m in margins},
        'summary': {'episodes': len(records), 'collisions': len(coll), 'noncollisions': len(safe), **checks}, 'records': records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps({'summary': payload['summary'], 'comparison': payload['comparison']}))


if __name__ == '__main__':
    main()
