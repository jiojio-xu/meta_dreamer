#!/usr/bin/env python3
"""Audit recorded simulator TTC and outcome reproducibility by job."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch-summary', type=Path, required=True)
    p.add_argument('--rollout-dir', type=Path, required=True)
    p.add_argument('--baseline-batch', type=Path, help='Optional independent replay for reproducibility comparison')
    p.add_argument('--ttc-sidecar-dir', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    batch = json.loads(args.batch_summary.read_text())
    baseline = ({r['job']['job_id']: r for r in json.loads(args.baseline_batch.read_text())['rows']}
                if args.baseline_batch else None)
    records = []
    for row in batch['rows']:
        if row['status'] not in ('completed', 'resumed'):
            continue
        job, summary = row['job'], row['summary']
        with np.load(args.rollout_dir / job['job_id'] / f"{job['sample_id']}_pid_rollout.npz", allow_pickle=False) as z:
            if args.ttc_sidecar_dir:
                with np.load(args.ttc_sidecar_dir / f"{job['job_id']}.npz", allow_pickle=False) as ttc:
                    if not np.array_equal(z['step'], ttc['step']):
                        raise ValueError(f"TTC step misalignment in {job['job_id']}")
                    swept = ttc['swept_ttc'].copy()
            else:
                swept = z['safety_swept_ttc']
            collision = np.flatnonzero(z['collision']); n = len(z['step'])
            end = int(collision[0]) if len(collision) else n-1
            record = {'job_id': job['job_id'], 'sample_id': job['sample_id'], 'location_id': job['location_id'],
                      'recording_id': summary['sample']['recording_id'], 'collision': bool(len(collision)),
                      'prior_collision': bool(baseline[job['job_id']]['summary']['collision']) if baseline is not None else None,
                      'collision_step': int(collision[0]) if len(collision) else None, 'steps': n,
                      'minimum_traffic_count': int(z['safety_traffic_count'].min()),
                      'maximum_traffic_count': int(z['safety_traffic_count'].max())}
            for label, values in (('long', z['safety_min_ttc']), ('swept', swept)):
                valid = np.isfinite(values); before = values[max(0, end-50):end]
                record[f'{label}_valid_frames'] = int(valid.sum())
                record[f'{label}_critical_frames'] = int((valid & (values < 1.5)).sum())
                record[f'{label}_min_before_collision_2s'] = float(np.nanmin(before)) if len(collision) and np.isfinite(before).any() else None
                record[f'{label}_critical_before_collision_2s'] = bool(np.any(np.isfinite(before) & (before < 1.5))) if len(collision) else None
                threshold_steps = np.flatnonzero(np.isfinite(before) & (before < 1.5))
                record[f'{label}_first_warning_lead_s_within_2s'] = (float((len(before) - threshold_steps[0]) / 25)
                    if len(collision) and len(threshold_steps) else None)
            records.append(record)
    counts = Counter(str(r['location_id']) for r in records if r['collision'])
    collisions = [r for r in records if r['collision']]
    payload = {'schema_version': 1, 'kind': 'live_simulator_ttc_audit',
               'contract': 'ego live state and replay traffic at same simulator step; NaN is undefined, not safe; 2D assumes fixed heading and constant velocity',
               'reference_frame_alignment': 'sampled loc0/2/4/5/6 replay traffic matches raw_frame+1; raw_frame itself remains reference index',
               'summary': {'completed': len(records), 'collisions': len(collisions),
                           'collision_tracks': len({r['sample_id'] for r in collisions}),
                           'collision_by_location': dict(counts),
                           'outcome_disagreements': sum(r['collision'] != r['prior_collision'] for r in records) if baseline is not None else None,
                           'collision_1d_warning_2s': sum(r['long_critical_before_collision_2s'] for r in collisions),
                           'collision_2d_warning_2s': sum(r['swept_critical_before_collision_2s'] for r in collisions),
                           'noncollision_episodes_with_2d_critical': sum(not r['collision'] and r['swept_critical_frames'] > 0 for r in records)},
               'records': records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(payload['summary'], ensure_ascii=False))


if __name__ == '__main__':
    main()
