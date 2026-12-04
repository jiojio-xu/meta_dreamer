#!/usr/bin/env python3
"""Add opposite-direction 2-D TTC to saved live nearest-vehicle snapshots.

Previously captured same-direction all-vehicle TTC is retained. Up to 12
nearest stored vehicles are checked for other headings. Thus this correction
is conservative about missing actors: it is not complete all-traffic TTC when
the captured scene contains more than 12 actors.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_pipeline.live_ttc import nearest_conflicts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch-summary', type=Path, required=True)
    p.add_argument('--rollout-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    rows = json.loads(args.batch_summary.read_text())['rows']
    records = []
    for row in rows:
        if row['status'] not in ('completed', 'resumed'):
            raise ValueError('incomplete job; not safe to omit')
        job = row['job']; path = args.rollout_dir / job['job_id'] / f"{job['sample_id']}_pid_rollout.npz"
        with np.load(path, allow_pickle=False) as z:
            n = len(z['step']); values = np.full(n, np.nan); ids = np.full(n, -1, dtype=np.int32)
            truncated = z['safety_traffic_count'] > z['safety_nearby'].shape[1]
            for i in range(n):
                ego = {'position': z['position_m'][i], 'velocity': z['safety_ego_velocity'][i],
                       'heading': z['safety_ego_heading'][i], 'length': z['safety_ego_dimensions'][i, 0],
                       'width': z['safety_ego_dimensions'][i, 1]}
                objects = [{'id': int(o[0]), 'position': o[1:3], 'velocity': o[3:5], 'heading': o[5],
                            'length': o[6], 'width': o[7]} for o in z['safety_nearby'][i] if np.isfinite(o).all()]
                current = nearest_conflicts(ego, objects)
                previous = float(z['safety_swept_ttc'][i])
                candidates = [(previous, int(z['safety_swept_id'][i])), (current['swept_ttc'], current['swept_id'])]
                finite = [x for x in candidates if np.isfinite(x[0])]
                if finite:
                    values[i], ids[i] = min(finite)
            target = args.output_dir / f"{job['job_id']}.npz"
            args.output_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, step=z['step'], swept_ttc=values, swept_id=ids, traffic_truncated=truncated)
        records.append({'job_id':job['job_id'], 'frames': n, 'valid_frames': int(np.isfinite(values).sum()),
                        'truncated_frames': int(truncated.sum())})
    payload = {'schema_version':1, 'kind':'captured_snapshot_bidirectional_ttc',
               'limitation':'same-direction min over all recorded actors, other headings only nearest 12 snapshots; nan is not safe',
               'records':records}
    (args.output_dir / 'manifest.json').write_text(json.dumps(payload, indent=2)+'\n')
    print(json.dumps({'jobs':len(records), 'frames':sum(x['frames'] for x in records),
                      'truncated_frames':sum(x['truncated_frames'] for x in records)}))


if __name__ == '__main__':
    main()
