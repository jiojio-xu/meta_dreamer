#!/usr/bin/env python3
"""CPU baseline for recovered positions; group by recording, not by frame."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--recovery-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stride', type=int, default=25)
    parser.add_argument('--horizon', type=int, default=25)
    parser.add_argument('--velocity-window', type=int, default=5)
    args = parser.parse_args()
    if min(args.stride, args.horizon, args.velocity_window) < 1:
        raise ValueError('stride, horizon and velocity window must be positive')
    manifest = json.loads((args.recovery_root / 'recovery_manifest.json').read_text())
    rows = []
    for record in manifest['records']:
        with np.load(args.recovery_root / record['file'], allow_pickle=False) as source:
            positions = source['positions'].astype(np.float64)
            loc, rec = int(source['location_id']), int(source['recording_id'])
        errors = defaultdict(list)
        for t in range(args.velocity_window, len(positions) - args.horizon, args.stride):
            future = positions[t + 1:t + args.horizon + 1]
            velocity = (positions[t] - positions[t - args.velocity_window]) / args.velocity_window
            stationary = np.broadcast_to(positions[t], future.shape)
            constant_velocity = positions[t] + np.arange(1, args.horizon + 1)[:, None] * velocity
            for name, prediction in [('stationary', stationary), ('constant_velocity', constant_velocity)]:
                distance = np.linalg.norm(prediction - future, axis=1)
                errors[name].append((float(distance.mean()), float(distance[-1])))
        if errors:
            rows.append({'sample_id': record['sample_id'], 'location_id': loc, 'recording_id': rec,
                         'windows': len(errors['stationary']),
                         'metrics': {name: {'ade_m': float(np.mean(v, axis=0)[0]),
                                            'fde_m': float(np.mean(v, axis=0)[1])} for name, v in errors.items()}})
    groups = {}
    for loc, rec in sorted({(r['location_id'], r['recording_id']) for r in rows}):
        group = [r for r in rows if r['location_id'] == loc and r['recording_id'] == rec]
        groups[f'loc{loc}_rec{rec:02d}'] = {'trajectories': len(group),
            'metrics_episode_mean': {name: {key: float(np.mean([r['metrics'][name][key] for r in group]))
                for key in ('ade_m', 'fde_m')} for name in ('stationary', 'constant_velocity')}}
    result = {'schema_version': 1, 'kind': 'recovered_position_baseline_diagnostic',
              'source': str(args.recovery_root), 'assumed_frequency_hz': 25, 'horizon_frames': args.horizon,
              'scope': 'descriptive baselines only; not a learned policy or full loc-held-out validation',
              'groups': groups, 'records': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(groups, ensure_ascii=False))


if __name__ == '__main__':
    main()
