#!/usr/bin/env python3
"""Recover verified lightweight trajectory state from legacy NPZ files.

Legacy actions, rewards, dones, merge indices and RGB are deliberately not
exported as online targets. Original source files are never modified.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    counts = Counter()
    rows = []
    for split, categories in manifest['splits'].items():
        for item in categories['verified_completion']:
            source = args.source / f"rec{int(item['recording_id']):02d}" / f"track{int(item['track_id'])}.npz"
            if not source.is_file():
                counts[f'{split}_missing'] += 1
                continue
            with np.load(source, allow_pickle=False) as data:
                required = ('positions', 'lanelet_ids', 'lon_velocities', 'location_id', 'recording_id', 'track_id')
                if any(k not in data for k in required):
                    raise ValueError(f'Missing required state in {source}')
                positions, lanelets, speed = (np.asarray(data[k]) for k in required[:3])
                ids = tuple(int(data[k]) for k in required[3:])
                expected = tuple(int(item[k]) for k in ('location_id', 'recording_id', 'track_id'))
                if ids != expected or len(positions) != len(lanelets) or len(positions) != len(speed):
                    raise ValueError(f'Invalid identity or frame alignment in {source}')
                if not np.isfinite(positions).all() or not np.isfinite(speed).all():
                    raise ValueError(f'Non-finite state in {source}')
                dest = args.output / split / f"loc{ids[0]}" / f"rec{ids[1]:02d}" / f"track{ids[2]}.npz"
                dest.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dest, positions=positions, lanelet_ids=lanelets, lon_velocities=speed,
                                    location_id=ids[0], recording_id=ids[1], track_id=ids[2])
            counts[f'{split}_recovered'] += 1
            rows.append({'sample_id': item['sample_id'], 'split': split, 'source': str(source),
                         'file': str(dest.relative_to(args.output)), 'frames': len(positions)})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'recovery_manifest.json').write_text(json.dumps({
        'schema_version': 1, 'source_manifest': str(args.manifest), 'counts': dict(counts),
        'scope': 'verified completion only; legacy action/reward/done excluded', 'records': rows,
    }, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(dict(counts)))


if __name__ == '__main__':
    main()
