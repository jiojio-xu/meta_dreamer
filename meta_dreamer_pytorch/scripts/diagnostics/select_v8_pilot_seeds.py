#!/usr/bin/env python3
"""Freeze a small, recording-separated v8 train-only pilot candidate list."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


TRAIN_LOCATIONS = (0, 2, 4, 5, 6)
STRATA = ('High', 'Mid')


def key(seed: int, row: dict) -> str:
    return hashlib.sha256(f"{seed}:{row['sample_id']}".encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline-batch', type=Path, required=True)
    ap.add_argument('--baseline-audit', type=Path, required=True)
    ap.add_argument('--exclude-jobs', type=Path, action='append', required=True)
    ap.add_argument('--seed', type=int, default=20261205)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    batch = json.loads(a.baseline_batch.read_text())
    audit = json.loads(a.baseline_audit.read_text())
    metrics = {r['sample_id']: r for r in audit['records']}
    used = set()
    for path in a.exclude_jobs:
        for job in json.loads(path.read_text())['jobs']:
            used.add(job['sample_id'])
    rows = defaultdict(list)
    for row in batch['rows']:
        item = row['item']
        sample_id = item['sample_id']
        if (row['status'] != 'completed' or item['split'] != 'train'
                or int(item['location_id']) not in TRAIN_LOCATIONS or sample_id in used):
            continue
        m = metrics[sample_id]
        if m['collision'] or m['out_of_road']:
            continue
        if int(item['mainline_cross_frame']) <= int(item['merge_zone_entry_frame']):
            continue
        rows[int(item['location_id'])].append({'item': item, 'baseline_metrics': m})
    chosen = []
    for loc in TRAIN_LOCATIONS:
        recordings = set()
        for stratum in STRATA:
            eligible = [r for r in rows[loc]
                        if r['item']['density_bin_within_location'] == stratum
                        and r['item']['recording_id'] not in recordings]
            if not eligible:
                raise ValueError(f'loc{loc} has no independent {stratum} candidate')
            winner = min(eligible, key=lambda r: key(a.seed, r['item']))
            recordings.add(winner['item']['recording_id'])
            chosen.append({'sample_id': winner['item']['sample_id'],
                           'location_id': loc,
                           'recording_id': winner['item']['recording_id'],
                           'start_lane_id': winner['item']['start_lane_id'],
                           'density_bin_within_location': stratum,
                           'baseline_max_abs_lateral_m': winner['baseline_metrics']['max_abs_lateral_m'],
                           'baseline_mean_abs_longitudinal_m': winner['baseline_metrics']['mean_abs_longitudinal_m'],
                           'source_item': winner['item']})
    if len(chosen) != 10 or len({(r['location_id'], r['recording_id']) for r in chosen}) != 10:
        raise AssertionError('expected ten unique location-recording groups')
    payload = {'schema_version': 1, 'kind': 'v8_pilot_train_seed_candidates',
               'selection': 'one high-density and one mid-density candidate per train location, different recordings; SHA-256 rank; exclude v4-v7 sample IDs',
               'seed': a.seed, 'source_baseline_batch': str(a.baseline_batch),
               'source_baseline_audit': str(a.baseline_audit),
               'excluded_job_files': [str(p) for p in a.exclude_jobs],
               'excluded_sample_count': len(used),
               'status': 'candidate_only; live map/semantic timing and matched baseline must pass before intervention',
               'samples': chosen,
               'selections': {'train': [r['source_item'] for r in chosen]},
               'counts_by_location': dict(sorted(Counter(r['location_id'] for r in chosen).items()))}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'samples': [r['sample_id'] for r in chosen],
                      'counts_by_location': payload['counts_by_location']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
