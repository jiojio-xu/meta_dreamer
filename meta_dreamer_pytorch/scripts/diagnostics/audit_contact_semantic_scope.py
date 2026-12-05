#!/usr/bin/env python3
"""Classify confirmed contact positions against the audited task endpoint."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from meta_dreamer_pytorch.experiment_pipeline.merge_semantics import MapSemanticResolver


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--contact-summary', type=Path, required=True)
    ap.add_argument('--semantic-evaluation', type=Path, required=True)
    ap.add_argument('--batch-summary', type=Path, required=True)
    ap.add_argument('--lanelet-dir', type=Path, required=True)
    ap.add_argument('--map-dir', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    batch = {r['job']['job_id']: r for r in json.loads(args.batch_summary.read_text())['rows']}
    semantic = {r['job_id']: r for r in json.loads(args.semantic_evaluation.read_text())['records']}
    contacts = json.loads(args.contact_summary.read_text())['records']
    maps = {}
    records = []
    for row in contacts:
        job_id, loc = row['job_id'], int(row['location_id'])
        if not row['confirmed'] or job_id not in batch or job_id not in semantic:
            raise ValueError(f'unconfirmed or unmatched job: {job_id}')
        task = semantic[job_id]
        collision_step, success_step = task['first_terminal_step'], task['confirmed_success_step']
        if collision_step != row['collision_step']:
            raise ValueError(f'collision step mismatch: {job_id}')
        scope = 'post_merge' if success_step is not None and success_step < collision_step else 'pre_merge'
        if loc not in maps:
            maps[loc] = MapSemanticResolver.from_files(
                args.lanelet_dir / f'location{loc}.osm', args.map_dir / f'exid_loc{loc}_orig.net.xml')
        event = row['contacts'][0]
        shift = np.asarray(batch[job_id]['summary']['reference_coordinate_offset_m'])
        records.append({'job_id': job_id, 'location_id': loc, 'collision_step': collision_step,
                        'confirmed_success_step': success_step, 'task_scope': scope,
                        'heading_difference_deg': row['heading_difference_deg'],
                        'large_heading_difference': row['heading_difference_deg'] > 120,
                        'confirmed_vehicle_ids': row['confirmed_vehicle_ids'],
                        'ego_contact_map_class': maps[loc].classify(np.asarray(event['ego_position_m']) - shift),
                        'other_contact_map_class': maps[loc].classify(np.asarray(event['other_position_m']) - shift),
                        'contact_source': event['source']})
    high = [r for r in records if r['large_heading_difference']]
    payload = {'schema_version': 1, 'kind': 'physical_contact_map_and_task_scope_audit',
               'sources': {'contact_summary': str(args.contact_summary), 'semantic_evaluation': str(args.semantic_evaluation),
                           'batch_summary': str(args.batch_summary), 'lanelet_dir': str(args.lanelet_dir),
                           'map_dir': str(args.map_dir)},
               'caution': 'Lanelet polygon class at a contact centre is not a lane-direction or collision-feasibility judgment. Post-merge events remain physical contacts, but fall outside a merge-terminated task.',
               'summary': {'contacts': len(records), 'task_scope': dict(Counter(r['task_scope'] for r in records)),
                           'large_heading_difference': len(high),
                           'large_heading_scope': dict(Counter(r['task_scope'] for r in high))},
               'records': records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(payload['summary'], ensure_ascii=False))


if __name__ == '__main__':
    main()
