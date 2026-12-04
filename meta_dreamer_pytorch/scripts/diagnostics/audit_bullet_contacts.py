#!/usr/bin/env python3
"""Compare contact-instrumented reruns to originals and report callback identities."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', action='append', nargs=3, metavar=('REPLAY', 'ORIGINAL', 'ORIGINAL_DIR'), required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    records = []
    for replay_name, original_name, original_dir in args.batch:
        replay_path, original_path = Path(replay_name), Path(original_name)
        replay = json.loads(replay_path.read_text())
        original = {r['job']['job_id']: r for r in json.loads(original_path.read_text())['rows']}
        for row in replay['rows']:
            job = row['job']; job_id = job['job_id']
            if row['status'] not in ('completed', 'resumed'):
                records.append({'job_id': job_id, 'status': 'rerun_failed'})
                continue
            summary = row['summary']; prior = original[job_id]['summary']
            sample_id = job['sample_id']
            with np.load(replay_path.parent / job_id / f'{sample_id}_pid_rollout.npz') as z, np.load(Path(original_dir) / job_id / f'{sample_id}_pid_rollout.npz') as old:
                events = np.flatnonzero(z['collision'])
                step = int(events[0]) if len(events) else None
                orig_events = np.flatnonzero(old['collision'])
                orig_step = int(orig_events[0]) if len(orig_events) else None
                same_positions = z['position_m'].shape == old['position_m'].shape and np.allclose(z['position_m'], old['position_m'], atol=1e-4, rtol=0)
                near = z['safety_nearby'][step] if step is not None else np.empty((0, 8))
                near = near[np.isfinite(near[:, 0])]
                nearest = int(near[np.argmin(np.linalg.norm(near[:, 1:3] - z['position_m'][step], axis=1)), 0]) if len(near) else None
            contacts = [e for e in (summary.get('contact_events') or []) if e.get('step') == step]
            ids = sorted({e['scenario_id'] for e in contacts if e.get('node_type') == 'VEHICLE' and e.get('scenario_id') is not None})
            flags = summary.get('collision_flags_last_step', {})
            confirmed = bool(ids and flags.get('crash_vehicle'))
            vehicle_contact = next((e for e in contacts if e.get('scenario_id') in ids and e.get('ego_heading_rad') is not None and e.get('other_heading_rad') is not None), None)
            angle = (abs(math.degrees(math.atan2(math.sin(vehicle_contact['ego_heading_rad'] - vehicle_contact['other_heading_rad']), math.cos(vehicle_contact['ego_heading_rad'] - vehicle_contact['other_heading_rad'])))) if vehicle_contact else None)
            errors = [e for e in (summary.get('contact_events') or []) if 'capture_error' in e]
            records.append({'job_id': job_id, 'sample_id': sample_id, 'location_id': job['location_id'],
                            'status': 'confirmed_vehicle' if confirmed else 'needs_review',
                            'collision_step': step, 'original_collision_step': orig_step,
                            'outcome_matches': summary['collision'] == prior['collision'] and step == orig_step,
                            'positions_match_1e-4m': bool(same_positions), 'flags': flags,
                            'confirmed_vehicle_ids': ids if confirmed else [], 'nearest_visible_id': nearest,
                            'heading_difference_deg': angle,
                            'nearest_is_contact': str(nearest) in ids if nearest is not None and confirmed else None,
                            'contact_events_at_collision': contacts, 'capture_errors': errors})
    payload = {'schema_version': 1, 'kind': 'bullet_contact_replay_audit',
               'definition': 'confirmed only when the MetaDrive crash_vehicle flag and a Bullet contact-added callback or state-check contactTest involving ego and mapped scenario vehicle agree at the same step; contacts may occur multiple times per step',
               'summary': {'replays': len(records), 'status_counts': dict(Counter(r['status'] for r in records)),
                           'outcome_mismatches': sum(not r.get('outcome_matches', False) for r in records),
                           'position_mismatches': sum(not r.get('positions_match_1e-4m', False) for r in records),
                           'nearest_differs': sum(r.get('nearest_is_contact') is False for r in records),
                           'heading_difference_over_120_deg': sum((r.get('heading_difference_deg') or 0) > 120 for r in records),
                           'capture_error_jobs': sum(bool(r.get('capture_errors')) for r in records)}, 'records': records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(payload['summary']))


if __name__ == '__main__':
    main()
