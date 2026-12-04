#!/usr/bin/env python3
"""Compare TTC on contact-time and post-manager vehicle states; diagnostic only."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from meta_dreamer_pytorch.experiment_pipeline.live_ttc import swept_ttc


def finite(value):
    return float(value) if math.isfinite(value) else None


def actor(snapshot, actor_id):
    hits = snapshot[snapshot[:, 0] == actor_id]
    if not len(hits):
        return None
    x = hits[0]
    return {'position': x[1:3], 'velocity': x[3:5], 'heading': x[5], 'length': x[6], 'width': x[7]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', action='append', nargs=2, metavar=('SUMMARY', 'ROLLOUT_DIR'), required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    records = []
    for summary_name, rollout_name in args.batch:
        batch = json.loads(Path(summary_name).read_text())
        for row in batch['rows']:
            if row['status'] not in ('completed', 'resumed') or not row['summary']['collision']:
                continue
            job, summary = row['job'], row['summary']
            with np.load(Path(rollout_name) / job['job_id'] / f"{job['sample_id']}_pid_rollout.npz") as z:
                index = int(np.flatnonzero(z['collision'])[0])
                events = [e for e in (summary.get('contact_events') or [])
                          if e.get('step') == index and e.get('node_type') == 'VEHICLE'
                          and e.get('scenario_id') is not None and e.get('other_position_m') is not None
                          and e.get('other_replay_velocity_mps') is not None]
                if not events or not summary.get('collision_flags_last_step', {}).get('crash_vehicle'):
                    records.append({'job_id': job['job_id'], 'status': 'contact_unavailable'})
                    continue
                e = events[0]; actor_id = int(e['scenario_id']); dims = z['safety_ego_dimensions'][index]
                contact_ego = {'position': e['ego_position_m'], 'velocity': e['ego_velocity_mps'],
                               'heading': e['ego_heading_rad'], 'length': dims[0], 'width': dims[1]}
                contact_other = {'position': e['other_position_m'], 'velocity': e['other_replay_velocity_mps'],
                                 'heading': e['other_heading_rad'], 'length': e['other_dimensions_m'][0],
                                 'width': e['other_dimensions_m'][1]}
                current_ego = {'position': z['position_m'][index], 'velocity': z['safety_ego_velocity'][index],
                               'heading': z['safety_ego_heading'][index], 'length': dims[0], 'width': dims[1]}
                now = actor(z['safety_nearby'][index], actor_id)
                previous = actor(z['safety_nearby'][index-1], actor_id) if index else None
                norm = lambda x: float(np.linalg.norm(x))
                records.append({'job_id': job['job_id'], 'status': 'observed', 'step': index,
                                'actor_id': actor_id, 'contact_source': e.get('source'),
                                'contact_time_ttc_s': finite(swept_ttc(contact_ego, contact_other)),
                                'post_step_ttc_same_actor_s': finite(swept_ttc(current_ego, now)) if now else None,
                                'previous_actor_position_current_ego_ttc_s': finite(swept_ttc(current_ego, previous)) if previous else None,
                                'actor_contact_to_post_distance_m': norm(np.asarray(now['position'])-e['other_position_m']) if now else None,
                                'actor_prior_to_contact_distance_m': norm(np.asarray(previous['position'])-e['other_position_m']) if previous else None,
                                'ego_contact_to_post_distance_m': norm(np.asarray(current_ego['position'])-e['ego_position_m']),
                                'post_step_minimum_ttc_s': finite(z['safety_swept_ttc'][index])})
    observed = [r for r in records if r['status'] == 'observed']
    shifts = [r['actor_contact_to_post_distance_m'] for r in observed if r['actor_contact_to_post_distance_m'] is not None]
    payload = {'schema_version': 1, 'kind': 'ttc_contact_timing_diagnostic',
               'caution': 'Contact snapshots can be a physics substep or an after-step state check; post-manager states are sampled after replay traffic advances. Previous-actor/current-ego is a timing diagnostic, not a synchronized online TTC or new label. The first contact is shown when there are multiple.',
               'sources': args.batch, 'summary': {'collision_jobs': len(records), 'observed': len(observed),
                    'contact_ttc_defined': sum(r['contact_time_ttc_s'] is not None for r in observed),
                    'same_actor_post_ttc_undefined': sum(r['post_step_ttc_same_actor_s'] is None for r in observed),
                    'actor_shift_median_m': float(np.median(shifts)) if shifts else None,
                    'actor_shift_max_m': float(np.max(shifts)) if shifts else None}, 'records': records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(payload['summary']))


if __name__ == '__main__':
    main()
