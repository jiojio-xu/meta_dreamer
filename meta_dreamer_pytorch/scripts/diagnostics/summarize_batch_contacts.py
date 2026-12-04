#!/usr/bin/env python3
"""Report captured physical contact identities without claiming a replay comparison."""
import argparse
import json
import math
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-summary', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    batch = json.loads(args.batch_summary.read_text())
    records, errors = [], []
    for row in batch['rows']:
        if row['status'] not in ('completed', 'resumed'):
            errors.append(row['job']['job_id'] + ':run_failed')
            continue
        summary = row['summary']
        events = summary.get('contact_events') or []
        if any('capture_error' in e for e in events):
            errors.append(row['job']['job_id'] + ':capture_error')
        if not summary['collision']:
            continue
        step = summary['steps'] - 1
        contacts = [e for e in events if e.get('step') == step and e.get('node_type') == 'VEHICLE' and e.get('scenario_id') is not None]
        confirmed = bool(summary.get('collision_flags_last_step', {}).get('crash_vehicle') and contacts)
        c = contacts[0] if contacts else {}
        a, b = c.get('ego_heading_rad'), c.get('other_heading_rad')
        angle = abs(math.degrees(math.atan2(math.sin(a-b), math.cos(a-b)))) if a is not None and b is not None else None
        records.append({'job_id': row['job']['job_id'], 'sample_id': row['job']['sample_id'],
                        'location_id': row['job']['location_id'], 'collision_step': step,
                        'confirmed_vehicle_ids': sorted({e['scenario_id'] for e in contacts}) if confirmed else [],
                        'confirmed': confirmed, 'heading_difference_deg': angle, 'contacts': contacts})
    payload = {'schema_version': 1, 'kind': 'batch_physical_contact_audit', 'source_batch': str(args.batch_summary),
               'definition': 'same-step crash_vehicle plus Bullet contact-added callback or state-check contactTest for the ego and mapped vehicle; no rerun reproducibility claim',
               'summary': {'jobs': len(batch['rows']), 'collisions': len(records),
                           'confirmed_vehicle': sum(r['confirmed'] for r in records),
                           'heading_difference_over_120_deg': sum((r['heading_difference_deg'] or 0) > 120 for r in records),
                           'errors': errors}, 'records': records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(payload['summary']))


if __name__ == '__main__':
    main()
