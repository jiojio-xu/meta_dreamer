#!/usr/bin/env python3
"""Contrast contact headings with measured ego and replay-neighbour velocities."""
import argparse
import json
import math
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--audit', type=Path, action='append', required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    results = []
    for source in args.audit:
        for r in json.loads(source.read_text())['records']:
            if (r.get('heading_difference_deg') or 0) <= 120:
                continue
            contacts = r.get('contact_events_at_collision') or r.get('contacts') or []
            c = next((e for e in contacts if e.get('ego_velocity_mps') is not None and e.get('other_replay_velocity_mps') is not None), None)
            if not c:
                results.append({'job_id': r['job_id'], 'status': 'velocity_unavailable'})
                continue
            a, b = c['ego_velocity_mps'], c['other_replay_velocity_mps']
            sa, sb = math.hypot(*a), math.hypot(*b)
            cosine = (a[0]*b[0]+a[1]*b[1])/(sa*sb) if sa*sb else None
            direction = ('low_speed_uncertain' if min(sa, sb) < 2 else
                         'velocity_opposed' if cosine is not None and cosine < -0.5 else
                         'velocity_aligned' if cosine is not None and cosine > 0.5 else 'velocity_oblique_or_unknown')
            results.append({'job_id': r['job_id'], 'location_id': r['location_id'],
                            'heading_difference_deg': r['heading_difference_deg'], 'ego_speed_mps': sa,
                            'other_replay_speed_mps': sb, 'velocity_cosine': cosine,
                            'direction_at_contact': direction, 'ego_velocity_mps': a,
                            'other_replay_velocity_mps': b, 'contact_source': c.get('source'),
                            'road_semantics': 'not yet map-verified'})
    payload = {'schema_version': 1, 'kind': 'large_heading_collision_velocity_review',
               'caution': 'Heading is vehicle orientation, not velocity direction; contact may rotate ego. Ego velocity is physical-contact state and replay velocity uses the available replay policy state; neither proves lane direction or realistic behaviour. Low speeds are uncertain.',
               'sources': [str(p) for p in args.audit], 'records': results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps([(r['job_id'], r.get('direction_at_contact', r.get('status'))) for r in results]))


if __name__ == '__main__':
    main()
