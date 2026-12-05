#!/usr/bin/env python3
"""Build a non-copying, provenance-checked view of PID safety batches."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', action='append', nargs=3, required=True,
                        metavar=('SUMMARY', 'ROLLOUT_DIR', 'SEMANTIC_EVALUATION'))
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    root = args.output_root.resolve()
    rollouts = root / 'rollouts'
    rollouts.mkdir(parents=True, exist_ok=True)
    rows, semantic_records, sources = [], [], []
    seen = set()
    for summary_name, rollout_name, semantic_name in args.batch:
        summary_path, source_dir, semantic_path = map(Path, (summary_name, rollout_name, semantic_name))
        batch = json.loads(summary_path.read_text())
        semantic = json.loads(semantic_path.read_text())
        batch_rows = batch['rows']
        records = {record['job_id']: record for record in semantic['records']}
        job_ids = {row['job']['job_id'] for row in batch_rows}
        if len(job_ids) != len(batch_rows) or job_ids != set(records):
            raise ValueError(f'job mismatch or duplicates: {summary_path}')
        for row in batch_rows:
            if row['status'] not in ('completed', 'resumed'):
                raise ValueError(f'incomplete job: {row["job"]["job_id"]}')
            job_id = row['job']['job_id']
            if job_id in seen:
                raise ValueError(f'job repeated across batches: {job_id}')
            seen.add(job_id)
            record = records[job_id]
            if record['sample_id'] != row['job']['sample_id']:
                raise ValueError(f'sample mismatch: {job_id}')
            if bool(record['first_terminal_step'] is not None) != bool(row['summary']['collision']):
                raise ValueError(f'terminal event mismatch: {job_id}')
            source = (source_dir / job_id).resolve(strict=True)
            trajectory = source / f"{row['job']['sample_id']}_pid_rollout.npz"
            with np.load(trajectory, allow_pickle=False) as data:
                required = {'step', 'collision', 'safety_ego_velocity', 'safety_swept_ttc', 'safety_nearby'}
                if not required <= set(data.files):
                    raise ValueError(f'safety trace missing {sorted(required - set(data.files))}: {trajectory}')
            link = rollouts / job_id
            if link.is_symlink():
                if link.resolve() != source:
                    raise ValueError(f'existing link points elsewhere: {link}')
            elif link.exists():
                raise ValueError(f'existing non-link path: {link}')
            else:
                link.symlink_to(source, target_is_directory=True)
            rows.append(row)
            semantic_records.append(record)
        sources.append({'batch_summary': str(summary_path.resolve()), 'batch_sha256': digest(summary_path),
                        'semantic_evaluation': str(semantic_path.resolve()),
                        'semantic_sha256': digest(semantic_path), 'rollout_dir': str(source_dir.resolve())})
    terminal = [r for r in semantic_records if r['first_terminal_step'] is not None]
    summary = {'jobs': len(rows), 'collision': len(terminal),
               'collision_before_success': sum(r['outcome'] == 'collision' for r in terminal),
               'collision_after_success': sum(r['outcome'] == 'semantic_success' for r in terminal),
               'by_location': dict(sorted(Counter(int(r['location_id']) for r in semantic_records).items()))}
    (rollouts / 'batch_summary.json').write_text(json.dumps({'schema_version': 1, 'kind': 'noncopying_counterfactual_risk_view',
        'sources': sources, 'aggregate': summary, 'rows': rows}, ensure_ascii=False, indent=2) + '\n')
    (root / 'semantic_evaluation.json').write_text(json.dumps({'schema_version': 1,
        'kind': 'combined_lanelet_polygon_semantic_pid_evaluation', 'sources': sources,
        'summary': summary, 'records': semantic_records}, ensure_ascii=False, indent=2) + '\n')
    (root / 'view_manifest.json').write_text(json.dumps({'schema_version': 1, 'sources': sources,
        'summary': summary, 'storage': 'rollout job directories are symlinks; original data not duplicated'},
        ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
