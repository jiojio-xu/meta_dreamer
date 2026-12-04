#!/usr/bin/env python3
"""Create a non-destructive view of complete safety batches for grouped training."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', action='append', nargs=2, metavar=('SUMMARY', 'ROLLOUT_DIR'), required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    rows, sources, seen, prior_samples = [], [], set(), set()
    for summary_name, rollout_name in args.batch:
        summary, rollout = Path(summary_name).resolve(), Path(rollout_name).resolve()
        batch = json.loads(summary.read_text())
        sources.append(str(summary))
        batch_samples = {row['job']['sample_id'] for row in batch['rows']}
        if prior_samples & batch_samples:
            raise ValueError(f'Overlapping source samples across batches: {sorted(prior_samples & batch_samples)}')
        prior_samples.update(batch_samples)
        for row in batch['rows']:
            job = row['job']
            job_id = job['job_id']
            if row['status'] not in ('completed', 'resumed'):
                raise ValueError(f'Incomplete job: {job_id}')
            if job_id in seen:
                raise ValueError(f'Duplicate job: {job_id}')
            source = rollout / job_id
            if not (source / f"{job['sample_id']}_pid_rollout.npz").is_file():
                raise FileNotFoundError(source)
            seen.add(job_id)
            rows.append((row, source))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for row, source in rows:
        dest = args.output_dir / row['job']['job_id']
        if dest.is_symlink():
            if dest.resolve() != source:
                raise ValueError(f'Conflicting existing link: {dest}')
        elif dest.exists():
            raise ValueError(f'Existing non-link path: {dest}')
        else:
            dest.symlink_to(source, target_is_directory=True)
    payload = {'schema_version': 1, 'kind': 'combined_safety_batch_view',
               'sources': sources, 'rows': [row for row, _ in rows]}
    (args.output_dir / 'batch_summary.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(f'Combined {len(rows)} jobs from {len(sources)} batches')


if __name__ == '__main__':
    main()
