#!/usr/bin/env python3
"""Compare safety models on the same surviving validation frames."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--full', type=Path, required=True)
    ap.add_argument('--excluded', type=Path, required=True)
    ap.add_argument('--exclude-jobs', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    removed = set(json.loads(args.exclude_jobs.read_text()))
    comparisons = []
    for seed in (42, 43, 44):
        old_dir = args.full / f'safety_pilot_seed_{seed}'
        new_dir = args.excluded / f'safety_pilot_seed_{seed}'
        old_metrics = json.loads((old_dir / 'metrics.json').read_text())
        new_metrics = json.loads((new_dir / 'metrics.json').read_text())
        if old_metrics['validation_groups'] != new_metrics['validation_groups'] or old_metrics['train_groups'] != new_metrics['train_groups']:
            raise ValueError(f'group split changed for {seed}')
        with np.load(old_dir / 'validation_predictions.npz') as old, np.load(new_dir / 'validation_predictions.npz') as new:
            keep = np.array([v not in removed for v in old['job_id']])
            for field in ('job_id', 'step', 'label', 'group'):
                if not np.array_equal(old[field][keep], new[field]):
                    raise ValueError(f'different validation examples for seed {seed}: {field}')
            y, old_score, new_score = new['label'], old['score'][keep], new['score']
            comparisons.append({'seed': seed, 'split_seed': new_metrics['split_seed'],
                'common_validation_frames': len(y), 'common_positive_frames': int(y.sum()),
                'common_collision_episodes': new_metrics['validation_positive_episodes'],
                'full_model_ap': float(average_precision_score(y, old_score)),
                'excluded_model_ap': float(average_precision_score(y, new_score)),
                'ttc_ap': new_metrics['metrics']['swept_ttc_average_precision'],
                'full_model_brier': float(brier_score_loss(y, old_score)),
                'excluded_model_brier': float(brier_score_loss(y, new_score)),
                'full_device': old_metrics['device'], 'excluded_device': new_metrics['device']})
    payload = {'schema_version': 1, 'kind': 'large_heading_job_sensitivity',
               'warning': 'same validation frames and recording groups; training examples and positive prevalence differ. See device fields; exclusion does not prove cases are invalid.',
               'excluded_jobs': sorted(removed), 'comparisons': comparisons}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(comparisons))


if __name__ == '__main__':
    main()
