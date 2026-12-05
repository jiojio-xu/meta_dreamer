#!/usr/bin/env python3
"""Exploratory recording-group evaluation of padded, fixed-velocity TTC."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from meta_dreamer_pytorch.scripts.diagnostics.audit_ttc_margin import ttc_nearest


MARGINS = (0.0, 0.25, 0.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch-summary', type=Path, required=True)
    p.add_argument('--rollout-dir', type=Path, required=True)
    p.add_argument('--model-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rows = json.loads(args.batch_summary.read_text())['rows']
    labels, groups, jobs, steps, ttc_scores, events = [], [], [], [], [], []
    seen = set()
    for row in rows:
        job, summary = row['job'], row['summary']
        job_id = job['job_id']
        if row['status'] not in ('completed', 'resumed') or job['split'] != 'train' or int(job['location_id']) not in (0, 2, 4, 5, 6):
            raise ValueError(f'non-training-location or incomplete job: {job_id}')
        if job_id in seen:
            raise ValueError(f'duplicate job: {job_id}')
        seen.add(job_id)
        group = f"loc{job['location_id']}_rec{summary['sample']['recording_id']}"
        with np.load(args.rollout_dir/job_id/f"{job['sample_id']}_pid_rollout.npz") as z:
            collision = np.flatnonzero(z['collision'])
            event = int(collision[0]) if len(collision) else None
            n = len(z['step'])
            values = np.stack([ttc_nearest(z, m) for m in MARGINS], axis=1)
            # Missing TTC gets the lowest rank for this comparison only; it
            # remains undefined and is not a safe-state label.
            scores = np.where(np.isfinite(values), 1.0-np.clip(values, 0, 10)/10.0, 0.0)
            for t in range(0, n, 5):
                positive = event is not None and t < event <= t + 25
                if event is not None and t >= event:
                    continue
                if not positive and t+25 >= n:
                    continue
                labels.append(int(positive)); groups.append(group); jobs.append(job_id)
                steps.append(t); ttc_scores.append(scores[t])
            window = values[max(0,event-50):event] if event is not None else values
            event_alarms = np.any(np.isfinite(window) & (window < 1.5), axis=0).tolist()
            events.append({'job_id': job_id, 'group': group, 'collision': event is not None, 'alarms': event_alarms})
    y, group_arr, job_arr, step_arr, score_arr = (np.asarray(labels), np.asarray(groups), np.asarray(jobs),
                                                   np.asarray(steps), np.asarray(ttc_scores))
    evaluations = []
    for seed in (42,43,44):
        root = args.model_root/f'safety_pilot_seed_{seed}'
        model = json.loads((root/'metrics.json').read_text())
        train_groups, val_groups = set(model['train_groups']), set(model['validation_groups'])
        if train_groups & val_groups or set(group_arr) != train_groups | val_groups:
            raise ValueError(f'group partition mismatch for seed {seed}')
        tr, va = np.isin(group_arr, list(train_groups)), np.isin(group_arr, list(val_groups))
        with np.load(root/'validation_predictions.npz') as pred:
            for key, actual in [('label',y[va]),('group',group_arr[va]),('job_id',job_arr[va]),('step',step_arr[va])]:
                if not np.array_equal(pred[key], actual):
                    raise ValueError(f'{key} disagrees with safety model validation, seed {seed}')
            model_ap = float(average_precision_score(y[va], pred['score']))
        train_ap = [float(average_precision_score(y[tr], score_arr[tr, i])) for i in range(len(MARGINS))]
        val_ap = [float(average_precision_score(y[va], score_arr[va, i])) for i in range(len(MARGINS))]
        # Explicit tie-break: smallest margin.
        selected = int(np.argmax(train_ap))
        validation_events = [e for e in events if e['group'] in val_groups]
        event_summary = {}
        for i, m in enumerate(MARGINS):
            c = [e for e in validation_events if e['collision']]
            nc = [e for e in validation_events if not e['collision']]
            event_summary[str(m)] = {'collision_warning_episodes': sum(e['alarms'][i] for e in c),
                'collision_episodes': len(c), 'noncollision_any_warning_episodes': sum(e['alarms'][i] for e in nc),
                'noncollision_episodes': len(nc)}
        evaluations.append({'seed': seed, 'split_seed': model['split_seed'], 'selected_margin_m': MARGINS[selected],
                            'selection_rule': 'maximum training-frame average precision, ties prefer smallest margin',
                            'train_ap': dict(zip(map(str,MARGINS),train_ap)), 'validation_ap': dict(zip(map(str,MARGINS),val_ap)),
                            'selected_validation_ap': val_ap[selected], 'model_validation_ap': model_ap,
                            'validation_positive_frames': int(y[va].sum()), 'validation_frames': int(va.sum()),
                            'train_recordings': sorted(train_groups), 'validation_recordings': sorted(val_groups),
                            'validation_episode_alarms': event_summary})
    payload = {'schema_version': 1, 'kind': 'exploratory_recording_grouped_ttc_margin_evaluation',
        'warning': 'All locations are training locations; margin candidates were previously examined on the entire dataset, so this is exploratory, not a clean test or final parameter choice. Group splits overlap. Replay traffic is non-reactive; only 12 stored nearest actors are used. Undefined TTC is ranked lowest, never labelled safe. Noncollision warnings may be near misses.',
        'frame_label': 'collision in next 25 frames, sampled every 5 frames; truncated negative windows omitted',
        'sources': {'batch': str(args.batch_summary), 'rollouts': str(args.rollout_dir), 'model_root': str(args.model_root)},
        'margins_m_per_side': MARGINS, 'episodes': len(rows), 'evaluations': evaluations}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps([{'seed': e['seed'], 'selected_margin_m': e['selected_margin_m'], 'train_ap': e['train_ap'],
                       'validation_ap': e['validation_ap'], 'model_ap': e['model_validation_ap'],
                       'alarms': e['validation_episode_alarms']} for e in evaluations]))


if __name__ == '__main__':
    main()
