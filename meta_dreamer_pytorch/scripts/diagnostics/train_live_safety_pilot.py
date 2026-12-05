#!/usr/bin/env python3
"""Small, explicitly preliminary grouped collision-horizon safety baseline."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn


FEATURES = ['ego_speed', 'steer', 'throttle', 'front_present', 'front_gap', 'front_closing',
            'rear_present', 'rear_gap', 'rear_closing', 'long_ttc_valid', 'long_ttc',
            'swept_ttc_valid', 'swept_ttc', 'overlap']


def supervised_steps(n, collision_step, success_step, horizon, stride):
    """Yield only inputs whose full future is observed before task termination."""
    if success_step is not None and not 0 <= success_step < n:
        raise ValueError(f'invalid semantic success step {success_step} for {n} frames')
    end = success_step if success_step is not None and (collision_step is None or success_step < collision_step) else n - 1
    event = collision_step if collision_step is not None and collision_step <= end else None
    for t in range(0, end + 1, stride):
        if event is not None and t >= event:
            continue
        positive = event is not None and t < event <= t + horizon
        if not positive and t + horizon > end:
            continue
        yield t, int(positive)


def features(z, swept_override):
    speed = np.linalg.norm(z['safety_ego_velocity'], axis=1)
    cols = [np.clip(speed, 0, 50), z['action'][:, 0], z['action'][:, 1]]
    for role in ('front', 'rear'):
        gap, close = z[f'safety_{role}_gap'], z[f'safety_{role}_closing']
        present = np.isfinite(gap)
        cols.extend([present.astype(float), np.clip(np.nan_to_num(gap, nan=60.), -10, 60),
                     np.clip(np.nan_to_num(close, nan=0.), -30, 30)])
    for value in (z['safety_min_ttc'], swept_override):
        cols.extend([np.isfinite(value).astype(float), np.nan_to_num(value, nan=10., posinf=10.)])
    cols.append(z['safety_any_overlap'].astype(float))
    return np.stack(cols, axis=1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-summary', type=Path, required=True)
    parser.add_argument('--rollout-dir', type=Path, required=True)
    parser.add_argument('--ttc-sidecar-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--horizon', type=int, default=25)
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--exclude-jobs', type=Path, help='Optional JSON array of job IDs, applied before grouping')
    parser.add_argument('--semantic-evaluation', type=Path,
                        help='Censor each episode at verified merge completion; required for merge-task risk claims')
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    rows = json.loads(args.batch_summary.read_text())['rows']
    if any(r['status'] not in ('completed', 'resumed') for r in rows):
        raise ValueError('failed or incomplete rollouts; do not silently drop them')
    excluded = set(json.loads(args.exclude_jobs.read_text())) if args.exclude_jobs else set()
    available = {r['job']['job_id'] for r in rows}
    if not excluded <= available:
        raise ValueError(f'unknown excluded jobs: {sorted(excluded - available)}')
    rows = [r for r in rows if r['job']['job_id'] not in excluded]
    semantic = None
    if args.semantic_evaluation:
        evaluated = json.loads(args.semantic_evaluation.read_text())
        semantic = {}
        for record in evaluated['records']:
            job_id = record['job_id']
            if job_id in semantic:
                raise ValueError(f'duplicate semantic evaluation job: {job_id}')
            semantic[job_id] = record
        missing = {r['job']['job_id'] for r in rows} - semantic.keys()
        if missing:
            raise ValueError(f'missing semantic evaluation jobs: {sorted(missing)[:5]}')
    X, Y, groups, episodes, times = [], [], [], [], []
    collisions_by_job = {}
    post_success_collision_jobs = []
    for row in rows:
        job, summary = row['job'], row['summary']
        if job['split'] != 'train' or int(job['location_id']) not in (0, 2, 4, 5, 6):
            raise ValueError('non-training location in pilot')
        file = args.rollout_dir / job['job_id'] / f"{job['sample_id']}_pid_rollout.npz"
        with np.load(file, allow_pickle=False) as z:
            if args.ttc_sidecar_dir:
                with np.load(args.ttc_sidecar_dir / f"{job['job_id']}.npz", allow_pickle=False) as ttc:
                    if not np.array_equal(z['step'], ttc['step']):
                        raise ValueError(f"TTC step misalignment in {job['job_id']}")
                    swept = ttc['swept_ttc'].copy()
            else:
                swept = z['safety_swept_ttc']
            x = features(z, swept); coll = np.flatnonzero(z['collision']); n = len(x)
        event = int(coll[0]) if len(coll) else None
        success_step = None
        if semantic is not None:
            record = semantic[job['job_id']]
            if record['sample_id'] != job['sample_id'] or int(record['location_id']) != int(job['location_id']):
                raise ValueError(f'semantic evaluation identity mismatch: {job["job_id"]}')
            if record['first_terminal_step'] != event:
                raise ValueError(f'semantic evaluation collision mismatch: {job["job_id"]}')
            success_step = record['confirmed_success_step']
        task_collision = event is not None and (success_step is None or event <= success_step)
        collisions_by_job[job['job_id']] = task_collision
        if event is not None and not task_collision:
            post_success_collision_jobs.append(job['job_id'])
        group = f"loc{job['location_id']}_rec{summary['sample']['recording_id']}"
        for t, label in supervised_steps(n, event, success_step, args.horizon, args.stride):
            X.append(x[t]); Y.append(label); groups.append(group); episodes.append(job['job_id']); times.append(t)
    X, Y, groups, episodes, times = np.asarray(X), np.asarray(Y, dtype=np.int64), np.asarray(groups), np.asarray(episodes), np.asarray(times)
    if not len(X) or not np.isfinite(X).all():
        raise ValueError('no finite features')
    for candidate_seed in range(args.seed, args.seed + 500):
        train, val = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=candidate_seed).split(X, Y, groups))
        train_pos = len(set(episodes[train][Y[train] == 1])); val_pos = len(set(episodes[val][Y[val] == 1]))
        if train_pos >= 2 and val_pos >= 2:
            break
    else:
        raise ValueError('insufficient independent collision episodes for grouped pilot validation')
    mean = X[train].mean(0); scale = X[train].std(0); scale[scale < 1e-5] = 1
    Xn = (X - mean) / scale
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    model = nn.Sequential(nn.Linear(len(FEATURES), 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)).to(device)
    weights = min(float((Y[train] == 0).sum() / max(1, (Y[train] == 1).sum())), 20.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, device=device))
    optim = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    xt, yt = torch.from_numpy(Xn[train]).to(device), torch.from_numpy(Y[train].astype(np.float32)).to(device)
    for epoch in range(args.epochs):
        model.train()
        for idx in torch.randperm(len(train), device=device).split(256):
            loss = criterion(model(xt[idx]).squeeze(-1), yt[idx])
            optim.zero_grad(); loss.backward(); optim.step()
    model.eval()
    with torch.no_grad():
        score = torch.sigmoid(model(torch.from_numpy(Xn[val]).to(device)).squeeze(-1)).cpu().numpy()
    labels = Y[val]
    metrics = {'average_precision': float(average_precision_score(labels, score)),
               'roc_auc': float(roc_auc_score(labels, score)), 'brier_uncalibrated': float(brier_score_loss(labels, score)),
               'positive_fraction': float(labels.mean()),
               'precision_at_0_5': float(((score >= 0.5) & (labels == 1)).sum() / max(1, (score >= 0.5).sum())),
               'recall_at_0_5': float(((score >= 0.5) & (labels == 1)).sum() / max(1, (labels == 1).sum()))}
    base_rate = float(Y[train].mean())
    metrics['constant_train_prior'] = base_rate
    metrics['constant_prior_brier'] = float(brier_score_loss(labels, np.full(len(labels), base_rate)))
    metrics['random_ranking_average_precision'] = float(labels.mean())
    for name, valid_index, ttc_index in [('long_ttc', 9, 10), ('swept_ttc', 11, 12)]:
        # Missing TTC is ranked as no alarm; report coverage elsewhere. It is
        # not a calibrated probability or evidence that a state is safe.
        ttc_score = np.where(X[val, valid_index] > 0, 1.0 - np.clip(X[val, ttc_index], 0., 10.) / 10., 0.)
        metrics[f'{name}_average_precision'] = float(average_precision_score(labels, ttc_score))
        metrics[f'{name}_roc_auc'] = float(roc_auc_score(labels, ttc_score))
    val_jobs = sorted(set(episodes[val].tolist()))
    positive_jobs = [job for job in val_jobs if collisions_by_job[job]]
    negative_jobs = [job for job in val_jobs if not collisions_by_job[job]]
    # Episode alarm is descriptive, not a calibrated deployment threshold.
    metrics['collision_episode_alarm_recall_at_0_5'] = float(np.mean([
        bool(np.any(score[episodes[val] == job] >= 0.5)) for job in positive_jobs])) if positive_jobs else None
    metrics['noncollision_episode_any_alarm_at_0_5'] = float(np.mean([
        bool(np.any(score[episodes[val] == job] >= 0.5)) for job in negative_jobs])) if negative_jobs else None
    metrics['validation_collision_episodes'] = len(positive_jobs)
    metrics['validation_noncollision_episodes'] = len(negative_jobs)
    payload = {'schema_version': 2, 'kind': 'preliminary_grouped_collision_forecast',
               'warning': 'training locations only, held-out recordings; not loc1/loc3 final evaluation; small positive count; uncalibrated; fixed replay traffic',
               'label': f'collision within next {args.horizon} simulator frames; future windows censored at observed semantic success or incomplete rollout end',
               'risk_scope': 'pre_semantic_merge' if semantic is not None else 'full_pid_reference_diagnostic_only',
               'semantic_evaluation': str(args.semantic_evaluation) if args.semantic_evaluation else None,
               'excluded_post_success_collision_jobs': sorted(post_success_collision_jobs),
               'feature_names': FEATURES, 'ttc_sidecars': str(args.ttc_sidecar_dir) if args.ttc_sidecar_dir else None,
               'seed': args.seed, 'group': 'location_id + recording_id', 'split_seed': candidate_seed,
               'excluded_jobs': sorted(excluded),
               'train_groups': sorted(set(groups[train].tolist())), 'validation_groups': sorted(set(groups[val].tolist())),
               'train_frames': len(train), 'validation_frames': len(val),
               'train_positive_frames': int(Y[train].sum()), 'validation_positive_frames': int(Y[val].sum()),
               'train_positive_episodes': train_pos, 'validation_positive_episodes': val_pos,
               'positive_class_weight': weights, 'device': str(device), 'epochs': args.epochs, 'metrics': metrics}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'metrics.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    np.savez_compressed(args.output_dir / 'validation_predictions.npz', score=score, label=labels,
                        group=groups[val], job_id=episodes[val], step=times[val])
    torch.save({'state_dict': model.state_dict(), 'mean': torch.from_numpy(mean), 'scale': torch.from_numpy(scale), 'features': FEATURES,
                'horizon_frames': args.horizon, 'split_seed': candidate_seed}, args.output_dir / 'safety_pilot.pt')
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == '__main__':
    main()
