#!/usr/bin/env python3
"""Bilingual audit of physical collisions before and after semantic merge completion."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from plot_live_collision_audit import roads
from scientific_fonts import configure_fonts, DEFAULT_ZH_FONT, DEFAULT_EN_FONT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--semantic-evaluation', type=Path, required=True)
    ap.add_argument('--example-batch', type=Path, required=True)
    ap.add_argument('--example-rollout-dir', type=Path, required=True)
    ap.add_argument('--contact-summary', type=Path, required=True)
    ap.add_argument('--map-dir', type=Path, required=True)
    ap.add_argument('--example-job', default='loc4_rec67_track290__steer_pos50')
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--zh-font', type=Path, default=DEFAULT_ZH_FONT)
    ap.add_argument('--en-font', type=Path, default=DEFAULT_EN_FONT)
    args = ap.parse_args()
    font_names = configure_fonts(args.zh_font, args.en_font)

    semantic = json.loads(args.semantic_evaluation.read_text())
    records = [r for r in semantic['records'] if r['first_terminal_step'] is not None]
    unexpected = [r['job_id'] for r in records if r['outcome'] not in ('collision', 'semantic_success')]
    if unexpected:
        raise ValueError(f'unexpected terminal outcomes: {unexpected}')
    counts = {kind: Counter(int(r['location_id']) for r in records if r['outcome'] == kind)
              for kind in ('collision', 'semantic_success')}
    batch = json.loads(args.example_batch.read_text())
    row = next(r for r in batch['rows'] if r['job']['job_id'] == args.example_job)
    job, info = row['job'], row['summary']
    example = next(r for r in semantic['records'] if r['job_id'] == args.example_job)
    contact = next(r for r in json.loads(args.contact_summary.read_text())['records']
                   if r['job_id'] == args.example_job)
    success, collision = example['confirmed_success_step'], example['first_terminal_step']
    if success is None or collision is None or success >= collision:
        raise ValueError('example must be a collision after verified semantic merge')
    with np.load(args.example_rollout_dir / args.example_job / f"{job['sample_id']}_pid_rollout.npz") as z:
        position = z['position_m'].copy()
    event = contact['contacts'][0]
    offset = np.asarray(info['reference_coordinate_offset_m'])
    locations = sorted({int(r['location_id']) for r in semantic['records']})
    before = [counts['collision'][loc] for loc in locations]
    after = [counts['semantic_success'][loc] for loc in locations]
    colors = {'before': '#0072B2', 'after': '#D55E00', 'success': '#009E73', 'contact': '#7B3294'}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    for lang in ('zh', 'en'):
        zh = lang == 'zh'
        fig, (bars, spatial) = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={'width_ratios': [0.8, 1.2]})
        x = np.arange(len(locations))
        bars.bar(x, before, color=colors['before'], edgecolor='black', linewidth=.4)
        bars.bar(x, after, bottom=before, color=colors['after'], edgecolor='black', linewidth=.4, hatch='//', alpha=.85)
        bars.set_xticks(x, [f'loc{loc}' for loc in locations])
        bars.set_ylabel('碰撞回合数' if zh else 'Collision episodes')
        bars.set_ylim(0, max(np.add(before, after)) + 3)
        bars.grid(axis='y', color='#d9d9d9', linewidth=.6)
        bars.set_axisbelow(True)
        bars.set_title('按地点与语义终点划分' if zh else 'By location and task completion')
        for xi, count in enumerate(np.add(before, after)):
            bars.text(xi, count + .3, str(count), ha='center', fontsize=9)

        for line in roads(args.map_dir / f"exid_loc{job['location_id']}_orig.net.xml", offset):
            spatial.plot(line[:, 0], line[:, 1], color='#cbd3db', lw=.55, zorder=0)
        spatial.plot(position[:success+1, 0], position[:success+1, 1], color=colors['before'], lw=2)
        spatial.plot(position[success:collision+1, 0], position[success:collision+1, 1], color=colors['after'], lw=2)
        spatial.scatter(*position[success], s=70, marker='o', color=colors['success'], edgecolor='black', linewidth=.5, zorder=4)
        spatial.scatter(*event['ego_position_m'], s=85, marker='X', color=colors['after'], edgecolor='black', linewidth=.5, zorder=5)
        spatial.scatter(*event['other_position_m'], s=70, marker='D', facecolors='none', edgecolors=colors['contact'], linewidth=1.5, zorder=5)
        box = np.vstack([position[:collision+1], event['other_position_m']])
        spatial.set_xlim(box[:, 0].min()-20, box[:, 0].max()+20)
        spatial.set_ylim(box[:, 1].min()-20, box[:, 1].max()+20)
        spatial.set_aspect('equal', adjustable='box')
        spatial.set_xlabel('x (m)')
        spatial.set_ylabel('y (m)')
        spatial.set_title(f"{args.example_job}\n" +
            (f'汇入完成步 {success}；接触步 {collision}' if zh else f'Merge confirmed at step {success}; contact at step {collision}'), fontsize=9)
        fig.suptitle(f'物理碰撞相对汇入完成时刻（n={len(records)}）' if zh else
                     f'Physical collisions relative to merge completion (n={len(records)})', fontsize=13)
        handles = [Patch(facecolor=colors['before'], edgecolor='black'),
                   Patch(facecolor=colors['after'], edgecolor='black', hatch='//', alpha=.85),
                   Line2D([], [], color=colors['before'], lw=2),
                   Line2D([], [], color=colors['after'], lw=2),
                   Line2D([], [], marker='o', color='none', markerfacecolor=colors['success'], markeredgecolor='black', markersize=7),
                   Line2D([], [], marker='X', color='none', markerfacecolor=colors['after'], markeredgecolor='black', markersize=8),
                   Line2D([], [], marker='D', color='none', markerfacecolor='none', markeredgecolor=colors['contact'], markersize=7)]
        labels = ([f'汇入前碰撞 (n={sum(before)})', f'汇入后碰撞 (n={sum(after)})', '汇入前轨迹', '汇入后轨迹',
                   '确认汇入', '自车接触位置', '接触车辆位置'] if zh else
                  [f'Pre-merge collision (n={sum(before)})', f'Post-merge collision (n={sum(after)})',
                   'Pre-merge trajectory', 'Post-merge trajectory', 'Confirmed merge', 'Ego contact position', 'Contact vehicle position'])
        fig.legend(handles, labels, loc='lower center', ncol=4, bbox_to_anchor=(.5, .005), fontsize=9, frameon=True)
        fig.text(.5, .11, '汇入完成：语义主路连续 25 步；PID 诊断在此后继续运行。' if zh else
                 'Completion: 25 consecutive steps on semantic mainline; diagnostic PID continues beyond it.',
                 ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .15, 1, .93))
        name = f'task_collision_scope_{lang}.png'
        fig.savefig(args.output_dir / name, dpi=300)
        plt.close(fig)
        figures.append(name)
    manifest = {'schema_version': 1, 'kind': 'bilingual_task_collision_scope_figure',
                'source_semantic_evaluation': str(args.semantic_evaluation),
                'source_example_batch': str(args.example_batch), 'source_contact_summary': str(args.contact_summary),
                'map_version': 'exid_loc*_orig.net.xml', 'semantic_rule': '25 consecutive mainline steps; collision before confirmed completion counts as task collision',
                'selection': 'all physical collisions in v4-v7 PID perturbation episodes; loc0/2/4/5/6 only',
                'sample_count': len(semantic['records']), 'physical_collisions': len(records),
                'before_by_location': dict(counts['collision']), 'after_by_location': dict(counts['semantic_success']),
                'example_job': args.example_job, 'example_contact_vehicle_ids': contact['confirmed_vehicle_ids'],
                'figures': figures, 'fonts': font_names, 'unresolved_review_ids': [args.example_job],
                'caution': 'PID perturbation and fixed replay traffic, not learned-policy outcomes; polygons/centres are review aids'}
    (args.output_dir / 'figure_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'collisions': len(records), 'before': sum(before), 'after': sum(after), 'figures': figures}))


if __name__ == '__main__':
    main()
