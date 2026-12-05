#!/usr/bin/env python3
"""Matched exiD reference, undisturbed PID, and perturbed PID audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_live_collision_audit import roads
from scientific_fonts import configure_fonts, DEFAULT_ZH_FONT, DEFAULT_EN_FONT


def lateral(position: np.ndarray, reference: np.ndarray) -> np.ndarray:
    tangent = np.gradient(reference, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.stack((-tangent[:, 1], tangent[:, 0]), axis=1)
    return np.sum((position-reference) * normal, axis=1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--perturbed', type=Path, required=True)
    p.add_argument('--semantic-evaluation', type=Path, required=True)
    p.add_argument('--batch-summary', type=Path, required=True)
    p.add_argument('--map-dir', type=Path, required=True)
    p.add_argument('--job-id', default='loc4_rec67_track290__steer_pos50')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--zh-font', type=Path, default=DEFAULT_ZH_FONT)
    p.add_argument('--en-font', type=Path, default=DEFAULT_EN_FONT)
    a = p.parse_args()
    fonts = configure_fonts(a.zh_font, a.en_font)
    with np.load(a.baseline) as z:
        base = z['position_m'].copy()
        reference = z['reference_position_m'].copy()
        base_collision = bool(z['collision'].any())
    with np.load(a.perturbed) as z:
        perturb = z['position_m'].copy()
        active = z['perturbation_active'].copy()
        perturb_collision = bool(z['collision'].any())
        perturb_reference = z['reference_position_m'].copy()
    if not np.array_equal(reference, perturb_reference):
        raise ValueError('matched rollouts must use an identical exiD reference')
    n = min(len(base), len(perturb), len(reference))
    base, perturb, reference, active = base[:n], perturb[:n], reference[:n], active[:n]
    semantic = json.loads(a.semantic_evaluation.read_text())
    record = next(r for r in semantic['records'] if r['job_id'] == a.job_id)
    batch = json.loads(a.batch_summary.read_text())
    row = next(r for r in batch['rows'] if r['job']['job_id'] == a.job_id)
    success = int(record['confirmed_success_step'])
    collision = int(record['first_terminal_step'])
    if not (0 <= success < collision < n):
        raise ValueError('expected a matched post-success collision within the window')
    start, end = np.flatnonzero(active)[[0, -1]]
    offset = row['summary']['reference_coordinate_offset_m']
    road_lines = roads(a.map_dir / f"exid_loc{row['job']['location_id']}_orig.net.xml", offset)
    b_lat, p_lat = lateral(base, reference), lateral(perturb, reference)
    colors = {'ref': '#333333', 'base': '#009E73', 'perturb': '#D55E00', 'completion': '#0072B2'}
    a.output_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for lang in ('zh', 'en'):
        zh = lang == 'zh'
        fig, (map_ax, err_ax) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={'width_ratios': [1, 1.1]})
        for line in road_lines:
            map_ax.plot(line[:, 0], line[:, 1], color='#cbd3db', linewidth=.55, zorder=0)
        map_ax.plot(reference[:, 0], reference[:, 1], '--', color=colors['ref'], lw=1.4)
        map_ax.plot(base[:, 0], base[:, 1], color=colors['base'], lw=1.8)
        map_ax.plot(perturb[:, 0], perturb[:, 1], color=colors['perturb'], lw=2)
        map_ax.scatter(*perturb[success], marker='o', s=60, color=colors['completion'], edgecolor='black', lw=.5, zorder=4)
        map_ax.scatter(*perturb[collision], marker='X', s=85, color=colors['perturb'], edgecolor='black', lw=.5, zorder=4)
        bounds = np.vstack((reference, base, perturb))
        map_ax.set_xlim(bounds[:, 0].min()-10, bounds[:, 0].max()+10)
        map_ax.set_ylim(bounds[:, 1].min()-10, bounds[:, 1].max()+10)
        map_ax.set_aspect('equal', adjustable='box')
        map_ax.set_xlabel('x (m)')
        map_ax.set_ylabel('y (m)')
        map_ax.set_title('同一起点下的俯视轨迹' if zh else 'Top-down tracks from the same initial state')

        t = np.arange(n) * .04
        err_ax.axvspan(start*.04, (end+1)*.04, color=colors['perturb'], alpha=.12)
        err_ax.plot(t, b_lat, color=colors['base'], lw=1.5)
        err_ax.plot(t, p_lat, color=colors['perturb'], lw=1.8)
        err_ax.axvline(success*.04, color=colors['completion'], linestyle='--', lw=1.2)
        err_ax.axvline(collision*.04, color=colors['perturb'], linestyle=':', lw=1.2)
        err_ax.set_xlabel('仿真时间 (s)' if zh else 'Simulation time (s)')
        err_ax.set_ylabel('相对原轨迹的有符号侧向误差 (m)' if zh else 'Signed lateral error vs recorded track (m)')
        err_ax.set_title('扰动引起的侧向偏移' if zh else 'Lateral deviation caused by steering perturbation')
        err_ax.grid(alpha=.25)
        handles = [Line2D([], [], color=colors['ref'], ls='--', lw=1.4),
                   Line2D([], [], color=colors['base'], lw=1.8),
                   Line2D([], [], color=colors['perturb'], lw=2),
                   Line2D([], [], color=colors['perturb'], lw=7, alpha=.25),
                   Line2D([], [], marker='o', color='none', markerfacecolor=colors['completion'], markeredgecolor='black'),
                   Line2D([], [], marker='X', color='none', markerfacecolor=colors['perturb'], markeredgecolor='black')]
        labels = (['exiD 原始轨迹', '无扰动 PID', '转向扰动 PID', '扰动时段', '确认汇入', '后续碰撞'] if zh else
                  ['Recorded exiD track', 'Undisturbed PID', 'Perturbed PID', 'Perturbation window', 'Confirmed merge', 'Later collision'])
        fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(.5, .005), fontsize=9, frameon=True)
        fig.suptitle('同轨迹配对控制实验：loc4 rec67 track290' if zh else
                     'Matched control experiment: loc4 rec67 track290', fontsize=13)
        fig.tight_layout(rect=(0, .16, 1, .92))
        name = f'pid_deviation_audit_{lang}.png'
        fig.savefig(a.output_dir / name, dpi=300)
        plt.close(fig)
        files.append(name)
    report = {'job_id': a.job_id, 'source_baseline': str(a.baseline), 'source_perturbed': str(a.perturbed),
              'source_semantic_evaluation': str(a.semantic_evaluation), 'source_batch': str(a.batch_summary),
              'map_version': 'exid_loc4_orig.net.xml', 'fonts': fonts,
              'baseline_collision': base_collision, 'perturbed_collision': perturb_collision,
              'perturbation_steps': [int(start), int(end)], 'confirmed_merge_step': success,
              'collision_step': collision,
              'baseline_mean_abs_lateral_m': float(np.mean(abs(b_lat))),
              'baseline_max_abs_lateral_m': float(max(abs(b_lat))),
              'perturbed_mean_abs_lateral_m': float(np.mean(abs(p_lat))),
              'perturbed_max_abs_lateral_m': float(max(abs(p_lat))),
              'perturbed_abs_lateral_at_completion_m': float(abs(p_lat[success])),
              'perturbed_abs_lateral_at_collision_m': float(abs(p_lat[collision])),
              'figures': files, 'selection': 'matched single-sample control audit; not a population estimate'}
    (a.output_dir / 'pid_deviation_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
