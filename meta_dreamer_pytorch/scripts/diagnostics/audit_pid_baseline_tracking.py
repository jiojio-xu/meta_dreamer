#!/usr/bin/env python3
"""Audit undisturbed PID tracking against the matched recorded exiD tracks."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

FIGURES = Path(__file__).resolve().parents[1] / 'figures'
sys.path.insert(0, str(FIGURES))
from scientific_fonts import configure_fonts, DEFAULT_ZH_FONT, DEFAULT_EN_FONT  # noqa: E402


def errors(position: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if position.shape != reference.shape or position.ndim != 2 or position.shape[1] != 2:
        raise ValueError('matched position arrays must both have shape [T, 2]')
    tangent = np.gradient(reference.astype(float), axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    delta = position - reference
    lateral = np.sum(delta * np.stack((-tangent[:, 1], tangent[:, 0]), axis=1), axis=1)
    longitudinal = np.sum(delta * tangent, axis=1)
    return lateral, longitudinal


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-summary', type=Path, required=True)
    ap.add_argument('--rollout-dir', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--zh-font', type=Path, default=DEFAULT_ZH_FONT)
    ap.add_argument('--en-font', type=Path, default=DEFAULT_EN_FONT)
    args = ap.parse_args()
    fonts = configure_fonts(args.zh_font, args.en_font)
    batch = json.loads(args.batch_summary.read_text())
    records: list[dict] = []
    for row in batch['rows']:
        if row['status'] != 'completed':
            raise ValueError(f"unfinished baseline sample: {row['item']['sample_id']}")
        item = row['item']
        if row['summary'].get('collision') or row['summary'].get('out_of_road'):
            raise ValueError(f"unsafe undisturbed baseline: {item['sample_id']}")
        path = args.rollout_dir / f"{item['sample_id']}_pid_rollout.npz"
        with np.load(path, allow_pickle=False) as z:
            lateral, longitudinal = errors(z['position_m'], z['reference_position_m'])
            collision = bool(z['collision'].any())
            offroad = bool(z['out_of_road'].any())
            n = len(z['step'])
        if collision or offroad:
            raise ValueError(f"rollout disagrees with summary: {item['sample_id']}")
        records.append({'sample_id': item['sample_id'], 'location_id': item['location_id'],
                        'recording_id': item['recording_id'], 'split': item['split'], 'frames': n,
                        'mean_abs_lateral_m': float(np.mean(abs(lateral))),
                        'p95_abs_lateral_m': float(np.quantile(abs(lateral), .95)),
                        'max_abs_lateral_m': float(max(abs(lateral))),
                        'mean_abs_longitudinal_m': float(np.mean(abs(longitudinal))),
                        'p95_abs_longitudinal_m': float(np.quantile(abs(longitudinal), .95)),
                        'collision': collision, 'out_of_road': offroad})
    groups: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        groups[int(r['location_id'])].append(r)
    locations = sorted(groups)
    summary = {}
    for loc in locations:
        rows = groups[loc]
        summary[f'loc{loc}'] = {'n': len(rows),
            'max_frame_lateral_m': max(r['max_abs_lateral_m'] for r in rows),
            'median_sample_mean_abs_lateral_m': float(np.median([r['mean_abs_lateral_m'] for r in rows])),
            'median_sample_mean_abs_longitudinal_m': float(np.median([r['mean_abs_longitudinal_m'] for r in rows])),
            'collisions': sum(r['collision'] for r in rows), 'out_of_road': sum(r['out_of_road'] for r in rows)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    for lang in ('zh', 'en'):
        zh = lang == 'zh'
        fig, (ax_lat, ax_long) = plt.subplots(1, 2, figsize=(10, 4.7))
        for ax, metric, color in ((ax_lat, 'max_abs_lateral_m', '#0072B2'),
                                  (ax_long, 'mean_abs_longitudinal_m', '#D55E00')):
            for i, loc in enumerate(locations):
                vals = [r[metric] for r in groups[loc]]
                ax.scatter([i] * len(vals), vals, marker='o', s=20, color=color, alpha=.55)
                ax.scatter(i, np.median(vals), marker='D', s=42, color='black', zorder=3)
            ax.set_xticks(range(len(locations)), [f'loc{loc}' for loc in locations])
            ax.grid(axis='y', alpha=.25)
            ax.set_axisbelow(True)
            ax.set_ylabel(('单轨迹最大绝对侧向误差 (m)' if zh else 'Maximum absolute lateral error per track (m)') if metric == 'max_abs_lateral_m'
                          else ('单轨迹平均绝对纵向误差 (m)' if zh else 'Mean absolute longitudinal error per track (m)'))
        ax_lat.set_title('侧向轨迹跟踪' if zh else 'Lateral tracking')
        ax_long.set_title('时间同步纵向误差' if zh else 'Time-aligned longitudinal error')
        fig.suptitle(f'无扰动 PID 与 exiD 轨迹配对审核（n={len(records)}）' if zh else
                     f'Undisturbed PID vs recorded exiD tracks (n={len(records)})', fontsize=13)
        legend = [Line2D([], [], marker='o', linestyle='none', markerfacecolor='#0072B2',
                         markeredgecolor='#0072B2', alpha=.7),
                  Line2D([], [], marker='D', linestyle='none', markerfacecolor='black',
                         markeredgecolor='black')]
        fig.legend(legend,
                   ['单条轨迹' if zh else 'Individual track', '地点中位数' if zh else 'Location median'],
                   loc='lower center', ncol=2, bbox_to_anchor=(.5, .03), frameon=True)
        fig.text(.5, .12, '全部回放无碰撞、无离路' if zh else
                 'All rollouts collision-free and on road', ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .17, 1, .92))
        name = f'pid_baseline_tracking_{lang}.png'
        fig.savefig(args.output_dir / name, dpi=300)
        plt.close(fig)
        figures.append(name)
    report = {'schema_version': 1, 'kind': 'undisturbed_pid_tracking_audit',
              'source_batch': str(args.batch_summary), 'source_rollout_dir': str(args.rollout_dir),
              'selection': 'all completed samples in existing v2 progress015 baseline batch; not v8 selected seeds',
              'fonts': fonts, 'n': len(records), 'by_location': summary,
              'figures': figures, 'records': records}
    (args.output_dir / 'pid_baseline_tracking_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'n': len(records), 'by_location': summary, 'figures': figures}, ensure_ascii=False))


if __name__ == '__main__':
    main()
