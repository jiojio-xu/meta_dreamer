#!/usr/bin/env python3
"""Bilingual collision-review sheets for synchronized simulator safety traces."""
import argparse
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Patch
import numpy as np

from scientific_fonts import configure_fonts, DEFAULT_ZH_FONT, DEFAULT_EN_FONT


def roads(path, runtime):
    root = ET.parse(path).getroot()
    x0, y0, x1, y1 = map(float, root.find('location').get('convBoundary').split(','))
    offset = np.asarray([-(x0+x1)/2, -(y0+y1)/2]) + runtime
    lines = []
    for lane in root.iter('lane'):
        shape = lane.get('shape')
        if shape:
            line = np.asarray([[float(v) for v in point.split(',')[:2]] for point in shape.split()])
            if len(line) > 1:
                lines.append(line + offset)
    return lines


def footprint(center, length, width, heading):
    corners = np.asarray([[length/2, width/2], [length/2, -width/2], [-length/2, -width/2], [-length/2, width/2]])
    rotation = np.asarray([[np.cos(heading), -np.sin(heading)], [np.sin(heading), np.cos(heading)]])
    return corners @ rotation.T + np.asarray(center)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-summary', type=Path, required=True)
    ap.add_argument('--rollout-dir', type=Path, required=True)
    ap.add_argument('--map-dir', type=Path, required=True)
    ap.add_argument('--ttc-sidecar-dir', type=Path)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--zh-font', type=Path, default=DEFAULT_ZH_FONT)
    ap.add_argument('--en-font', type=Path, default=DEFAULT_EN_FONT)
    args = ap.parse_args()
    font_names = configure_fonts(args.zh_font, args.en_font)
    batch = json.loads(args.batch_summary.read_text())
    selected = [r for r in batch['rows'] if r['status'] in ('completed', 'resumed') and r['summary']['collision']]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {'schema_version': 1, 'source_batch': str(args.batch_summary), 'map_dir': str(args.map_dir),
                'source_script': str(Path(__file__).resolve()), 'map_version': 'exid_loc*_orig.net.xml',
                'label_schema': 'MetaDrive collision event + live TTC and physics contacts; no merge completion labels',
                'selection': 'all collision rollouts; exact-step Bullet callback or state-check contactTest object where available, otherwise nearest visible candidate',
                'included_by_location': dict(Counter(str(r['job']['location_id']) for r in selected)),
                'excluded_noncollision': sum(not r['summary']['collision'] for r in batch['rows'] if r['status'] in ('completed','resumed')),
                'failed_jobs': sum(r['status'] not in ('completed','resumed') for r in batch['rows']),
                'ttc_contract': '1D current lateral-overlap / 2D constant-velocity fixed-heading, both 10 s horizon; missing is not zero',
                'frame_alignment': 'raw_frame is reference frame; sampled replay traffic at loc0/2/4/5/6 corresponds to raw_frame+1',
                'figure_schema': 'live_collision_audit_v2_contact', 'fonts': font_names,
                'jobs': [r['job']['job_id'] for r in selected],
                'unresolved_review_ids': [r['job']['job_id'] for r in selected], 'figures': []}
    for start in range(0, len(selected), 3):
        group = selected[start:start+3]
        for lang in ('zh', 'en'):
            zh = lang == 'zh'
            fig, axes = plt.subplots(len(group), 2, figsize=(12, max(7, 3.5*len(group))), squeeze=False,
                                     gridspec_kw={'width_ratios': [1.15, 1]})
            for row_index, record in enumerate(group):
                job, summary = record['job'], record['summary']
                f = args.rollout_dir / job['job_id'] / f"{job['sample_id']}_pid_rollout.npz"
                with np.load(f, allow_pickle=False) as z:
                    if args.ttc_sidecar_dir:
                        with np.load(args.ttc_sidecar_dir / f"{job['job_id']}.npz", allow_pickle=False) as revised:
                            if not np.array_equal(z['step'], revised['step']): raise ValueError('TTC step misalignment')
                            t2 = revised['swept_ttc'].copy()
                    else: t2 = z['safety_swept_ttc']
                    position = z['position_m']; near = z['safety_nearby']; t1 = z['safety_min_ttc']
                    ego_dimensions = z['safety_ego_dimensions']
                    frames = z['raw_frame']; collision = np.flatnonzero(z['collision'])
                end = int(collision[0]); begin = max(0, end-75)
                candidates = near[end][np.isfinite(near[end, :, 0])]
                nearest = None
                contacts = [c for c in (summary.get('contact_events') or [])
                            if c.get('step') == end and c.get('node_type') == 'VEHICLE' and c.get('scenario_id') is not None]
                actual_ids = sorted({int(c['scenario_id']) for c in contacts})
                confirmed = bool(actual_ids) and summary.get('collision_flags_last_step', {}).get('crash_vehicle', False)
                if confirmed:
                    nearest = actual_ids[0]
                elif len(candidates):
                    nearest = int(candidates[np.argmin(np.linalg.norm(candidates[:, 1:3] - position[end], axis=1)), 0])
                neighbour_points = []
                if nearest is not None:
                    for frame in near[begin:end+1]:
                        hits = frame[np.isfinite(frame[:, 0]) & (frame[:, 0] == nearest)]
                        if len(hits): neighbour_points.append(hits[0, 1:3])
                ax, tx = axes[row_index]
                for line in roads(args.map_dir / f"exid_loc{job['location_id']}_orig.net.xml", np.asarray(summary['reference_coordinate_offset_m'])):
                    ax.plot(line[:, 0], line[:, 1], color='#c9d0d7', lw=.65, zorder=0)
                xy = position[begin:end+1]
                ax.plot(xy[:, 0], xy[:, 1], color='#0072B2', lw=1.6)
                if len(xy) > 8:
                    midpoint = len(xy) // 2
                    ax.annotate('', xy=xy[midpoint+3], xytext=xy[midpoint-3],
                                arrowprops={'arrowstyle':'->', 'color':'#0072B2', 'lw':1.2})
                ego_at_contact = next((c.get('ego_position_m') for c in contacts if c.get('ego_position_m') is not None), None) if confirmed else None
                ax.scatter(*(ego_at_contact if ego_at_contact is not None else position[end]), marker='X', s=55, color='#D55E00', edgecolor='black', linewidth=.4, zorder=4)
                if neighbour_points:
                    nxy = np.asarray(neighbour_points)
                    ax.plot(nxy[:, 0], nxy[:, 1], '--', color='#CC79A7', lw=1.5)
                    ax.scatter(*nxy[-1], marker='s', s=30, color='#CC79A7', edgecolor='black', linewidth=.3)
                else: nxy = np.empty((0, 2))
                if confirmed:
                    contact_points = np.asarray([c['other_position_m'] for c in contacts if c.get('other_position_m') is not None])
                    if len(contact_points):
                        ax.scatter(contact_points[:, 0], contact_points[:, 1], marker='D', s=30, facecolors='none', edgecolors='#7B3294', linewidth=1, zorder=5)
                    c = contacts[0]
                    if c.get('ego_position_m') is not None and c.get('ego_heading_rad') is not None:
                        ax.add_patch(Polygon(footprint(c['ego_position_m'], *ego_dimensions[end], c['ego_heading_rad']), closed=True,
                                             edgecolor='#0072B2', facecolor='#0072B2', alpha=.2, linewidth=.8, zorder=2))
                    if c.get('other_position_m') is not None and c.get('other_dimensions_m') is not None and c.get('other_heading_rad') is not None:
                        ax.add_patch(Polygon(footprint(c['other_position_m'], *c['other_dimensions_m'], c['other_heading_rad']), closed=True,
                                             edgecolor='#CC79A7', facecolor='#CC79A7', alpha=.25, linewidth=.8, zorder=2))
                all_xy = np.vstack([xy, nxy])
                ax.set_xlim(all_xy[:,0].min()-8, all_xy[:,0].max()+8)
                ax.set_ylim(all_xy[:,1].min()-8, all_xy[:,1].max()+8)
                ax.set_aspect('equal', adjustable='box')
                partner_text = ((' | confirmed ' if not zh else ' | 已确认 ') + ','.join(map(str, actual_ids))) if confirmed else ((' | candidate ' if not zh else ' | 候选 ') + str(nearest) if nearest is not None else ' | unavailable')
                ax.set_title(job['job_id'] + partner_text, fontsize=8)
                ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
                times = (np.arange(begin, end+1)-end)/25
                tx.plot(times, t1[begin:end+1], color='#0072B2', label='1D TTC', lw=1.2)
                tx.plot(times, t2[begin:end+1], color='#D55E00', linestyle='--', label='2D TTC', lw=1.2)
                tx.axhline(1.5, color='#999999', linestyle=':', lw=1)
                tx.set_xlim(times[0], 0); tx.set_ylim(0, 10.5)
                tx.set_xlabel('距碰撞时间 (s)' if zh else 'Time to collision event (s)')
                tx.set_ylabel('TTC (s)'); tx.grid(alpha=.2); tx.legend(loc='upper right', fontsize=8)
                tx.set_title(('碰撞时参考帧 ' if zh else 'Reference frame at collision ') + str(int(frames[end])), fontsize=9)
            legend = [Line2D([0],[0],color='#c9d0d7',lw=1,label='道路中心线' if zh else 'Road lane centerline'),
                      Line2D([0],[0],color='#0072B2',lw=2,label='受扰自车轨迹' if zh else 'Perturbed ego trajectory'),
                      Line2D([0],[0],color='#CC79A7',ls='--',marker='s',lw=1.5,label='碰撞对象轨迹（未确认时为候选）' if zh else 'Contact vehicle trajectory (candidate if unconfirmed)'),
                      Line2D([0],[0],color='#7B3294',marker='D',markerfacecolor='none',ls='',label='物理接触检测的对象位置' if zh else 'Physics contact-object position'),
                      Patch(facecolor='#999999',alpha=.25,label='按车辆尺寸绘制的示意轮廓' if zh else 'Approximate vehicle footprints'),
                      Line2D([0],[0],color='#D55E00',marker='X',ls='',label='碰撞时自车中心' if zh else 'Ego center at collision')]
            fig.legend(handles=legend, loc='lower center', ncol=2, fontsize=9, frameon=True)
            caption_y = .15 if len(group) == 1 else .105
            fig.text(.5, caption_y, ('TTC 为周车的步后最小值，不一定来自碰撞车；菱形和叉号为接触时两车中心。空白表示无定义。' if zh else
                               'TTC is the post-step minimum, not necessarily for the collision vehicle; symbols mark contact-time centers. Gaps are undefined.'),
                     ha='center', fontsize=9)
            fig.suptitle((f'反事实碰撞审核（{start+1}–{start+len(group)} / {len(selected)}；碰撞前 3 s）' if zh else
                          f'Counterfactual collision audit ({start+1}–{start+len(group)} / {len(selected)}; last 3 s)'), fontsize=13)
            fig.tight_layout(rect=(0,.21 if len(group) == 1 else .14,1,.95))
            path = args.output_dir / f'collision_audit_{start//3+1:02d}_{lang}.png'
            fig.savefig(path, dpi=200, bbox_inches='tight'); plt.close(fig)
            manifest['figures'].append(path.name)
    (args.output_dir / 'figure_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'collisions':len(selected),'figures':len(manifest['figures'])}))


if __name__ == '__main__':
    main()
