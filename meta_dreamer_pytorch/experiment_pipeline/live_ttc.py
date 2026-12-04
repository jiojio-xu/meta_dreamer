"""Instantaneous 1-D following TTC and 2-D fixed-velocity collision TTC.

The 1-D metric requires same direction and current lateral overlap; the 2-D
rectangle calculation assumes fixed headings and constant velocities. Missing
TTC is NaN, never evidence that a situation is safe.
"""
import math
import numpy as np


def swept_ttc(ego, other, cap=10.0):
    """First rectangle overlap under constant velocity and fixed headings.

    NaN means no intersection within ``cap``; it is not a safety guarantee.
    """
    he, ho = float(ego['heading']), float(other['heading'])
    fe = np.array([math.cos(he), math.sin(he)])
    fo = np.array([math.cos(ho), math.sin(ho)])
    se, so = np.array([-fe[1], fe[0]]), np.array([-fo[1], fo[0]])
    d = np.asarray(other['position']) - np.asarray(ego['position'])
    v = np.asarray(other['velocity']) - np.asarray(ego['velocity'])
    entry, exit_time = 0.0, float(cap)
    for axis in (fe, se, fo, so):
        extent = (ego['length'] * abs(fe @ axis) + ego['width'] * abs(se @ axis)
                  + other['length'] * abs(fo @ axis) + other['width'] * abs(so @ axis)) / 2.0
        distance, speed = float(d @ axis), float(v @ axis)
        if abs(speed) < 1e-6:
            if abs(distance) > extent:
                return float('nan')
            continue
        a, b = (-extent - distance) / speed, (extent - distance) / speed
        entry, exit_time = max(entry, min(a, b)), min(exit_time, max(a, b))
        if entry > exit_time:
            return float('nan')
    return float(entry) if entry <= cap and exit_time >= 0 else float('nan')


def nearest_conflicts(ego, vehicles, cap=10.0, margin=0.5, front_range=60.0, rear_range=40.0):
    heading = float(ego['heading'])
    forward = np.array([math.cos(heading), math.sin(heading)])
    lateral_axis = np.array([-forward[1], forward[0]])
    result = {'front': None, 'rear': None, 'min_ttc': float('nan'), 'min_ttc_id': -1,
              'swept_ttc': float('nan'), 'swept_id': -1, 'overlap': False}
    for other in vehicles:
        dtheta = float(other['heading']) - heading
        delta = np.asarray(other['position']) - np.asarray(ego['position'])
        along, side = float(delta @ forward), float(delta @ lateral_axis)
        if along > front_range or along < -rear_range:
            continue
        if abs(side) <= 15.0:
            collision_time = swept_ttc(ego, other, cap=cap)
            if math.isfinite(collision_time) and (not math.isfinite(result['swept_ttc']) or collision_time < result['swept_ttc']):
                result['swept_ttc'], result['swept_id'] = collision_time, int(other['id'])
        # One-dimensional following TTC only applies to same-direction
        # traffic. The two-dimensional check above also detects wrong-way
        # encounters and crossing vehicles.
        if math.cos(dtheta) < 0.5:
            continue
        # Project the rotated neighbour's rectangle onto ego axes.
        half_long = (ego['length'] + abs(math.cos(dtheta)) * other['length'] + abs(math.sin(dtheta)) * other['width']) / 2
        half_lat = (ego['width'] + abs(math.cos(dtheta)) * other['width'] + abs(math.sin(dtheta)) * other['length']) / 2
        if abs(side) > half_lat + margin:
            continue
        gap = abs(along) - half_long
        relative_velocity = float((np.asarray(ego['velocity']) - np.asarray(other['velocity'])) @ forward)
        closing = relative_velocity if along >= 0 else -relative_velocity
        overlap = gap <= 0
        ttc = 0.0 if overlap else min(gap / closing, cap) if closing > 1e-3 else float('nan')
        entry = {'id': int(other['id']), 'gap': float(gap), 'lateral': side, 'closing_speed': closing,
                 'ttc': ttc, 'overlap': overlap}
        key = 'front' if along >= 0 else 'rear'
        if result[key] is None or gap < result[key]['gap']:
            result[key] = entry
        if math.isfinite(ttc) and (not math.isfinite(result['min_ttc']) or ttc < result['min_ttc']):
            result['min_ttc'], result['min_ttc_id'] = ttc, int(other['id'])
        result['overlap'] |= overlap
    return result
