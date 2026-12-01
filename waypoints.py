"""Opt-in continuous rotational seed and explicit sampled waypoint-speed gates.

This is kinematic trajectory construction, not a forward-dynamics solution.
The caller retains all existing rig, contact, and collision checks.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation as R, RotationSpline


def prepare(d, ids):
    hints = d.get('solverHints', {})
    if 'waypointOptions' not in hints:
        return None
    opt = hints['waypointOptions']
    if not isinstance(opt, dict) or set(opt) - {'passThrough', 'stops', 'weight'}:
        raise ValueError('bad waypointOptions')
    weight = opt.get('weight', 1.)
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
        raise ValueError('invalid waypoint weight')
    start = d['timeline']['start']
    interior = set(int(i) for i in ids[1:-1])
    names = d['rig']['bones']
    seen, entries = set(), []
    for kind, field in [('passThrough', 'minSpeedMps'), ('stops', 'maxSpeedMps')]:
        rows = opt.get(kind, [])
        if not isinstance(rows, list):
            raise ValueError('waypoint entries must be arrays')
        for row in rows:
            if not isinstance(row, dict) or set(row) != {'frame', 'bone', field}:
                raise ValueError('bad waypoint entry')
            frame, bone, speed = row['frame'], row['bone'], row[field]
            if (type(frame) is not int or frame-start not in interior or bone not in names
                    or type(speed) not in (int, float) or not math.isfinite(speed)
                    or speed < 0 or (kind == 'passThrough' and speed == 0)):
                raise ValueError('invalid interior waypoint')
            k = (frame-start, names.index(bone))
            if k in seen:
                raise ValueError('duplicate or conflicting waypoint')
            seen.add(k)
            entries.append((k[0], k[1], kind, float(speed), frame, bone))
    return {'entries': entries, 'weight': float(weight)}


def rotation_seed(t, ids, K):
    """One SO(3) spline per local joint, across the complete clip."""
    return np.stack([RotationSpline(t[ids], R.from_matrix(K[:, j]))(t).as_matrix()
                     for j in range(K.shape[1])], axis=1)


def _speeds(P, i, j, fps):
    before = (P[i, j] - P[i-1, j])*fps
    after = (P[i+1, j] - P[i, j])*fps
    return before, after, (before+after)*.5


def report(P, fps, spec):
    rows, flags = [], []
    for i, j, kind, bound, frame, bone in spec['entries']:
        vectors = _speeds(P, i, j, fps)
        speeds = [float(np.linalg.norm(v)) for v in vectors]
        if kind == 'passThrough':
            measured = min(speeds)
            passed = measured >= bound-1e-8
        else:
            measured = max(speeds)
            passed = measured <= bound+1e-8
        rows.append(dict(frame=frame, bone=bone, kind=kind, bound_mps=bound,
                         before_mps=speeds[0], after_mps=speeds[1],
                         centered_mps=speeds[2], measured_mps=measured,
                         velocity_change_mps=float(np.linalg.norm(vectors[1]-vectors[0])),
                         passed=bool(passed)))
        if not passed:
            flags.append('WAYPOINT_SPEED_LIMIT')
    return {'flags': sorted(set(flags)), 'entries': rows,
            'scope': 'sampled one-sided and centered translational velocities; not continuous or physical proof'}


def cost(P, fps, spec):
    """Differentiable sampled speed penalty in m^2 per sample squared."""
    import torch
    terms = []
    for i, j, kind, bound, _, _ in spec['entries']:
        speeds = torch.stack([torch.linalg.vector_norm(v) for v in _speeds(P, i, j, fps)])
        violation = torch.relu(bound-speeds) if kind == 'passThrough' else torch.relu(speeds-bound)
        terms.append(violation.square().mean()/fps**2)
    return spec['weight']*torch.stack(terms).mean() if terms else P.sum()*0
