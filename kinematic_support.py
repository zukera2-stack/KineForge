"""Prescribed kinematic point supports with an optional external world translation.

Part of the existing solve objective, not a force solver or a contact detector.
Coordinates share the rig's axes; external translation does not rotate the rig.
"""
import numpy as np
import torch


def _vector(x, label):
    a = np.asarray(x, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError('invalid ' + label)
    return a


def prepare(clip, body):
    hints = clip.get('solverHints', {})
    if 'kinematicContacts' not in hints:
        if 'kinematicContactOptions' in hints:
            raise ValueError('kinematicContactOptions require kinematicContacts')
        return None
    raw = hints['kinematicContacts']
    if not isinstance(raw, list) or not raw:
        raise ValueError('kinematicContacts must be a nonempty list')
    t = clip['timeline']
    start, end = t['start'], t['end']
    names = clip['rig']['bones']
    if clip['rig'] != body['rig'] or type(start) != int or type(end) != int or end <= start:
        raise ValueError('invalid kinematic contact rig or timeline')
    cfg = hints.get('kinematicContactOptions', {})
    if not isinstance(cfg, dict):
        raise ValueError('invalid kinematicContactOptions')
    permitted = {'worldTranslationM','anchorToleranceM','slipToleranceMps','anchorWeight','slipWeightS2'}
    if set(cfg)-permitted:
        raise ValueError('unknown kinematic contact option')
    F = end-start+1
    travel = np.asarray(cfg.get('worldTranslationM', np.zeros((F,3))), dtype=float)
    if travel.shape != (F,3) or not np.isfinite(travel).all():
        raise ValueError('worldTranslationM must contain one finite XYZ vector per frame')
    if np.any(travel != 0) and ('physical' in body or 'physicalContacts' in hints):
        raise ValueError('external worldTranslationM is kinematic-only; physical solves require world-space root keys')
    def positive(k, default):
        v = float(cfg.get(k, default))
        if not np.isfinite(v) or v <= 0:
            raise ValueError('invalid '+k)
        return v
    items = []
    ids = set()
    for c in raw:
        if not isinstance(c, dict) or not isinstance(c.get('id'), str) or not c['id'] or c['id'] in ids:
            raise ValueError('unique kinematic contact id required')
        ids.add(c['id'])
        if c.get('bone') not in names:
            raise ValueError('unknown kinematic contact bone')
        lo, hi = c.get('start'), c.get('end')
        if type(lo) != int or type(hi) != int or not start <= lo <= hi <= end:
            raise ValueError('invalid kinematic contact range')
        items.append(dict(id=c['id'], j=names.index(c['bone']), lo=lo-start,
                          hi=hi-start, local=_vector(c.get('localPointM'),'localPointM'),
                          anchor=_vector(c.get('anchorM'),'anchorM')))
    return dict(items=items, travel=travel, start=start,
                anchor_tol=positive('anchorToleranceM', .005),
                slip_tol=positive('slipToleranceMps', .1),
                anchor_weight=positive('anchorWeight', 10.),
                slip_weight=positive('slipWeightS2', .01))


def gaps(G, P, fps, schedule):
    """Differentiable world point anchor errors and within-stance velocities."""
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('invalid fps')
    if len(P) != len(schedule['travel']) or G.shape != (*P.shape[:-1],3,3):
        raise ValueError('kinematic contact trajectory shape mismatch')
    T = lambda x: torch.as_tensor(x, dtype=P.dtype, device=P.device)
    travel = T(schedule['travel'])
    result = []
    for c in schedule['items']:
        a,b,j = c['lo'],c['hi']+1,c['j']
        point = P[a:b,j]+(G[a:b,j]@T(c['local'])[:,None]).squeeze(-1)+travel[a:b]
        delta = point-T(c['anchor'])
        v = torch.diff(delta,dim=0)*fps
        result.append((delta,v))
    return result


def cost(G,P,fps,schedule):
    g = gaps(G,P,fps,schedule)
    d = torch.cat([x for x,v in g])
    v = torch.cat([v for x,v in g])
    return (schedule['anchor_weight']*d.square().sum(-1).mean() +
            schedule['slip_weight']*(v.square().sum(-1).mean() if v.numel() else P.sum()*0))


def report(G,P,fps,schedule):
    with torch.no_grad():
        G=torch.as_tensor(G,dtype=torch.float64)
        P=torch.as_tensor(P,dtype=torch.float64)
        if not torch.isfinite(G).all() or not torch.isfinite(P).all():
            raise ValueError('nonfinite kinematic trajectory')
        g=gaps(G,P,fps,schedule)
        rows=[]
        for item,(d,v) in zip(schedule['items'],g):
            rows.append(dict(id=item['id'],start=schedule['start']+item['lo'],
                             end=schedule['start']+item['hi'],
                             anchor_gap_max_m=float(torch.linalg.vector_norm(d,dim=-1).max()),
                             slip_max_mps=float(torch.linalg.vector_norm(v,dim=-1).max()) if len(v) else None,
                             slip_intervals=len(v)))
        d=torch.cat([x for x,v in g])
        v=torch.cat([v for x,v in g])
        peak=float(torch.linalg.vector_norm(d,dim=-1).max())
        vmax=float(torch.linalg.vector_norm(v,dim=-1).max()) if len(v) else None
        vrms=float(v.square().sum(-1).mean().sqrt()) if len(v) else None
    flags=[]
    if peak>schedule['anchor_tol']:
        flags.append('KINEMATIC_CONTACT_ANCHOR_DRIFT')
    if vmax is not None and vmax>schedule['slip_tol']:
        flags.append('KINEMATIC_CONTACT_SLIP')
    return dict(status='REVIEW_REQUIRED' if flags else 'SAMPLED_KINEMATIC_SUPPORT',
                flags=flags,anchor_gap_max_m=peak,slip_max_mps=vmax,slip_rms_mps=vrms,
                anchor_tolerance_m=schedule['anchor_tol'],slip_tolerance_mps=schedule['slip_tol'],
                contacts=rows,limitations=['Prescribed sampled point anchors only; no force, friction, contact discovery or continuous collision certificate.',
                                          'Slip is full three-dimensional point velocity between consecutive active samples. External translation is fixed, not solved.'])
