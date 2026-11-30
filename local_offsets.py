"""Immutable sampled parent-local translations for kinematic clips.

No extra optimizer degrees of freedom. Root translation remains in world/model keys.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

def prepare(clip, body, F, n):
    hints=clip.get('solverHints',{})
    if 'localOffsetsM' in body or 'localOffsetOptions' in body:
        raise ValueError('prescribed local offsets belong to the clip, not the body')
    if 'localOffsetsM' not in clip:
        if 'localOffsetOptions' in hints:
            raise ValueError('localOffsetOptions require prescribed local offsets')
        return None
    if 'physical' in body or 'physicalContacts' in hints:
        raise ValueError('prescribed local offsets are kinematic only; physical model requires explicit conversion')
    if 'collisionModel' in body:
        raise ValueError('prescribed local offsets do not support continuous collisionModel bounds yet')
    a=np.asarray(clip['localOffsetsM'],dtype=float)
    if a.shape!=(F,n,3) or not np.isfinite(a).all() or np.any(a[:,0]!=0) or np.any(np.linalg.norm(a[:,1:],axis=-1)<=1e-9):
        raise ValueError('invalid prescribed local offsets: expected finite F x N x 3, zero root, nonzero child offsets')
    cfg=hints.get('localOffsetOptions',{})
    if not isinstance(cfg,dict) or set(cfg)-{'maxReferenceRotationDeg'}:
        raise ValueError('invalid localOffsetOptions')
    cap=cfg.get('maxReferenceRotationDeg')
    if cap is not None:
        if isinstance(cap,bool) or not isinstance(cap,(int,float)) or not np.isfinite(cap) or not 0<cap<=180:
            raise ValueError('invalid maxReferenceRotationDeg')
        cap=float(cap)
    # Copy to avoid mutation through an ndarray input and guard against accidental writes.
    a=a.copy();a.setflags(write=False)
    return dict(offsets=a,rotation_cap=cap)

def reject_replay(clip):
    if 'localOffsetsM' in clip or 'localOffsetOptions' in clip or 'localOffsetOptions' in clip.get('solverHints',{}):
        raise ValueError('prescribed local offsets require explicit conversion before physical replay')

def rotation_error(G,reference):
    return float(np.degrees(np.linalg.norm(R.from_matrix(
        (G@reference.swapaxes(-1,-2)).reshape(-1,3,3)).as_rotvec(),axis=-1)).max())

def report(config,G=None,reference=None):
    a=config['offsets'];lengths=np.linalg.norm(a[:,1:],axis=-1)
    result=dict(mode='PRESCRIBED',frames=len(a),bones=a.shape[1],
                max_local_displacement_m=float(np.linalg.norm(a-a[:1],axis=-1).max()),
                max_prescribed_edge_length_span_m=float(np.ptp(lengths,axis=0).max()),
                reference_rotation_limit_deg=config['rotation_cap'],
                reference_rotation_max_deg=None,
                limitations=['Offsets are immutable input samples, not solved translations or rigid-body dynamics.',
                             'No interpolation certificate between samples; continuous collisionModel is unsupported.'])
    if G is not None and reference is not None:
        result['reference_rotation_max_deg']=rotation_error(G,reference)
    return result
