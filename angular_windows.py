"""Sampled SO(3) angular speed, acceleration, jerk and hold windows.
Local axes are parent-reference axes; world axes are fixed world axes.
No calibrated torque or continuous-time feasibility claim.
"""
import math
import numpy as np
import torch
import dynamics

LIMITS = {'minSpeedDegS': (1, True, 'ANGULAR_PASSAGE_SPEED_LIMIT'),
          'maxSpeedDegS': (1, False, 'ANGULAR_SPEED_LIMIT'),
          'maxAccelerationDegS2': (2, False, 'ANGULAR_ACCELERATION_LIMIT'),
          'maxJerkDegS3': (3, False, 'ANGULAR_JERK_LIMIT'),
          'maxDriftDeg': (0, False, 'ANGULAR_HOLD_DRIFT_LIMIT')}


def prepare(d):
    hints=d.get('solverHints',{})
    if 'angularWindows' not in hints:return None
    opt=hints['angularWindows']
    if not isinstance(opt,dict) or set(opt)-{'windows','weight'}:raise ValueError('bad angularWindows')
    weight=opt.get('weight',1.)
    if type(weight) not in (int,float) or not math.isfinite(weight) or weight<=0:raise ValueError('bad angular window weight')
    rows=opt.get('windows');tl=d['timeline'];names=d['rig']['bones'];entries=[]
    if not isinstance(rows,list) or not rows or len(rows)>256:raise ValueError('expected 1..256 angular windows')
    for r in rows:
        if not isinstance(r,dict) or set(r)-({'bone','start','end','space'}|set(LIMITS)) or not {'bone','start','end','space'}<=set(r):raise ValueError('bad angular window')
        a,b,j,space=r['start'],r['end'],r['bone'],r['space']
        if type(a) is not int or type(b) is not int or not tl['start']<=a<b<=tl['end'] or j not in names or space not in ('local','world'):raise ValueError('bad angular window range/bone/space')
        limits={k:r[k] for k in LIMITS if k in r}
        if not limits:raise ValueError('empty angular limits')
        for k,v in limits.items():
            order,lower,_=LIMITS[k]
            if type(v) not in (int,float) or not math.isfinite(v) or v<0 or (lower and v==0) or b-a<order:raise ValueError('invalid angular bound or insufficient samples')
        if limits.get('minSpeedDegS',0)>limits.get('maxSpeedDegS',float('inf')):raise ValueError('contradictory speed bounds')
        entries.append((a-tl['start'],b-tl['start'],names.index(j),space,limits,a,b,j))
    return {'entries':entries,'weight':float(weight)}


def measures(A,fps):
    """Angular velocity vectors from consecutive SO(3) logarithms, in degrees/s."""
    w=dynamics.rotation_vector(A[1:]@A[:-1].transpose(-1,-2))*(180/math.pi)*fps
    a=torch.diff(w,dim=0)*fps;j=torch.diff(a,dim=0)*fps
    norm=lambda x:torch.linalg.vector_norm(x,dim=-1)
    speed=norm(w);center=norm((w[1:]+w[:-1])*.5)
    drift=norm(dynamics.rotation_vector(A@A[0].transpose(-1,-2)))*(180/math.pi)
    return {'minSpeedDegS':torch.cat([speed,center]),'maxSpeedDegS':speed,
            'maxAccelerationDegS2':norm(a),'maxJerkDegS3':norm(j),'maxDriftDeg':drift}


def report(L,G,fps,spec):
    rows=[];flags=[]
    with torch.no_grad():
        L=torch.as_tensor(L,dtype=torch.float64);G=torch.as_tensor(G,dtype=torch.float64)
        for a,b,j,space,limits,start,end,bone in spec['entries']:
            vals=measures((L if space=='local' else G)[a:b+1,j],fps)
            row={'bone':bone,'start':start,'end':end,'space':space,'limits':dict(limits)};errors=[]
            for k,(_,lower,flag) in LIMITS.items():
                v=vals[k];value=float(v.min() if lower else v.max()) if v.numel() else None;row[k]=value
                if k in limits and (value is None or not math.isfinite(value) or (value<limits[k]-1e-7 if lower else value>limits[k]+1e-7)):errors.append(flag)
            if row['maxSpeedDegS']/fps>=170:errors.append('ANGULAR_WINDOW_UNDERSAMPLED')
            row['flags']=errors;row['passed']=not errors;rows.append(row);flags.extend(errors)
    return {'flags':sorted(set(flags)),'windows':rows,'scope':'sampled angular vectors; no continuous or physical feasibility proof'}


def cost(L,G,fps,spec):
    terms=[]
    for a,b,j,space,limits,*_ in spec['entries']:
        vals=measures((L if space=='local' else G)[a:b+1,j],fps)
        for k,bound in limits.items():
            order,lower,_=LIMITS[k];v=vals[k]
            error=torch.relu(bound-v if lower else v-bound)
            terms.append((error*(math.pi/180)*.1**order).square().mean())
    return spec['weight']*torch.stack(terms).mean()
