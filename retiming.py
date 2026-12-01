"""Bounded inertial timing proposal for an existing rigid articulated path.

Uses the existing sampled inverse-dynamics backend with gravity disabled to
isolate inertia. Does not export motion or certify contacts/actuators.
"""
import copy
import math
import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R, RotationSpline
import dynamics


def need(ok, message):
    if not ok:
        raise ValueError(message)


def time_map(old, new, F, min_rate):
    """C2 map output frame -> source frame, with unit rate at every knot."""
    if np.any(np.diff(new) <= 0):
        return None
    delta = old-new
    # Quintic smoothstep derivative is 30*u^2*(1-u)^2, peak 15/8.
    if np.min(1 + np.minimum(0, 1.875*np.diff(delta)/np.diff(new))) < min_rate:
        return None
    x = np.arange(F, dtype=float)
    i = np.clip(np.searchsorted(new, x, side='right')-1, 0, len(new)-2)
    u = (x-new[i])/(new[i+1]-new[i])
    h = u**3*(10+u*(-15+6*u))
    return x+delta[i]+(delta[i+1]-delta[i])*h


def plan(body, target, options):
    need(target.get('schema') == 'sam.skeletal.solved.v1' and body.get('rig') == target.get('rig'), 'target/body rig mismatch')
    need(options.get('schema') == 'kineforge.retime.v1' and not set(options)-{'schema','movableKeys','protectedRanges','maxEvaluations','minimumTimeRate','maxPeakIncreaseFraction','staticContactOptions'}, 'invalid retime options')
    need('physical' in body, 'retiming requires supplied segment mass, COM and inertia')
    hints = target.get('solverHints', {})
    need('localOffsetsM' not in target and 'localOffsetsM' not in body and not set(hints)&{'physicalContacts','contactOptions','localOffsetOptions','kinematicContactOptions'}, 'unsupported time-dependent offsets/contact model; explicit conversion required')
    rig=body['rig']; p=rig['parents']; n=len(p); tl=target['timeline']; start=tl['start']; end=tl['end']; fps=tl['fps']; F=end-start+1
    need(type(start) is int and type(end) is int and 3<=F<=10000 and type(fps) in (float,int) and math.isfinite(fps) and fps>0, 'bad timeline')
    need(2<=n<=256 and len(rig['bones'])==n and len(set(rig['bones']))==n and p[0]==-1 and all(type(j) is int and 0<=j<i for i,j in enumerate(p[1:],1)), 'bad ordered tree')
    keys=target['originalAuthorKeys']; frames=[k['frame'] for k in keys]; ids=np.array(frames,dtype=int)-start
    need(len(ids)>=2 and all(type(f) is int for f in frames) and ids[0]==0 and ids[-1]==F-1 and np.all(np.diff(ids)>0), 'bad author keys')
    Y=np.asarray([k['positions'] for k in keys],float)
    P=np.asarray([k['positions'] for k in target['keyframes']],float); q=np.asarray(target['localQuaternionXYZW'],float); o=np.asarray(body['offsets_m'],float)
    need([k['frame'] for k in target['keyframes']]==list(range(start,end+1)) and P.shape==(F,n,3) and q.shape==(F,n,4) and o.shape==(n,3) and Y.shape==(len(ids),n,3) and all(np.isfinite(a).all() for a in [P,q,o,Y]) and np.allclose(np.linalg.norm(q,axis=-1),1,atol=1e-5,rtol=0) and np.all(np.linalg.norm(o[1:],axis=-1)>1e-9), 'bad solved arrays')
    L=R.from_quat(q.reshape(-1,4)).as_matrix().reshape(F,n,3,3)
    def fk(local, root):
        g=[local[:,0]]; pos=[root]
        for i,j in enumerate(p[1:],1):
            g.append(g[j]@local[:,i]);pos.append(pos[j]+g[j]@o[i])
        return np.stack(g,1),np.stack(pos,1)
    G,check=fk(L,P[:,0]);need(np.max(np.abs(check-P))<=1e-6,'inconsistent solved coordinates and rotations')
    maxeval=options.get('maxEvaluations',32); rate=options.get('minimumTimeRate',.15); cap=options.get('maxPeakIncreaseFraction',.05)
    need(type(maxeval) is int and 1<=maxeval<=128 and type(rate) in (float,int) and math.isfinite(rate) and 0<rate<=1 and type(cap) in (float,int) and math.isfinite(cap) and 0<=cap<=.25,'bad search bounds')
    protected=np.zeros(F,dtype=bool); knots=set(ids.tolist())
    def protect(a,b):
        need(type(a) is int and type(b) is int and start<=a<=b<=end,'invalid protected range')
        # Also protect adjacent samples to retain one-sided boundary velocities.
        lo=max(0,a-start-1);hi=min(F-1,b-start+1)
        protected[lo:hi+1]=True;knots.update([lo,hi])
    for r in options.get('protectedRanges',[]):
        need(isinstance(r,dict) and set(r)=={'start','end'},'bad protected range');protect(r['start'],r['end'])
    static=[]; static_opt=options.get('staticContactOptions')
    if static_opt is not None:
        need(isinstance(static_opt,dict) and set(static_opt)=={'anchorToleranceM','speedToleranceMps'} and all(type(v) in (float,int) and math.isfinite(v) and v>0 for v in static_opt.values()),'bad static contact options')
    for r in hints.get('contacts',[]):
        if static_opt is None:protect(r['start'],r['end']);continue
        a,b=r['start'],r['end']; j=rig['bones'].index(r['bone']); anchor=np.asarray(r['position'],float)
        need(anchor.shape==(3,) and np.isfinite(anchor).all() and start<=a<=b<=end,'bad static contact')
        protect(a,a);protect(b,b);static.append((a-start,b-start,j,anchor))
    for r in hints.get('kinematicContacts',[]):protect(r['start'],r['end'])
    def support(pos):
        rows=[]
        for a,b,j,anchor in static:
            points=pos[a:b+1,j]; gap=float(np.linalg.norm(points-anchor,axis=-1).max());speed=float(np.linalg.norm(np.diff(points,axis=0),axis=-1).max()*fps) if len(points)>1 else 0.
            rows.append({'bone':rig['bones'][j],'start':a+start,'end':b+start,'gapPeakM':gap,'speedPeakMps':speed,'passed':bool(gap<=static_opt['anchorToleranceM'] and speed<=static_opt['speedToleranceMps'])})
        return rows
    need(all(r['passed'] for r in support(P)),'source exceeds static support tolerances')
    for r in hints.get('waypointOptions',{}).get('stops',[]):protect(r['frame'],r['frame'])
    if 'angularWindows' in hints:
        from angular_windows import prepare
        for _,_,_,_,_,a,b,_ in prepare(target)['entries']:protect(a,b)
    movable={}
    for r in options.get('movableKeys',[]):
        need(isinstance(r,dict) and set(r)=={'frame','minFrame','maxFrame'},'bad movable key')
        f,a,b=r['frame'],r['minFrame'],r['maxFrame']
        need(all(type(v) is int for v in [f,a,b]) and f in frames[1:-1] and start<a<=f<=b<end and f-start not in movable and not protected[f-start], 'invalid or protected movable key')
        movable[f-start]=(a-start,b-start)
    old=np.array(sorted(knots),dtype=int); index={x:i for i,x in enumerate(old)}
    x=np.arange(F,dtype=float); root_spline=CubicSpline(x,P[:,0]); splines=[RotationSpline(x,R.from_matrix(L[:,j])) for j in range(n)]
    m,c,I,_=dynamics.tensors(body['physical'],n); grav=torch.zeros(3,dtype=torch.float64)
    def loads(g,pos):
        with torch.no_grad():
            a=dynamics.evaluate(torch.as_tensor(g,dtype=torch.float64),torch.as_tensor(pos,dtype=torch.float64),m,c,I,p,fps,grav)
            peak=lambda z:float(torch.linalg.vector_norm(z,dim=-1).max())
            rms=lambda z:float(torch.sqrt(z.square().sum(-1).mean()))
            torque=a['joint_torque']; force=a['force']; slew=torch.diff(torque,dim=0)*fps
            result={'torquePeakNm':peak(torque),'torqueRmsNm':rms(torque),'forcePeakN':peak(force),'forceRmsN':rms(force),'torqueSlewRmsNmPerS':rms(slew) if slew.numel() else 0.,'worldStepDeg':peak(a['omega'])*180/math.pi/fps}
        need(all(math.isfinite(v) for v in result.values()),'nonfinite inertial loads')
        return result
    baseline=loads(G,P);need(baseline['worldStepDeg']<170,'source rotations undersampled')
    score_keys=['torquePeakNm','torqueRmsNm','forcePeakN','forceRmsN','torqueSlewRmsNmPerS']
    peak_keys=['torquePeakNm','forcePeakN','worldStepDeg']
    attempts={};best=None
    def evaluate(new):
        nonlocal best
        tag=tuple(int(v) for v in new)
        if tag in attempts or len(attempts)>=maxeval:return
        mapping=time_map(old,new,F,rate)
        rec={'newKnots':[int(v+start) for v in new]};attempts[tag]=rec
        if mapping is None or not np.array_equal(mapping[protected],x[protected]):
            rec['status']='INVALID_TIME_MAP';return
        if np.array_equal(old,new):g,pos=G,P
        else:
            local=np.stack([s(mapping).as_matrix() for s in splines],1);g,pos=fk(local,root_spline(mapping))
        metrics=loads(g,pos)
        score=float(np.mean([1+(metrics[k]-baseline[k])/max(baseline[k],1e-8) for k in score_keys]))
        flags=[k for k in peak_keys if metrics[k]>baseline[k]*(1+cap)+1e-8]
        if metrics['worldStepDeg']>=170:flags.append('UNDERSAMPLED')
        support_rows=support(pos)
        if not all(r['passed'] for r in support_rows):flags.append('STATIC_CONTACT_LIMIT')
        rec.update(status='REJECTED' if flags else 'ELIGIBLE',score=score,loads=metrics,flags=flags,staticContacts=support_rows)
        if not flags and (best is None or score<best[0]-1e-8):best=(score,new.copy(),mapping.copy(),rec)
    evaluate(old.copy())
    # Deterministic bounded coordinate search; not a global optimum.
    for _ in range(2):
        previous=tuple(best[1])
        for f,(a,b) in movable.items():
            i=index[f];values=sorted(set(np.rint(np.linspace(a,b,min(11,b-a+1))).astype(int).tolist()+[int(best[1][i])-1,int(best[1][i])+1]))
            for v in values:
                if a<=v<=b and len(attempts)<maxeval:
                    candidate=best[1].copy();candidate[i]=v;evaluate(candidate)
        if tuple(best[1])==previous or len(attempts)>=maxeval:break
    _,new,mapping,selected=best
    frame_map={int(f+start):int(new[index[f]]+start) for f in ids}
    proposed=[{**copy.deepcopy(k),'frame':frame_map[k['frame']]} for k in keys]
    return {'schema':'kineforge.retime.plan.v1','status':'UNCHANGED' if np.array_equal(old,new) else 'TIMING_CANDIDATE','timeline':copy.deepcopy(tl),'originalAuthorKeys':copy.deepcopy(keys),'proposedAuthorKeys':proposed,'keyFrameMap':[{'oldFrame':f,'newFrame':frame_map[f]} for f in frames],'sourceFrameByOutputFrame':(mapping+start).tolist(),'baseline':baseline,'baselineStaticContacts':support(P),'selected':selected,'evaluations':len(attempts),'candidates':list(attempts.values()),'limitations':['Gravity excluded to isolate inertia; sampled inverse-dynamics estimates only.','Supplied mass properties are assumptions. No physical contact or actuator solution.','SO(3) and root spline resampling is approximate between source samples. Re-solve and validate mesh, contacts, holds and waypoint speed before export.','Only explicitly movable author keys may change time; total duration fixed. No direct animation export.']}
