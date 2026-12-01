"""Bounded orchestration of existing KineForge solve, retime and physical track.
No alternate solver and no automatic export of rejected motion.
"""
import copy
import math
import numpy as np
from scipy.spatial.transform import Rotation as R, RotationSpline
from coupled import Tree
from tracking import track
import torque_slew


def need(ok,msg):
    if not ok:raise ValueError(msg)


def positive(x):
    return type(x) in (float,int) and math.isfinite(x) and x>0


def validate(body,clip,options):
    need(isinstance(options,dict) and options.get('schema')=='kineforge.pipeline.v1' and not set(options)-{'schema','solveOptions','trackingOptions','refinementLimits','retimeOptions'},'bad pipeline options')
    need({'solveOptions','trackingOptions','refinementLimits'}<=set(options),'missing pipeline options')
    need(clip['rig']==body['rig'] and 'physical' in body,'requires matching physical body')
    so=options['solveOptions'];to=options['trackingOptions'];lim=options['refinementLimits']
    need(isinstance(so,dict) and set(so)=={'iterations','strength','maxKeyErrorMm'} and type(so['iterations']) is int and 1<=so['iterations']<=300 and type(so['strength']) in (float,int) and math.isfinite(so['strength']) and so['strength']>=0 and positive(so['maxKeyErrorMm']),'bad solve options')
    need(isinstance(to,dict) and to.get('schema')=='kineforge.tracking.v1' and type(to.get('fixedBase')) is bool and type(to.get('substeps')) is int and 1<=to['substeps']<=16 and positive(to.get('maxKeyErrorMm')) and positive(to.get('maxTargetAngleDeg')) and torque_slew.rate(to) is not None,'explicit physical tracking tolerances and torque slew required')
    need(so['maxKeyErrorMm']<=to['maxKeyErrorMm'],'kinematic key tolerance cannot exceed tracking tolerance')
    need(isinstance(lim,dict) and set(lim)=={'positionM','angleDeg','jointVelocityRadS','rootVelocityMps'} and all(positive(v) for v in lim.values()),'explicit refinement tolerances required')
    tl=clip['timeline'];F=tl['end']-tl['start']+1
    need(type(F) is int and 4<=F<=1000 and 2<=len(body['rig']['bones'])<=64,'pipeline size bounds: 4..1000 frames, 2..64 bones')
    need(not set(clip.get('solverHints',{}))&{'contacts','physicalContacts','contactOptions','kinematicContacts','kinematicContactOptions','localOffsetOptions','contactSchedule'} and 'localOffsetsM' not in clip and not clip.get('contactSchedule') and not to.get('stickingContacts'),'explicit support conversion required before pipeline')
    tree=Tree(body,to['fixedBase']);first=0 if tree.fixed else 6
    need(tree.d>first and all(positive(tree.models[i]['cap']) for i,sl in tree.sl.items() if sl.stop>sl.start),'every actuated joint requires an explicit positive torque cap')
    return so,to,lim


def protect_timing(clip,tracking,options):
    out=copy.deepcopy(options);ranges=out.setdefault('protectedRanges',[]);tl=clip['timeline']
    for item in tracking.get('supportSchedule',[]):
        for f in (item['startFrame'],item['endFrameExclusive']):
            if tl['start']<=f<=tl['end']:
                ranges.append({'start':f,'end':f})
    return out


def retimed_keys(clip,plan,options):
    old=clip['originalAuthorKeys'];new=plan['proposedAuthorKeys'];tl=clip['timeline']
    need(plan['originalAuthorKeys']==old and plan['timeline']==tl and len(old)==len(new),'retiming provenance mismatch')
    allowed={r['frame']:(r['minFrame'],r['maxFrame']) for r in options.get('movableKeys',[])};mapping={}
    for a,b in zip(old,new):
        f,g=a['frame'],b['frame'];lo,hi=allowed.get(f,(f,f))
        need(type(g) is int and lo<=g<=hi and {**a,'frame':g}==b,'unauthorized retiming')
        mapping[f]=g
    ids=[k['frame'] for k in new]
    need(ids[0]==tl['start'] and ids[-1]==tl['end'] and all(a<b for a,b in zip(ids,ids[1:])),'retiming changes boundaries/order')
    need(plan['keyFrameMap']==[{'oldFrame':f,'newFrame':g} for f,g in mapping.items()],'inconsistent key map')
    x=np.asarray(plan['sourceFrameByOutputFrame'],float);F=tl['end']-tl['start']+1
    need(x.shape==(F,) and np.isfinite(x).all() and np.all(np.diff(x)>0) and all(abs(x[g-tl['start']]-f)<1e-8 for f,g in mapping.items()),'inconsistent source-frame map')
    d={'schema':'sam.keyposes.v1','rig':copy.deepcopy(clip['rig']),'timeline':copy.deepcopy(tl),'keys':copy.deepcopy(new),'solverHints':copy.deepcopy(clip.get('solverHints',{}))}
    for kind in ('passThrough','stops'):
        for row in d['solverHints'].get('waypointOptions',{}).get(kind,[]):
            f=row['frame'];g=mapping[f]
            need(kind!='stops' or f==g,'retiming moved declared stop')
            row['frame']=g
    for r in options.get('protectedRanges',[]):
        lo=max(tl['start'],r['start']-1);hi=min(tl['end'],r['end']+1)
        need(np.array_equal(x[lo-tl['start']:hi-tl['start']+1],np.arange(lo,hi+1)),'retiming moved protected samples')
    return d


def refinement(a,b,fixed):
    pos=lambda x:np.asarray([f['positions'] for f in x['frames']],float)
    vel=lambda x:np.asarray([f['velocity'] for f in x['frames']],float)
    quat=lambda x:R.from_quat(np.asarray([f['localQuaternionXYZW'] for f in x['frames']],float).reshape(-1,4))
    v=vel(a)-vel(b);first=0 if fixed else 6
    return {'positionM':float(np.linalg.norm(pos(a)-pos(b),axis=-1).max()),'angleDeg':float(np.degrees((quat(a)*quat(b).inv()).magnitude()).max()),'jointVelocityRadS':float(np.abs(v[:,first:]).max()),'rootVelocityMps':0. if fixed else float(np.linalg.norm(v[:,:3],axis=-1).max()),'rootAngularVelocityRadS':0. if fixed else float(np.linalg.norm(v[:,3:6],axis=-1).max())}


def score(replay,body):
    """Use actual replay motion, not target or optimizer objective, for ranking."""
    clip=replay['solved'];fps=clip['timeline']['fps'];q=np.asarray(clip['localQuaternionXYZW']);F,n=q.shape[:2];L=R.from_quat(q.reshape(-1,4)).as_matrix().reshape(F,n,3,3)
    G=[L[:,0]]
    for i,j in enumerate(body['rig']['parents'][1:],1):G.append(G[j]@L[:,i])
    G=np.stack(G,1)
    def jerk(A):
        w=R.from_matrix((A[1:]@A[:-1].swapaxes(-1,-2)).reshape(-1,3,3)).as_rotvec().reshape(F-1,n,3)*fps
        return float(np.sqrt(np.mean(np.sum((np.diff(w,n=2,axis=0)*fps**2)**2,axis=-1))))
    return {'angularJerkRmsRadS3':jerk(G),'localAngularJerkRmsRadS3':jerk(L),'targetRmsMm':replay['report']['targetRmsMm']}


def select(body,clip,options,alternatives=(),kinematic_report=None):
    """Independently replay supplied candidates at two step sizes. Baseline is always considered."""
    _,tracking,limits=validate(body,clip,options);need(len(alternatives)<=1,'at most one retimed candidate')
    records=[];accepted=[];original=copy.deepcopy(clip['originalAuthorKeys'])
    for name,target,kin in [('original',clip,kinematic_report),*alternatives]:
        rec={'name':name,'kinematic':kin,'flags':[]};records.append(rec)
        if kin is not None and (kin.get('status')!='KINEMATIC_CANDIDATE' or kin.get('flags')):
            rec['flags'].append('KINEMATIC_REJECTED');continue
        need(target['rig']==clip['rig'] and target['timeline']==clip['timeline'],'candidate rig/timeline mismatch')
        need([{k:v for k,v in x.items() if k!='frame'} for x in target['originalAuthorKeys']]==[{k:v for k,v in x.items() if k!='frame'} for x in original],'candidate author poses changed')
        for label,sub in [('coarse',tracking['substeps']),('fine',2*tracking['substeps'])]:
            opts=copy.deepcopy(tracking);opts['substeps']=sub
            try:r=track(body,target,opts)
            except (ValueError,np.linalg.LinAlgError) as e:
                rec[label]={'status':'REVIEW_REQUIRED','failure':str(e)};rec['flags'].append(label.upper()+'_INPUT_OR_INTEGRATION_FAILED');break
            rec[label]=r['report']
            if r['report']['status']!='TRACKING_CANDIDATE' or r['report'].get('flags') or r['solved'] is None:
                rec['flags'].append(label.upper()+'_TRACKING_REJECTED');break
            need(r['solved']['originalAuthorKeys']==target['originalAuthorKeys'] and r['solved']['timeline']==target['timeline'],'tracking changed keys/timeline')
            if not tracking['fixedBase'] and any(any(abs(x)>1e-12 for x in f['actuation'][:6]) for f in r['frames']):
                rec['flags'].append('ROOT_ACTUATION');break
            if label=='coarse':coarse=r
            else:fine=r
        if rec['flags']:continue
        measured=refinement(coarse,fine,tracking['fixedBase']);rec['refinement']=measured
        for field,limit in limits.items():
            if measured[field]>limit or not math.isfinite(measured[field]):rec['flags'].append('REFINEMENT_'+{'positionM':'POSITION','angleDeg':'ANGLE','jointVelocityRadS':'JOINT_VELOCITY','rootVelocityMps':'ROOT_VELOCITY'}[field]+'_LIMIT')
        if measured['rootAngularVelocityRadS']>limits['jointVelocityRadS']:rec['flags'].append('REFINEMENT_ROOT_ANGULAR_VELOCITY_LIMIT')
        if rec['flags']:continue
        rec['score']=score(fine,body);need(all(math.isfinite(x) for x in rec['score'].values()),'nonfinite score')
        accepted.append((name,fine['solved'],rec['score']))
    selected=min(accepted,key=lambda a:(a[2]['angularJerkRmsRadS3'],a[2]['localAngularJerkRmsRadS3'],a[2]['targetRmsMm'])) if accepted else None
    result={'schema':'kineforge.pipeline.result.v1','status':'PIPELINE_CANDIDATE' if selected else 'REVIEW_REQUIRED','selected':selected[0] if selected else None,'originalAuthorKeys':original,'timeline':copy.deepcopy(clip['timeline']),'attempts':records,'solved':selected[1] if selected else None,'limitations':['Bounded candidate selection, not global coupled optimal control.','Physical properties and support are caller-supplied; numerical sampled checks only.','No mesh or game acceptance.']}
    if selected:result['solved']['pipelineOriginalAuthorKeys']=copy.deepcopy(original)
    return result


def run(body,keys,reference,options):
    import solver
    import retiming
    need(keys.get('schema')=='sam.keyposes.v1','pipeline requires original key poses')
    so,to,_=validate(body,keys,options)
    d=copy.deepcopy(keys);d.setdefault('solverHints',{}).setdefault('waypointOptions',{})
    def solve(input,ref,initial=None):
        out,rep,*_=solver.solve(input,body,ref,iterations=so['iterations'],strength=so['strength'],max_key_mm=so['maxKeyErrorMm'],initial=initial)
        return out,rep
    base,report=solve(d,reference);alternatives=[];timing=None
    if 'retimeOptions' in options and report['status']=='KINEMATIC_CANDIDATE' and not report.get('flags'):
        ro=protect_timing(base,to,options['retimeOptions'])
        try:
            timing=retiming.plan(body,base,ro)
            if timing['status']=='TIMING_CANDIDATE':
                rd=retimed_keys(base,timing,ro);x=np.asarray(timing['sourceFrameByOutputFrame'])-base['timeline']['start'];F,n=reference.shape[:2];t=np.arange(F)
                warp=lambda L:np.stack([RotationSpline(t,R.from_matrix(L[:,j]))(x).as_matrix() for j in range(n)],1)
                q=np.asarray(base['localQuaternionXYZW']);L=R.from_quat(q.reshape(-1,4)).as_matrix().reshape(F,n,3,3)
                alt,rep=solve(rd,warp(reference),warp(L));alternatives.append(('retimed',alt,rep))
        except (ValueError,np.linalg.LinAlgError) as e:timing={'status':'REVIEW_REQUIRED','failure':str(e),'proposal':timing}
    result=select(body,base,options,alternatives,report);result['timingPlan']=timing
    need(result['originalAuthorKeys']==keys['keys'],'author keys not preserved')
    return result
