"""Bounded coupled inertial braking experiment, using the existing Tree backend.
No contact, gravity, passive spring/damping, or keyframe tracking in this stage.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation as R
from coupled import Tree, vec


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def control(tree, state, seconds, time_constant, ramp, cap):
    """Dissipative mass-weighted joint braking; floating root is never actuated."""
    M, _ = tree.terms(state)
    k = 0 if tree.fixed else 6
    effective = M[k:, k:]
    if k:
        effective = effective - M[k:, :k] @ np.linalg.solve(M[:k, :k], M[:k, k:])
    effective = (effective + effective.T) / 2
    need(effective.size and np.linalg.eigvalsh(effective)[0] > 0, 'nonpositive effective joint inertia')
    u = min(1., max(0., seconds/ramp))
    gain = u**3*(10+u*(-15+6*u))/time_constant
    act = np.zeros(tree.d)
    act[k:] = -gain * (effective @ state.v[k:])
    scale = 1.
    for i, sl in tree.sl.items():
        if sl.start == sl.stop:
            continue
        limit = tree.models[i]['cap']
        limit = cap if limit is None else min(cap, limit)
        need(limit > 0, 'zero actuator cap unsupported in braking experiment')
        norm = np.linalg.norm(act[sl])
        if norm > limit:
            scale = min(scale, limit/norm)
    act *= scale
    return act, {'powerW':float(act @ state.v), 'torqueScale':float(scale)}


def run(body, options):
    required = {'schema','fixedBase','initial','dtSeconds','steps','timeConstantSeconds','rampSeconds','maxTorqueNm',
                'maxFinalJointSpeedRadS','maxReplayAngleDeg','maxReplayPositionM','maxReplayVelocityRadS',
                'maxEnergyResidualJ','maxLinearMomentumResidualKgMps','maxAngularMomentumResidualKgM2ps'}
    need(isinstance(options,dict) and set(options)==required and options['schema']=='kineforge.brake.v1', 'invalid braking options')
    need(type(options['fixedBase']) is bool, 'fixedBase must be boolean')
    dt=options['dtSeconds']; steps=options['steps']; tc=options['timeConstantSeconds']; ramp=options['rampSeconds']; cap=options['maxTorqueNm']
    for key in required-{'schema','fixedBase','initial','steps'}:
        v=options[key];need(type(v) in (float,int) and math.isfinite(v) and v>0, 'invalid '+key)
    need(type(steps) is int and 2<=steps<=500 and 0<dt<=.05 and dt<=min(tc,ramp)/5 and ramp<=steps*dt, 'unsupported integration bounds')
    need(2<=len(body['rig']['bones'])<=16 and 'physical' in body, 'requires 2..16 physical bones')
    need(not any(key in body for key in ('collisionModel','collisionProxies','solverHints')), 'unsupported body constraints in isolated experiment')
    tree=Tree(body,options['fixedBase']);k=0 if tree.fixed else 6
    need(1<=tree.d-k<=12 and not np.any(tree.g), 'requires explicit zero gravity and 1..12 joint DOFs')
    need(all(m['k']==0 and m['c']==0 for m in tree.models.values()), 'passive forces not supported in isolated energy balance')
    initial=options['initial'];need(isinstance(initial,dict) and set(initial)<={'rootM','localQuaternionXYZW','velocity'} and 'velocity' in initial, 'invalid initial state')
    L=None
    if 'localQuaternionXYZW' in initial:
        q=vec(initial['localQuaternionXYZW'],(tree.n,4));need(np.max(abs(np.linalg.norm(q,axis=1)-1))<=1e-6,'invalid initial quaternion');L=R.from_quat(q).as_matrix()
    s0=tree.state(initial.get('rootM'),L,initial['velocity'])
    def replay(substeps):
        s=tree.state(s0.root,s0.local,s0.v);h=dt/substeps;work=0.;frames=[];residual=0.;max_power=0.;max_torque=0.;energy_error=0.;linear_error=0.;angular_error=0.
        inv0=tree.invariants(s)
        for i in range(steps*substeps+1):
            t=i*h;act,c=control(tree,s,t,tc,ramp,cap);a,d=tree.forward(s,act);inv=tree.invariants(s)
            residual=max(residual,d['residual']);max_power=max(max_power,c['powerW']);energy_error=max(energy_error,abs(inv['energyJ']-inv0['energyJ']-work))
            if not tree.fixed:
                linear_error=max(linear_error,float(np.linalg.norm(np.asarray(inv['linearMomentumKgMps'])-inv0['linearMomentumKgMps'])))
                angular_error=max(angular_error,float(np.linalg.norm(np.asarray(inv['angularMomentumCOMKgM2ps'])-inv0['angularMomentumCOMKgM2ps'])))
            max_torque=max(max_torque,max(float(np.linalg.norm(act[sl])) for sl in tree.sl.values()))
            if i%substeps==0:
                frames.append(dict(seconds=t,rootM=s.root.tolist(),positionsM=tree.kinematics(s)['P'].tolist(),localQuaternionXYZW=R.from_matrix(s.local).as_quat().tolist(),velocity=s.v.tolist(),acceleration=a.tolist(),actuationNm=act.tolist(),actuatorWorkJ=work,**inv,**c))
            if i==steps*substeps:break
            vm=s.v+.5*h*a;mid=tree.advance(s,s.v,.5*h,vm);am_act,cm=control(tree,mid,t+.5*h,tc,ramp,cap);am,dm=tree.forward(mid,am_act)
            work+=h*cm['powerW'];max_power=max(max_power,cm['powerW']);residual=max(residual,dm['residual']);max_torque=max(max_torque,max(float(np.linalg.norm(am_act[sl])) for sl in tree.sl.values()))
            s=tree.advance(s,vm,h,s.v+h*am)
        return frames,dict(equationResidual=residual,maxPositiveActuatorPowerW=max_power,maxJointTorqueNm=max_torque,energyResidualJ=energy_error,linearMomentumResidualKgMps=None if tree.fixed else linear_error,angularMomentumResidualKgM2ps=None if tree.fixed else angular_error)
    coarse,cd=replay(1);fine,fd=replay(2)
    pos=lambda fs:np.asarray([f['positionsM'] for f in fs]); vel=lambda fs:np.asarray([f['velocity'] for f in fs]); quat=lambda fs:R.from_quat(np.asarray([f['localQuaternionXYZW'] for f in fs]).reshape(-1,4))
    fd.update(replayPositionDifferenceM=float(np.linalg.norm(pos(coarse)-pos(fine),axis=-1).max()),replayAngleDifferenceDeg=float(np.degrees((quat(coarse)*quat(fine).inv()).magnitude()).max()),replayJointVelocityDifferenceRadS=float(np.abs(vel(coarse)[:,k:]-vel(fine)[:,k:]).max()),finalJointSpeedRadS=float(max(np.linalg.norm(vel(fine)[-1,sl]) for sl in tree.sl.values())))
    flags=[]
    for field,limit,flag in [('replayPositionDifferenceM','maxReplayPositionM','REFINEMENT_POSITION_LIMIT'),('replayAngleDifferenceDeg','maxReplayAngleDeg','REFINEMENT_ANGLE_LIMIT'),('replayJointVelocityDifferenceRadS','maxReplayVelocityRadS','REFINEMENT_VELOCITY_LIMIT'),('finalJointSpeedRadS','maxFinalJointSpeedRadS','FINAL_SPEED_LIMIT'),('energyResidualJ','maxEnergyResidualJ','ENERGY_BALANCE_LIMIT')]:
        if fd[field]>options[limit]:flags.append(flag)
    if fd['equationResidual']>1e-6 or cd['equationResidual']>1e-6:flags.append('DYNAMIC_RESIDUAL_LIMIT')
    if max(fd['maxPositiveActuatorPowerW'],cd['maxPositiveActuatorPowerW'])>1e-9:flags.append('POSITIVE_BRAKING_POWER')
    if not tree.fixed and (fd['linearMomentumResidualKgMps']>options['maxLinearMomentumResidualKgMps'] or fd['angularMomentumResidualKgM2ps']>options['maxAngularMomentumResidualKgM2ps']):flags.append('MOMENTUM_BALANCE_LIMIT')
    return {'schema':'kineforge.brake.result.v1','status':'REVIEW_REQUIRED' if flags else 'BRAKING_CANDIDATE','flags':flags,'dof':tree.dof,'frames':fine,'verification':fd,'coarseDiagnostics':cd,'limitations':['Explicit gravity-free isolated rigid tree; fixed base is an external fixture, floating base is never actuated.','No contact, passive forces, collision response, trajectory target or keyframe reconstruction.','Sampled midpoint integration and refinement only; not a continuous feasibility certificate.']}
