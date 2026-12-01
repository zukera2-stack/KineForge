import copy
import unittest
import numpy as np
from scipy.spatial.transform import Rotation as R
from coupled import Tree
from tracking import track
from support import Schedule, allocate


def fixture(fixed):
    n=2; F=21; fps=40; t=np.arange(F)/fps
    names=['base','arm']; rig={'bones':names,'parents':[-1,0],'coordinateSystem':'XYZ meters; Z up'}
    body={'rig':rig,'offsets_m':[[0,0,0],[0,0,.4]],'neutralLocalQuaternionXYZW':[[0,0,0,1]]*n,
          'jointModels':{'arm':{'type':'hinge','axis':[0,0,1],'actuatorLimitNm':30.,'stiffnessNmPerRad':.3,'dampingNmsPerRad':.1}},
          'physical':{'massKg':[5.,1.],'centerOfMassLocalM':[[0,0,.15],[0,0,.1]],'inertiaCOMKgM2':[np.diag([.2,.2,.2]).tolist(),np.diag([.1,.1,.1]).tolist()],'gravityMps2':[0,0,-9.81]}}
    L=np.tile(np.eye(3),(F,n,1,1));L[:,1]=R.from_rotvec(np.c_[t*0,t*0,.2*np.sin(np.pi*t/t[-1])]).as_matrix()
    tr=Tree(body,fixed);P=np.array([tr.kinematics(tr.state(local=a))['P'] for a in L]);keys=[{'frame':i+1,'positions':P[i].tolist()} for i in [0,10,20]]
    clip={'schema':'sam.skeletal.solved.v1','rig':rig,'timeline':{'start':1,'end':F,'fps':fps},'originalAuthorKeys':keys,'keyframes':[{'frame':int(i+1),'positions':p.tolist()} for i,p in enumerate(P)],'localQuaternionXYZW':R.from_matrix(L.reshape(-1,3,3)).as_quat().reshape(F,n,4).tolist()}
    opt={'schema':'kineforge.tracking.v1','fixedBase':fixed,'substeps':2,'kp':60,'kd':12,'maxKeyErrorMm':1.,'maxTargetAngleDeg':10.,'maxTorqueRateNmPerS':15.}
    if not fixed:
        opt['supportSchedule']=[{'id':str(i),'bone':'base','localPointM':p,'anchorM':p,'normal':[0,0,1],'mu':1.,'startFrame':1,'endFrameExclusive':F+1} for i,p in enumerate([[-.2,-.2,0],[.2,-.2,0],[0,.2,0]])]
    return body,clip,opt

class TrackingSlewTests(unittest.TestCase):
    def test_fixed_gravity_passive(self):
        b,c,o=fixture(True);saved=copy.deepcopy((b,c,o));r=track(b,c,o)
        self.assertEqual(r['report']['status'],'TRACKING_CANDIDATE',r['report']);self.assertEqual((b,c,o),saved)
        self.assertEqual(r['solved']['originalAuthorKeys'],c['originalAuthorKeys'])
        self.assertLessEqual(r['report']['torqueSlew']['sampledPeakNmPerS'],15.+1e-5)
        self.assertEqual(r['report']['torqueSlew']['controlSamples'],81)
    def test_floating_with_gravity_support(self):
        b,c,o=fixture(False);r=track(b,c,o);rep=r['report']
        self.assertEqual(rep['status'],'TRACKING_CANDIDATE',rep)
        self.assertLessEqual(rep['torqueSlew']['sampledPeakNmPerS'],15.+1e-5)
        self.assertLess(rep['support']['gapMaxM'],1e-4)
        self.assertTrue(all(f['actuation'][:6]==[0.]*6 for f in r['frames']))
        for f in r['frames']:
            self.assertAlmostEqual(sum(x['normalN'] for x in f['contactForcesN']),6*9.81,places=4)
    def test_active_support_limit_and_refinement(self):
        b,c,o=fixture(False);o['maxTorqueRateNmPerS']=3.
        r=track(b,c,o);rep=r['report']
        self.assertEqual(rep['status'],'TRACKING_CANDIDATE',rep)
        self.assertAlmostEqual(rep['torqueSlew']['sampledPeakNmPerS'],3.,places=6)
        self.assertLess(rep['support']['gapMaxM'],1e-4)
        o['substeps']=4;fine=track(b,c,o)
        self.assertEqual(fine['report']['status'],'TRACKING_CANDIDATE',fine['report'])
        q=lambda x:R.from_quat(np.array([f['localQuaternionXYZW'] for f in x['frames']]).reshape(-1,4))
        self.assertLess(np.degrees((q(r)*q(fine).inv()).magnitude()).max(),1.)
        o['substeps']=2;o['maxTorqueRateNmPerS']=2.
        rejected=track(b,c,o)['report'];self.assertIn('TARGET_ORIENTATION_DEVIATION',rejected['flags'])
        self.assertLessEqual(rejected['torqueSlew']['sampledPeakNmPerS'],2.+1e-5)
        self.assertLess(rejected['support']['gapMaxM'],1e-4)
    def test_gravity_torque_nonaxial(self):
        b,c,o=fixture(True);b['jointModels']['arm']['axis']=[0,1,0];b['physical']['centerOfMassLocalM'][1]=[.2,0,0]
        F=21; angles=.15+.05*np.sin(np.linspace(0,np.pi,F));L=np.tile(np.eye(3),(F,2,1,1))
        L[:,1]=R.from_rotvec(np.c_[np.zeros(F),angles,np.zeros(F)]).as_matrix()
        c['localQuaternionXYZW']=R.from_matrix(L.reshape(-1,3,3)).as_quat().reshape(F,2,4).tolist()
        r=track(b,c,o);self.assertEqual(r['report']['status'],'TRACKING_CANDIDATE',r['report'])
        self.assertGreater(abs(r['frames'][0]['actuation'][0]),1.)
        self.assertLessEqual(r['report']['torqueSlew']['sampledPeakNmPerS'],15.+1e-5)
    def test_legacy_and_limited_motion(self):
        b,c,o=fixture(True);del o['maxTorqueRateNmPerS'];old=track(b,c,o)
        self.assertNotIn('torqueSlew',old['report'])
        o['maxTorqueRateNmPerS']=.001;o['maxTargetAngleDeg']=.001
        r=track(b,c,o);self.assertEqual(r['report']['status'],'REVIEW_REQUIRED');self.assertIn('TARGET_ORIENTATION_DEVIATION',r['report']['flags']);self.assertGreater(r['report']['torqueSlew']['freeControlClippedSamples'],0)
    def test_angular_window_checked_on_replay(self):
        b,c,o=fixture(True);c['solverHints']={'angularWindows':{'windows':[{'bone':'arm','start':1,'end':21,'space':'world','maxSpeedDegS':1.}]}}
        r=track(b,c,o);self.assertIn('ANGULAR_SPEED_LIMIT',r['report']['flags']);self.assertEqual(r['report']['status'],'REVIEW_REQUIRED')
    def test_ball_allocation_slew_ball_norm(self):
        b,c,o=fixture(False);b['jointModels']['arm']={'type':'ball','actuatorLimitNm':30.}
        tr=Tree(b,False);s=tr.state();ref=type('Ref',(),{'start':1,'F':21})();sch=Schedule(tr,ref,o)
        a,tau,_,rep=allocate(tr,s,np.r_[np.zeros(6),3.,4.,5.],[],sch.items,sch,.01,torque_slew_bound=(np.zeros(tr.d),.01))
        self.assertLessEqual(np.linalg.norm(tau[6:]),.01+1e-8);self.assertLess(rep['residual'],1e-7)

if __name__=='__main__':unittest.main()
