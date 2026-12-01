import copy
import unittest
import numpy as np
from scipy.spatial.transform import Rotation as R
import retiming


def fixture():
    F=101; t=np.arange(F); u=np.clip(t/25,0,1); v=np.clip((t-25)/75,0,1)
    s=lambda x:x**3*(10+x*(-15+6*x))
    angle=1.5*s(u)-.2*s(v)
    rig={'bones':['root','tip'],'parents':[-1,0],'coordinateSystem':'XYZ meters'}
    L=np.tile(np.eye(3),(F,2,1,1));L[:,0]=R.from_rotvec(np.c_[t*0,t*0,angle]).as_matrix()
    root=np.zeros((F,3));o=np.array([[0,0,0],[1,0,0]],float)
    P=np.stack([root,L[:,0,:,0]],1)
    body={'rig':rig,'offsets_m':o.tolist(),'physical':{'massKg':[2.,1.], 'centerOfMassLocalM':[[0,0,0],[.5,0,0]],'inertiaCOMKgM2':[np.diag([.2,.2,.2]).tolist()]*2}}
    key=lambda i:{'frame':int(i+1),'positions':P[i].tolist()}
    target={'schema':'sam.skeletal.solved.v1','rig':rig,'timeline':{'start':1,'end':F,'fps':50},'originalAuthorKeys':[key(i) for i in [0,25,100]],'keyframes':[key(i) for i in t], 'localQuaternionXYZW':R.from_matrix(L.reshape(-1,3,3)).as_quat().reshape(F,2,4).tolist()}
    return body,target,{'schema':'kineforge.retime.v1','movableKeys':[{'frame':26,'minFrame':26,'maxFrame':46}], 'maxEvaluations':32}

class RetimingTests(unittest.TestCase):
    def test_inertia_retiming_improves_fixture(self):
        b,d,opt=fixture();saved=copy.deepcopy(d)
        r=retiming.plan(b,d,opt)
        self.assertEqual(d,saved)
        self.assertEqual(r['status'],'TIMING_CANDIDATE')
        self.assertGreater(r['keyFrameMap'][1]['newFrame'],26)
        self.assertLess(r['selected']['score'],1.)
        self.assertLessEqual(r['selected']['loads']['torquePeakNm'],r['baseline']['torquePeakNm']*1.05+1e-9)
        self.assertEqual(r['proposedAuthorKeys'][1]['positions'],d['originalAuthorKeys'][1]['positions'])
        self.assertEqual(r['keyFrameMap'][0]['newFrame'],1);self.assertEqual(r['keyFrameMap'][-1]['newFrame'],101)
        self.assertTrue(np.all(np.diff(r['sourceFrameByOutputFrame'])>0))
    def test_protected_range_identity(self):
        b,d,opt=fixture();opt['protectedRanges']=[{'start':70,'end':90}]
        r=retiming.plan(b,d,opt)
        np.testing.assert_array_equal(r['sourceFrameByOutputFrame'][69:90],np.arange(70,91))
    def test_invalid_protected_key_and_missing_physics(self):
        b,d,opt=fixture();opt['protectedRanges']=[{'start':20,'end':30}]
        with self.assertRaises(ValueError):retiming.plan(b,d,opt)
        b,d,opt=fixture();del b['physical']
        with self.assertRaises(ValueError):retiming.plan(b,d,opt)
    def test_inconsistent_fk_rejected(self):
        b,d,opt=fixture();d['keyframes'][50]['positions'][1][0]+=1
        with self.assertRaises(ValueError):retiming.plan(b,d,opt)
    def test_no_movable_keys_baseline_only(self):
        b,d,opt=fixture();opt['movableKeys']=[]
        r=retiming.plan(b,d,opt);self.assertEqual(r['status'],'UNCHANGED')
        self.assertEqual(r['evaluations'],1)
    def test_warp_rate_analytic(self):
        old=np.array([0,10,20]);new=np.array([0,19,20])
        self.assertIsNone(retiming.time_map(old,new,21,.15))
        old=np.array([0,10,20]);new=np.array([0,11,20])
        x=retiming.time_map(old,new,21,.1)
        np.testing.assert_allclose(x[new],old,atol=1e-12)
    def test_static_support_may_retime_without_slip(self):
        b,d,opt=fixture();d['solverHints']={'contacts':[{'bone':'root','start':1,'end':101,'position':[0,0,0]}]}
        with self.assertRaises(ValueError):retiming.plan(b,d,opt)
        opt['staticContactOptions']={'anchorToleranceM':.001,'speedToleranceMps':.01}
        r=retiming.plan(b,d,opt);self.assertEqual(r['status'],'TIMING_CANDIDATE')
        self.assertTrue(all(x['passed'] for x in r['selected']['staticContacts']))
        d['solverHints']['contacts'][0]['bone']='tip'
        with self.assertRaises(ValueError):retiming.plan(b,d,opt)
    def test_unknown_physical_contact_rejected(self):
        b,d,opt=fixture();d['solverHints']={'physicalContacts':[]}
        with self.assertRaises(ValueError):retiming.plan(b,d,opt)

if __name__=='__main__':unittest.main()
