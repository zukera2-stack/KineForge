import copy
import unittest
import numpy as np
from coupled import Tree
import braking


def fixture(fixed=True):
    names=['base','proximal','distal']
    body={'rig':{'bones':names,'parents':[-1,0,1],'coordinateSystem':'XYZ meters; Z up'},
          'offsets_m':[[0,0,0],[0,0,.2],[0,0,.3]],
          'neutralLocalQuaternionXYZW':[[0,0,0,1]]*3,
          'jointModels':{name:{'type':'hinge','axis':[0,0,1],'actuatorLimitNm':30} for name in names[1:]},
          'physical':{'massKg':[3,2,1],'centerOfMassLocalM':[[0,0,0],[0,0,.1],[0,0,.1]],
                      'inertiaCOMKgM2':[np.diag([i,i,i]).tolist() for i in [3.,2.,1.]],'gravityMps2':[0,0,0]}}
    v=[1.,-.5] if fixed else [0,0,0,0,0,.25,1.,-.5]
    options={'schema':'kineforge.brake.v1','fixedBase':fixed,'initial':{'velocity':v},
             'dtSeconds':.02,'steps':50,'timeConstantSeconds':.35,'rampSeconds':.2,
             'maxTorqueNm':30.,'maxFinalJointSpeedRadS':.15,'maxReplayAngleDeg':.1,
             'maxReplayPositionM':.001,'maxReplayVelocityRadS':.01,'maxEnergyResidualJ':.002,
             'maxLinearMomentumResidualKgMps':.001,'maxAngularMomentumResidualKgM2ps':.001}
    return body,options

class BrakeTests(unittest.TestCase):
    def test_analytic_coaxial(self):
        b,opt=fixture();saved=copy.deepcopy((b,opt));r=braking.run(b,opt)
        self.assertEqual((b,opt),saved);self.assertEqual(r['status'],'BRAKING_CANDIDATE')
        final=r['frames'][-1]; exact=np.array([1.,-.5])*np.exp(-(1.-.1)/.35)
        np.testing.assert_allclose(final['velocity'],exact,atol=2e-4)
        np.testing.assert_allclose(r['frames'][0]['actuationNm'],[0,0],atol=1e-12)
        self.assertLess(final['energyJ'],r['frames'][0]['energyJ'])
        self.assertLess(r['verification']['energyResidualJ'],.002)
    def test_coupled_mass_not_diagonal(self):
        b,opt=fixture();t=Tree(b,True);s=t.state(v=[1.,-.5]);a,info=braking.control(t,s,1.,.35,.2,30.)
        np.testing.assert_allclose(a,-np.array([[3.,1.],[1.,1.]])@s.v/.35,atol=1e-10)
        self.assertLess(info['powerW'],0)
        np.testing.assert_allclose(t.forward(s,a)[0],-s.v/.35,atol=1e-10)
    def test_floating_recoil_and_momentum(self):
        b,opt=fixture(False);r=braking.run(b,opt);self.assertEqual(r['status'],'BRAKING_CANDIDATE')
        self.assertTrue(all(f['actuationNm'][:6]==[0.]*6 for f in r['frames']))
        self.assertLess(r['verification']['angularMomentumResidualKgM2ps'],1e-8)
        self.assertGreater(abs(r['frames'][-1]['velocity'][5]-.25),.1)
    def test_noncoaxial_floating_chain(self):
        b,opt=fixture(False);b['offsets_m']=[[0,0,0],[.4,0,0],[.6,0,0]]
        b['physical']['centerOfMassLocalM']=[[0,0,0],[.3,0,0],[.2,0,0]]
        opt['dtSeconds']=.01;opt['steps']=100
        r=braking.run(b,opt);self.assertEqual(r['status'],'BRAKING_CANDIDATE')
        self.assertLess(r['verification']['angularMomentumResidualKgM2ps'],.001)
        self.assertLess(r['verification']['linearMomentumResidualKgMps'],.001)
        self.assertGreater(np.linalg.norm(r['frames'][-1]['rootM']),.01)
    def test_cap_and_impossible_stop(self):
        b,opt=fixture();opt['maxTorqueNm']=.05;opt['maxFinalJointSpeedRadS']=.001
        r=braking.run(b,opt);self.assertEqual(r['status'],'REVIEW_REQUIRED');self.assertIn('FINAL_SPEED_LIMIT',r['flags'])
        self.assertLessEqual(max(abs(x) for f in r['frames'] for x in f['actuationNm']),.05+1e-10)
    def test_zero_joint_cap(self):
        b,opt=fixture();b['jointModels']['proximal']['actuatorLimitNm']=0
        with self.assertRaises(ValueError):braking.run(b,opt)
    def test_reject_unsupported_contact_or_implicit_gravity(self):
        b,opt=fixture();opt['stickingContacts']=[]
        with self.assertRaises(ValueError):braking.run(b,opt)
        b,opt=fixture();b['physical']['gravityMps2']=[0,0,-9.81]
        with self.assertRaises(ValueError):braking.run(b,opt)
    def test_refinement_gate(self):
        b,opt=fixture();opt['maxReplayVelocityRadS']=1e-12
        r=braking.run(b,opt);self.assertIn('REFINEMENT_VELOCITY_LIMIT',r['flags'])

if __name__=='__main__':unittest.main()
