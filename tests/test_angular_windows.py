import unittest
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
import angular_windows as aw


def fixture(angles, **limits):
    n=len(angles); t=np.arange(n)
    L=np.tile(np.eye(3),(n,2,1,1));L[:,1]=R.from_rotvec(np.c_[t*0,t*0,np.deg2rad(angles)]).as_matrix()
    G=L.copy()
    d={'rig':{'bones':['root','hand']},'timeline':{'start':1,'end':n,'fps':10},'solverHints':{'angularWindows':{'windows':[{'bone':'hand','start':1,'end':n,'space':'local',**limits}]}}}
    return d,L,G

class AngularWindowTests(unittest.TestCase):
    def test_constant_speed(self):
        d,L,G=fixture([0,5,10,15,20],minSpeedDegS=49,maxSpeedDegS=51,maxAccelerationDegS2=1,maxJerkDegS3=1)
        r=aw.report(L,G,10,aw.prepare(d));self.assertFalse(r['flags']);self.assertAlmostEqual(r['windows'][0]['maxSpeedDegS'],50)
    def test_stop_and_reversal_detected(self):
        d,L,G=fixture([0,5,10,5,0],minSpeedDegS=40,maxAccelerationDegS2=200)
        r=aw.report(L,G,10,aw.prepare(d));self.assertIn('ANGULAR_PASSAGE_SPEED_LIMIT',r['flags']);self.assertIn('ANGULAR_ACCELERATION_LIMIT',r['flags'])
    def test_sudden_brake(self):
        d,L,G=fixture([0,5,10,10,10],maxAccelerationDegS2=100,maxJerkDegS3=100)
        r=aw.report(L,G,10,aw.prepare(d));self.assertIn('ANGULAR_ACCELERATION_LIMIT',r['flags']);self.assertIn('ANGULAR_JERK_LIMIT',r['flags']);self.assertAlmostEqual(r['windows'][0]['maxAccelerationDegS2'],500)
    def test_hold_drift_and_speed(self):
        d,L,G=fixture([0,1,2,3,4],maxSpeedDegS=11,maxDriftDeg=2)
        r=aw.report(L,G,10,aw.prepare(d));self.assertEqual(r['flags'],['ANGULAR_HOLD_DRIFT_LIMIT'])
    def test_world_vs_local(self):
        d,L,G=fixture([0,0,0,0],maxSpeedDegS=1);G[:,1]=R.from_rotvec(np.c_[np.zeros(4),np.zeros(4),np.deg2rad([0,5,10,15])]).as_matrix()
        self.assertFalse(aw.report(L,G,10,aw.prepare(d))['flags']);d['solverHints']['angularWindows']['windows'][0]['space']='world'
        self.assertIn('ANGULAR_SPEED_LIMIT',aw.report(L,G,10,aw.prepare(d))['flags'])
    def test_cost_gradient(self):
        d,L,G=fixture([0,5,10,10,10],maxAccelerationDegS2=100,maxJerkDegS3=100)
        a=torch.tensor(L,requires_grad=True,dtype=torch.float64);loss=aw.cost(a,a,10,aw.prepare(d));loss.backward();self.assertGreater(float(loss.detach()),0);self.assertTrue(torch.isfinite(a.grad).all())
    def test_invalid_window_and_undersampling(self):
        d,L,G=fixture([0,175,175],maxSpeedDegS=10000);self.assertIn('ANGULAR_WINDOW_UNDERSAMPLED',aw.report(L,G,10,aw.prepare(d))['flags'])
        d['solverHints']['angularWindows']['windows'][0]['maxJerkDegS3']=1
        with self.assertRaises(ValueError):aw.prepare(d)
    def test_legacy(self):
        self.assertIsNone(aw.prepare({}))

if __name__=='__main__':unittest.main()
