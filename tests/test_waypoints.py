import unittest
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
import waypoints

class WaypointTests(unittest.TestCase):
    def test_constant_speed_passage(self):
        t=np.linspace(0,2,201); ids=np.array([0,100,200])
        K=R.from_euler('z',np.array([0,40,80])[:,None],degrees=True).as_matrix()[:,None]
        L=waypoints.rotation_seed(t,ids,K)
        np.testing.assert_allclose(L[ids],K,atol=1e-10)
        step=R.from_matrix(L[1:,0]@L[:-1,0].transpose(0,2,1)).magnitude()
        np.testing.assert_allclose(step,np.deg2rad(.4),atol=1e-10)
    def test_spline_reduces_key_angular_acceleration_jump(self):
        t=np.linspace(0,3,301); ids=np.array([0,100,200,300])
        K=R.from_euler('xyz',[[0,0,0],[20,10,35],[35,25,45],[55,30,70]],degrees=True).as_matrix()[:,None]
        old=Slerp(t[ids],R.from_matrix(K[:,0]))(t).as_matrix()
        new=waypoints.rotation_seed(t,ids,K)[:,0]
        def jump(L):
            v=R.from_matrix(L[1:]@L[:-1].transpose(0,2,1)).as_rotvec()
            return np.linalg.norm(v[ids[1:-1]]-v[ids[1:-1]-1],axis=1).max()
        self.assertLess(jump(new),.15*jump(old))
        np.testing.assert_allclose(new[ids],K[:,0],atol=1e-10)
    def test_gate_detects_stop_and_reversal(self):
        rig={'bones':['root','hand']}; t={'start':1,'end':5,'fps':10}; ids=np.array([0,2,4])
        d={'rig':rig,'timeline':t,'solverHints':{'waypointOptions':{'passThrough':[{'frame':3,'bone':'hand','minSpeedMps':.5}]}}}
        spec=waypoints.prepare(d,ids)
        P=np.zeros((5,2,3));P[:,1,0]=[0,.1,.2,.3,.4]
        self.assertFalse(waypoints.report(P,10,spec)['flags'])
        P[:,1,0]=[0,.1,.2,.1,0]
        self.assertEqual(waypoints.report(P,10,spec)['flags'],['WAYPOINT_SPEED_LIMIT'])
    def test_reject_invalid_contract(self):
        d={'rig':{'bones':['root']},'timeline':{'start':1,'end':5},'solverHints':{'waypointOptions':{'passThrough':[{'frame':1,'bone':'root','minSpeedMps':1}]}}}
        with self.assertRaises(ValueError): waypoints.prepare(d,np.array([0,2,4]))
    def test_absent_is_legacy(self):
        self.assertIsNone(waypoints.prepare({},np.array([0,1])))

if __name__=='__main__': unittest.main()
