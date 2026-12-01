"""End-to-end tests for the opt-in waypoint contract in the main solver."""
import copy
import unittest
import numpy as np
import torch
import solver
import waypoints

def fixture():
    rig={'bones':['root','tip'],'parents':[-1,0],'coordinateSystem':'XYZ meters'}
    body={'rig':rig,'offsets_m':[[0,0,0],[1,0,0]],
          'neutralLocalQuaternionXYZW':[[0,0,0,1]]*2,
          'primaryAxes':[[1,0,0],[1,0,0]],
          'observedAngleEnvelopeDeg':[180,180],
          'observedTwistEnvelopeDeg':[180,180]}
    d={'schema':'sam.keyposes.v1','rig':rig,'timeline':{'start':1,'end':21,'fps':20},
       'keys':[{'frame':i+1,'positions':[[i*.01,0,0],[1+i*.01,0,0]]} for i in [0,10,20]]}
    ref=np.tile(np.eye(3),(21,2,1,1))
    return d,body,ref

class WaypointSolverTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_integration_pass_through(self):
        d,b,ref=fixture()
        d['solverHints']={'waypointOptions':{'passThrough':[{'frame':11,'bone':'root','minSpeedMps':.1}]}}
        a,r,P,L,ids,Y=solver.solve(d,b,ref,iterations=3)
        self.assertEqual(a['originalAuthorKeys'],d['keys'])
        self.assertEqual(r['waypoint_mode'],'continuous-rotation-spline-v1')
        self.assertFalse(r['waypoints_final']['flags'])
        self.assertIn('waypoints_legacy_seed_metrics',r)
        self.assertIn('waypoint_speed',r['objective_terms_attempt'])
        self.assertEqual(len(P),21)

    def test_unreachable_speed_is_review_required(self):
        d,b,ref=fixture()
        d['solverHints']={'waypointOptions':{'weight':1e-10,'passThrough':[{'frame':11,'bone':'root','minSpeedMps':1000.}]}}
        _,r,_,_,_,_=solver.solve(d,b,ref,iterations=3)
        self.assertIn('WAYPOINT_SPEED_LIMIT',r['flags'])
        self.assertEqual(r['status'],'REVIEW_REQUIRED')

    def test_legacy_has_no_new_terms(self):
        d,b,ref=fixture()
        _,r,_,_,_,_=solver.solve(d,b,ref,iterations=3)
        self.assertNotIn('waypoint_mode',r)
        self.assertNotIn('waypoint_speed',r['objective_terms_attempt'])

    def test_explicit_stop_and_cost(self):
        d,_,_=fixture()
        d['solverHints']={'waypointOptions':{'stops':[{'frame':11,'bone':'root','maxSpeedMps':.01}]}}
        spec=waypoints.prepare(d,np.array([0,10,20]))
        P=np.zeros((21,2,3))
        self.assertFalse(waypoints.report(P,20,spec)['flags'])
        P[:,0,0]=np.arange(21)*.01
        self.assertIn('WAYPOINT_SPEED_LIMIT',waypoints.report(P,20,spec)['flags'])
        t=torch.tensor(P,requires_grad=True,dtype=torch.float64)
        loss=waypoints.cost(t,20,spec);loss.backward()
        self.assertGreater(float(loss.detach()),0)
        self.assertTrue(torch.isfinite(t.grad).all())

if __name__=='__main__': unittest.main()
