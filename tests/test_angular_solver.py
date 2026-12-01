import unittest
import solver
from test_waypoint_solver import fixture
import retiming
from test_retiming import fixture as timing_fixture

class AngularSolverTests(unittest.TestCase):
    def test_explicit_hold_passes(self):
        d,b,ref=fixture()
        d['solverHints']={'angularWindows':{'windows':[{'bone':'root','start':5,'end':15,'space':'local','maxSpeedDegS':.01,'maxDriftDeg':.01}]}}
        a,r,*_=solver.solve(d,b,ref,iterations=3)
        self.assertEqual(a['originalAuthorKeys'],d['keys'])
        self.assertIn('angular_windows',r['objective_terms_attempt'])
        self.assertFalse(r['angular_windows_final']['flags'])
    def test_impossible_passage_is_flagged(self):
        d,b,ref=fixture()
        d['solverHints']={'angularWindows':{'weight':1e-10,'windows':[{'bone':'root','start':5,'end':15,'space':'local','minSpeedDegS':10000}]}}
        _,r,*_=solver.solve(d,b,ref,iterations=3)
        self.assertIn('ANGULAR_PASSAGE_SPEED_LIMIT',r['flags'])
        self.assertEqual(r['status'],'REVIEW_REQUIRED')
    def test_legacy_has_no_angular_cost(self):
        d,b,ref=fixture()
        _,r,*_=solver.solve(d,b,ref,iterations=3)
        self.assertNotIn('angular_windows',r['objective_terms_attempt'])
    def test_retime_protects_angular_window(self):
        b,d,opt=timing_fixture()
        d['solverHints']={'angularWindows':{'windows':[{'bone':'root','start':20,'end':30,'space':'world','maxSpeedDegS':100}]}}
        with self.assertRaises(ValueError):retiming.plan(b,d,opt)
