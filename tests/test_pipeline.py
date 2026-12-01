import copy
import unittest
import numpy as np
from test_tracking_slew import fixture
from test_retiming import fixture as timing_fixture
import pipeline


def settings(opt):
    return {'schema':'kineforge.pipeline.v1','solveOptions':{'iterations':3,'strength':.6,'maxKeyErrorMm':1.},'trackingOptions':opt,'refinementLimits':{'positionM':.001,'angleDeg':.1,'jointVelocityRadS':.1,'rootVelocityMps':.01}}


class PipelineTests(unittest.TestCase):
    def test_supported_replay_passes_and_preserves_input(self):
        b,c,o=fixture(False);o['maxTorqueRateNmPerS']=3.;cfg=settings(o);saved=copy.deepcopy((b,c,cfg))
        r=pipeline.select(b,c,cfg)
        self.assertEqual(r['status'],'PIPELINE_CANDIDATE',r['attempts']);self.assertEqual((b,c,cfg),saved)
        self.assertEqual(r['solved']['originalAuthorKeys'],c['originalAuthorKeys']);self.assertEqual(r['solved']['timeline'],c['timeline'])
        self.assertEqual(r['attempts'][0]['fine']['substeps'],4)
        self.assertLess(r['attempts'][0]['refinement']['angleDeg'],.1)
    def test_rejected_physics_has_no_solved(self):
        b,c,o=fixture(False);o['maxTorqueRateNmPerS']=2.;r=pipeline.select(b,c,settings(o))
        self.assertEqual(r['status'],'REVIEW_REQUIRED');self.assertIsNone(r['solved']);self.assertIn('TARGET_ORIENTATION_DEVIATION',r['attempts'][0]['coarse']['flags'])
    def test_passage_rechecked(self):
        b,c,o=fixture(True);c['solverHints']={'waypointOptions':{'passThrough':[{'frame':11,'bone':'arm','minSpeedMps':1.}]}}
        r=pipeline.select(b,c,settings(o));self.assertIsNone(r['solved']);self.assertIn('WAYPOINT_SPEED_LIMIT',r['attempts'][0]['coarse']['flags'])
    def test_refinement_rejection(self):
        b,c,o=fixture(True);cfg=settings(o);cfg['refinementLimits']['angleDeg']=1e-12
        r=pipeline.select(b,c,cfg);self.assertIsNone(r['solved']);self.assertIn('REFINEMENT_ANGLE_LIMIT',r['attempts'][0]['flags'])
    def test_requires_actuator_caps_and_slew(self):
        b,c,o=fixture(True);del o['maxTorqueRateNmPerS']
        with self.assertRaises(ValueError):pipeline.select(b,c,settings(o))
        b,c,o=fixture(True);del b['jointModels']['arm']['actuatorLimitNm']
        with self.assertRaises(ValueError):pipeline.select(b,c,settings(o))
    def test_protects_support_events(self):
        _,c,o=fixture(False);o['supportSchedule'][0]['startFrame']=8;o['supportSchedule'][0]['endFrameExclusive']=17
        opt={'schema':'kineforge.retime.v1','movableKeys':[]};saved=copy.deepcopy(opt)
        out=pipeline.protect_timing(c,o,opt)
        self.assertEqual(opt,saved);self.assertIn({'start':8,'end':8},out['protectedRanges']);self.assertIn({'start':17,'end':17},out['protectedRanges'])
    def test_retiming_preserves_positions_and_remaps_passage(self):
        import retiming
        b,c,opt=timing_fixture();c['solverHints']={'waypointOptions':{'passThrough':[{'frame':26,'bone':'tip','minSpeedMps':.1}]}}
        plan=retiming.plan(b,c,opt);self.assertEqual(plan['status'],'TIMING_CANDIDATE')
        keys=pipeline.retimed_keys(c,plan,opt);new=plan['keyFrameMap'][1]['newFrame']
        self.assertEqual(keys['keys'][1]['frame'],new);self.assertEqual(keys['keys'][1]['positions'],c['originalAuthorKeys'][1]['positions'])
        self.assertEqual(keys['solverHints']['waypointOptions']['passThrough'][0]['frame'],new)
        self.assertEqual(c['originalAuthorKeys'][1]['frame'],26)
    def test_retiming_rejects_out_of_bounds(self):
        import retiming
        b,c,opt=timing_fixture();plan=retiming.plan(b,c,opt);plan['proposedAuthorKeys'][1]['frame']=90
        with self.assertRaises(ValueError):pipeline.retimed_keys(c,plan,opt)

if __name__=='__main__':unittest.main()
