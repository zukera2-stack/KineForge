import unittest
import numpy as np
from types import SimpleNamespace
import torque_slew

class SlewTests(unittest.TestCase):
    def test_limit_vector_and_preserve_unactuated_root(self):
        tree=SimpleNamespace(d=9, fixed=False, sl={1:slice(6,9)})
        previous=np.zeros(9); desired=np.r_[np.zeros(6),3.,4.,0.]
        got=torque_slew.limit(tree,desired,previous,2.)
        np.testing.assert_allclose(got,np.r_[np.zeros(6),1.2,1.6,0.])
        self.assertAlmostEqual(torque_slew.peak(tree,got,previous),2.)
    def test_independent_joint_bounds(self):
        tree=SimpleNamespace(d=2,fixed=True,sl={1:slice(0,1),2:slice(1,2)})
        np.testing.assert_allclose(torque_slew.limit(tree,np.array([3.,.5]),np.zeros(2),1.),[1.,.5])
    def test_invalid_rate(self):
        for v in [0,-1,float('nan'),True,'10']:
            with self.assertRaises(ValueError):torque_slew.rate({'maxTorqueRateNmPerS':v})
        self.assertIsNone(torque_slew.rate({}))

if __name__=='__main__':unittest.main()
