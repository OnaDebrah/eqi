import unittest
import numpy as np
from evoquant.stochastic.gbm import log_path,fit_log_increments,lower_bridge_probability

class GBMTest(unittest.TestCase):
    def test_exact_and_aggregation(self):
        path=log_path(1,.08,.2,[0,.25,1],[-1,.5])
        self.assertAlmostEqual(path[1],-.085)
        w=-.5+np.sqrt(.75)*.5
        self.assertAlmostEqual(path[-1],.06+.2*w)
        deterministic=log_path(100,.08,0,[0,.2,1],[9,-4])
        np.testing.assert_allclose(deterministic,np.log(100)+.08*np.array([0,.2,1]))
        batch=log_path(1,.08,.2,[0,1],np.zeros((3,1)))
        self.assertEqual(batch.shape,(3,2))

    def test_irregular_mle_oracle(self):
        dt=np.array([.25,.75]);y=np.array([.01,.07])
        mu,sigma,b=fit_log_increments(y,dt)
        self.assertAlmostEqual(b,.08)
        expected=((-.01)**2/.25+.01**2/.75)/2
        self.assertAlmostEqual(sigma*sigma,expected)
        self.assertAlmostEqual(mu,.08+expected/2)

    def test_bridge_and_units(self):
        p=lower_bridge_probability(.1,.2,0,.2,1)
        self.assertAlmostEqual(float(p),np.exp(-1))
        self.assertEqual(float(lower_bridge_probability(.1,-.1,0,.2,1)),1)
        self.assertEqual(float(lower_bridge_probability(.1,.2,0,0,1)),0)
        self.assertAlmostEqual(float(lower_bridge_probability(1.1,1.2,1,.2,1)),np.exp(-1))
        self.assertAlmostEqual(float(lower_bridge_probability(.1,.2,0,.2/np.sqrt(12),12)),np.exp(-1))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):log_path(0,.08,.2,[0,1],[0])
        with self.assertRaises(ValueError):log_path(1,.08,.2,[0,0],[0])
        with self.assertRaises(ValueError):fit_log_increments([.1],[1])
        with self.assertRaises(ValueError):lower_bridge_probability(.1,.2,0,.2,0)
