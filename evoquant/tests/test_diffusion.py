import unittest
import numpy as np
from evoquant.stochastic.diffusion import gbm_step, ou_step, cir_step, gbm_discrete
class DiffusionTests(unittest.TestCase):
    def test_gbm(self):
        self.assertAlmostEqual(gbm_step(1,.05,.3,1,0),np.exp(.005))
    def test_ou(self):
        self.assertAlmostEqual(ou_step(0,2,1,.4,5,0),1-np.exp(-10))
    def test_cir(self):
        x=cir_step(np.zeros(100),1,.04,.4,1,np.random.default_rng(42))
        self.assertTrue(np.all(x>=0))
    def test_milstein(self):
        self.assertAlmostEqual(gbm_discrete(1,.05,.3,1,0,True),1.005)

    def test_shared_transition_examples(self):
        self.assertAlmostEqual(gbm_discrete(2, 0.05, 0.3, 0.25, -0.75), 1.575, places=13)
        self.assertAlmostEqual(gbm_discrete(2, 0.05, 0.3, 0.25, -0.75, True), 1.603125, places=13)
        self.assertAlmostEqual(ou_step(2, 1.2, 1, 0.3, 0.25, -1.5), 1.5457053861357388, places=13)
        self.assertAlmostEqual(gbm_step(2, 0.05, 0.3, 0.25, -1.5), 1.5990299762672742, places=13)
        self.assertAlmostEqual(gbm_discrete(2, 0.05, 0.3, 0.25, 0.375), 2.25, places=13)
        self.assertAlmostEqual(gbm_discrete(2, 0.05, 0.3, 0.25, 0.375, True), 2.24015625, places=13)
        self.assertAlmostEqual(ou_step(2, 1.2, 1, 0.3, 0.25, 0.75), 1.8383746379547072, places=13)
        self.assertAlmostEqual(gbm_step(2, 0.05, 0.3, 0.25, 0.75), 2.240943943747035, places=13)
        self.assertAlmostEqual(gbm_discrete(2, 0.05, 0, 0.25, 0.375), 2.025, places=13)
        self.assertAlmostEqual(gbm_discrete(2, 0.05, 0, 0.25, 0.375, True), 2.025, places=13)
        self.assertAlmostEqual(ou_step(2, 1.2, 1, 0, 0.25, 0.75), 1.7408182206817178, places=13)
        self.assertAlmostEqual(gbm_step(2, 0.05, 0, 0.25, 0.75), 2.025156903081269, places=13)
