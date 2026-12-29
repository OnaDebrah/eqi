import unittest
import numpy as np
from evoquant.strategies.behaviour import prospect_value, probability_weight, adjust_price, sign_policy

class BehaviourTest(unittest.TestCase):
    def test_value(self):
        np.testing.assert_allclose(prospect_value([-4,0,4],.5,.5,2),[-4,0,2])
    def test_weight(self):
        np.testing.assert_allclose(probability_weight([0,.2,1],1),[0,.2,1])
    def test_adjustment(self):
        f,p=adjust_price([1,0,0],.5)
        np.testing.assert_allclose(f,[1,1,1]); np.testing.assert_allclose(p,[.5,.75,.875])
    def test_prefix(self):
        np.testing.assert_allclose(adjust_price([1,2,3],1.2)[1][:2],adjust_price([1,2],1.2)[1])
    def test_policy(self):
        r,t=sign_policy([0,1,3,2],.1)
        np.testing.assert_allclose(r,[1.9,-1]); np.testing.assert_allclose(t,[1,0])
    def test_invalid(self):
        with self.assertRaises(ValueError): adjust_price([1],2)
        with self.assertRaises(ValueError): probability_weight([-1])
