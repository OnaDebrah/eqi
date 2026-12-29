import unittest
import numpy as np
from evoquant.factors import factor_fit, factor_risk


class FactorTests(unittest.TestCase):
    def test_risk_rotation(self):
        b=np.array([[1.,0.],[.5,1.],[0.,1.]])
        c=np.array([[4.,1.],[1.,1.]])
        w=np.array([.5,0,.5])
        self.assertEqual(factor_risk(w,b,c,np.eye(3)),(1.75,.5))
        h=np.array([[2.,1.],[0.,.5]])
        np.testing.assert_allclose(factor_risk(w,b@np.linalg.inv(h),h@c@h.T,np.eye(3)),(1.75,.5))

    def test_exact_fit_and_collinearity(self):
        f=np.array([[0,0],[1,0],[0,1],[1,1],[2,1.]])
        y=np.column_stack((1+2*f[:,0]-f[:,1],3+f[:,1]))
        a,b,e=factor_fit(f,y)
        np.testing.assert_allclose(a,[1,3],atol=1e-12)
        np.testing.assert_allclose(b,[[2,-1],[0,1]],atol=1e-12)
        np.testing.assert_allclose(e,0,atol=1e-12)
        with self.assertRaises(ValueError):
            factor_fit(np.column_stack((f[:,0],2*f[:,0])),y)
