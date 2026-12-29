import unittest
import numpy as np
from evoquant.portfolio.black_litterman import posterior, simplex_utility

class BlackLittermanTest(unittest.TestCase):
    def setUp(self):
        self.pi=np.array([.04,.06])
        self.v=np.diag([.0004,.0009])
        self.p=np.array([[1.,-1.]])
        self.q=np.array([.01])
        self.o=np.array([[.0013]])

    def test_analytic_and_precision_form(self):
        m,c=posterior(self.pi,self.v,self.p,self.q,self.o)
        np.testing.assert_allclose(m,[.0446153846153846,.0496153846153846],atol=1e-14)
        expected=self.v-np.outer([.0004,-.0009],[.0004,-.0009])/.0026
        np.testing.assert_allclose(c,expected,atol=1e-15)
        precision=np.linalg.inv(self.v)+self.p.T@np.linalg.solve(self.o,self.p)
        direct=np.linalg.solve(precision,np.linalg.solve(self.v,self.pi)+
                               self.p.T@np.linalg.solve(self.o,self.q))
        np.testing.assert_allclose(m,direct,atol=1e-14)
        self.assertGreater(np.linalg.eigvalsh(c).min(),0)
        self.assertGreater(np.linalg.eigvalsh(self.v-c).max(),0)

    def test_view_coordinate_invariance_and_empty(self):
        p=np.array([[1.,-1.],[0,1.]])
        q=np.array([.01,.07]); o=np.diag([.0013,.002])
        a=np.array([[2.,.3],[0,1.]])
        original=posterior(self.pi,self.v,p,q,o)
        changed=posterior(self.pi,self.v,a@p,a@q,a@o@a.T)
        for x,y in zip(original,changed): np.testing.assert_allclose(x,y,atol=1e-14)
        m,c=posterior(self.pi,self.v,np.empty((0,2)),[],np.empty((0,0)))
        np.testing.assert_array_equal(m,self.pi)
        np.testing.assert_array_equal(c,self.v)

    def test_sequential_and_duplicate(self):
        p=np.eye(2); q=np.array([.07,.03]); o=np.diag([.001,.002])
        m,c=posterior(self.pi,self.v,p[:1],q[:1],o[:1,:1])
        seq=posterior(m,c,p[1:],q[1:],o[1:,1:])
        batch=posterior(self.pi,self.v,p,q,o)
        for x,y in zip(seq,batch): np.testing.assert_allclose(x,y,atol=1e-14)
        m,c=posterior(self.pi,self.v,np.vstack([self.p,self.p]),[.01,.01],
                      .0013*np.array([[1,.5],[.5,1]]))
        self.assertTrue(np.isfinite(m).all())
        with self.assertRaises(ValueError):
            posterior(self.pi,self.v,self.p,self.q,[[0.]])
        with self.assertRaises(ValueError):
            posterior(self.pi,[[1,2],[0,1]],self.p,self.q,self.o)

    def test_simplex_analytic_and_kkt(self):
        np.testing.assert_allclose(simplex_utility([.04,.06],np.diag([.04,.09]),2),
                                   [8/13,5/13],atol=1e-12)
        rng=np.random.default_rng(180)
        for _ in range(15):
            a=rng.normal(size=(4,4)); cov=a@a.T+np.eye(4)
            mu=rng.normal(size=4)
            w=simplex_utility(mu,cov,3)
            g=3*cov@w-mu
            self.assertAlmostEqual(w.sum(),1)
            self.assertGreaterEqual(w.min(),0)
            self.assertLess(float(g@w-g.min()),1e-10)
        np.testing.assert_allclose(simplex_utility([1.,0.],np.eye(2),.1),[1,0])
