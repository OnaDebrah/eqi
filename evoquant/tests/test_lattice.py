import unittest
from math import exp,sqrt,comb
import numpy as np
from evoquant.pricing.lattice import lattice_price,probabilities
from evoquant.pricing.black_scholes import price

class LatticeTest(unittest.TestCase):
    def test_one_step_replication(self):
        # sigma=log(1.2), u=1.2, d=1/1.2, r=log(1.05), K=100.
        u=1.2;d=1/u;r=np.log(1.05);delta=20/(100*(u-d))
        cash=-delta*100*d/1.05
        actual=lattice_price(100,100,np.log(u),1,r,steps=1).price
        self.assertAlmostEqual(actual,delta*100+cash,places=12)
        self.assertAlmostEqual(delta*120+cash*1.05,20,places=12)
        self.assertAlmostEqual(delta*100*d+cash*1.05,0,places=12)

    def test_european_direct_distribution(self):
        for tri in (False,True):
            n=5;half=2*n if tri else n;dt=1/half
            down,up=probabilities(.2,dt,.03,.01)
            expected=exp(-.03)*sum(comb(half,j)*up**j*down**(half-j)*
                max(100*exp((2*j-half)*.2*sqrt(dt))-105,0) for j in range(half+1))
            self.assertAlmostEqual(lattice_price(100,105,.2,1,.03,.01,n,trinomial=tri).price,expected,places=11)

    def test_grouping_and_stopping_dates(self):
        for put in (False,True):
            tri=lattice_price(100,100,.2,1,.05,.03,32,put,True,True).price
            half=lattice_price(100,100,.2,1,.05,.03,64,put,
                               exercise_steps=range(0,65,2)).price
            self.assertAlmostEqual(tri,half,places=11)
            fine=lattice_price(100,100,.2,1,.05,.03,64,put,True).price
            self.assertGreaterEqual(fine+1e-12,tri)

    def test_rights_and_parity(self):
        for tri in (False,True):
            c=lattice_price(100,100,.2,1,.05,steps=128,trinomial=tri).price
            p=lattice_price(100,100,.2,1,.05,steps=128,put=True,trinomial=tri).price
            self.assertAlmostEqual(c-p,100-100*exp(-.05),places=10)
            ac=lattice_price(100,100,.2,1,.05,steps=128,american=True,trinomial=tri).price
            self.assertAlmostEqual(c,ac,places=11)
            bp=lattice_price(100,100,.2,1,.05,steps=128,put=True,trinomial=tri,
                              exercise_steps=[0,32,64,96,128]).price
            ap=lattice_price(100,100,.2,1,.05,steps=128,put=True,american=True,
                              trinomial=tri,record_boundary=True)
            self.assertGreaterEqual(bp+1e-12,p);self.assertGreaterEqual(ap.price+1e-12,bp)
            self.assertTrue(ap.boundary)
            self.assertTrue(all(b[3]<100 for b in ap.boundary))

    def test_limits_and_invalid_steps(self):
        self.assertEqual(lattice_price(90,100,.2,0,put=True).price,10)
        self.assertAlmostEqual(lattice_price(90,100,0,1,.05,put=True,american=True).price,10)
        with self.assertRaises(ValueError):probabilities(.01,1,.2)
        with self.assertRaises(ValueError):lattice_price(100,100,.2,1,steps=0)
        with self.assertRaises(ValueError):lattice_price(100,100,.2,1,exercise_steps=[.5])
        with self.assertRaises(ValueError):lattice_price(100,100,.2,1,american=True,exercise_steps=[1])
        with self.assertRaises(ValueError):lattice_price(100,100,float('nan'),1)

    def test_bsm_accuracy_and_monotonicity(self):
        exact=float(price(100,100,.2,1,.05))
        for tri in (False,True):
            val=lattice_price(100,100,.2,1,.05,steps=512,trinomial=tri).price
            self.assertLess(abs(val-exact),.005)
            low=lattice_price(90,100,.2,1,.05,steps=128,american=True,trinomial=tri).price
            high=lattice_price(110,100,.2,1,.05,steps=128,american=True,trinomial=tri).price
            self.assertLess(low,high)
