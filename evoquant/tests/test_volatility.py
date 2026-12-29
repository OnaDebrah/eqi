import unittest
import numpy as np
from evoquant.pricing.volatility import (garch_filter,bsm_call,merton_call,
    heston_cf,heston_call,sabr_iv,implied_vol)

class VolatilityTests(unittest.TestCase):
    def test_timing_and_causality(self):
        h=garch_filter([.02,-.01,0],.000002,.08,.9,.0001)
        np.testing.assert_allclose(h,[.0001,.000124,.0001216,.00011144],rtol=1e-13)
        np.testing.assert_array_equal(h[:3],garch_filter([.02,-.01,9],.000002,.08,.9,.0001)[:3])
    def test_domains(self):
        for args in [(0,.1,.8,1),(1,.5,.5,1),(1,-.1,.8,1),(1,.1,.8,0)]:
            with self.assertRaises(ValueError): garch_filter([0],*args)
        with self.assertRaises(ValueError): garch_filter([np.nan],1,.1,.8,1)
        with self.assertRaises(ValueError): sabr_iv(-.01,.01,1,.2,.5,0,.4)
    def test_merton_limit_and_bound(self):
        self.assertAlmostEqual(merton_call(100,100,1,.05,0,.2,0,-.1,.3)[0],10.450583572185565,places=11)
        c,b,n=merton_call(100,110,2,.03,.01,.15,.6,-.1,.2,tol=1e-6)
        fine=merton_call(100,110,2,.03,.01,.15,.6,-.1,.2,tol=1e-12)[0]
        self.assertLessEqual(abs(c-fine),b+1e-12)
        self.assertGreaterEqual(fine,c-1e-12)
    def test_deterministic_variance_limit(self):
        c=heston_call(100,100,1,.05,0,2,.04,0,-.7,.04)
        self.assertAlmostEqual(c,10.450583572185565,places=11)
        c=heston_call(100,100,1,.05,0,2,.09,0,-.7,.04)
        total=.09+(.04-.09)*(1-np.exp(-2))/2
        self.assertAlmostEqual(c,bsm_call(100,100,1,.05,0,np.sqrt(total)),places=12)
    def test_characteristic_identities(self):
        args=(100,1,.03,.01,2,.04,.4,-.7,.04)
        self.assertAlmostEqual(abs(heston_cf(0,*args)-1),0,places=13)
        self.assertAlmostEqual(abs(heston_cf(-1j,*args)-100*np.exp(.02)),0,places=11)
        np.testing.assert_allclose(heston_cf(-np.arange(1,10),*args),np.conj(heston_cf(np.arange(1,10),*args)))
    def test_heston_price_shape_and_quadrature(self):
        k=np.arange(70,131,5)
        c=heston_call(100,k,1,.03,.01,2,.04,.4,-.7,.04)
        fine=heston_call(100,k,1,.03,.01,2,.04,.4,-.7,.04,nodes=512,cutoff=300.)
        np.testing.assert_allclose(c,fine,atol=2e-6,rtol=0)
        self.assertTrue(np.all(np.diff(c)<0))
        self.assertTrue(np.all(np.diff(c,2)>0))
        self.assertTrue(np.all(c>=np.maximum(100*np.exp(-.01)-k*np.exp(-.03),0)))
    def test_implied_vol_round_trip(self):
        for k in [70,100,130]:
            c=float(bsm_call(100,k,1,.03,.01,.3))
            self.assertAlmostEqual(implied_vol(c,100,k,1,.03,.01),.3,places=10)
    def test_sabr_limits(self):
        self.assertAlmostEqual(sabr_iv(.03,.03,1,.2,1,-.4,0),.2)
        atm=sabr_iv(.03,.03,1,.03,.5,-.4,.4)
        for k in [.03*(1-1e-8),.03*(1+1e-8)]:
            self.assertAlmostEqual(sabr_iv(.03,k,1,.03,.5,-.4,.4),atm,places=8)

if __name__=='__main__': unittest.main()
