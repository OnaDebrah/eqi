import unittest
import numpy as np
from evoquant.pricing.black_scholes import price,greeks,implied_vol,fd_call,hedge_call,call_delta

class BlackScholesTest(unittest.TestCase):
    def test_price_parity_bounds_limits(self):
        self.assertAlmostEqual(float(price(100,100,.2,1,.05)),10.450583572185565,places=11)
        s=np.array([40.,100.,180.])
        c=price(s,100,.3,2,-.01,.02);p=price(s,100,.3,2,-.01,.02,True)
        np.testing.assert_allclose(c-p,s*np.exp(-.04)-100*np.exp(.02),atol=1e-12)
        self.assertTrue(np.all(c>=0))
        self.assertEqual(float(price(90,100,.2,0,put=True)),10)
        self.assertAlmostEqual(float(price(100,100,0,1,.05)),100-100*np.exp(-.05))

    def test_greeks_independent_differences_and_pde(self):
        s,k,v,t,r,q=103.,100.,.24,.7,.03,.01
        for put in (False,True):
            g=greeks(s,k,v,t,r,q,put)
            f=lambda spot,vol,time,rate:float(price(spot,k,vol,time,rate,q,put))
            h=.001
            self.assertAlmostEqual(float(g["delta"]),(f(s+h,v,t,r)-f(s-h,v,t,r))/(2*h),places=7)
            self.assertAlmostEqual(float(g["gamma"]),(f(s+h,v,t,r)-2*f(s,v,t,r)+f(s-h,v,t,r))/h**2,places=6)
            h=1e-5
            self.assertAlmostEqual(float(g["vega"]),(f(s,v+h,t,r)-f(s,v-h,t,r))/(2*h),places=6)
            self.assertAlmostEqual(float(g["theta"]),-(f(s,v,t+h,r)-f(s,v,t-h,r))/(2*h),places=6)
            self.assertAlmostEqual(float(g["rho"]),(f(s,v,t,r+h)-f(s,v,t,r-h))/(2*h),places=6)
            residual=g["theta"]+.5*v*v*s*s*g["gamma"]+(r-q)*s*g["delta"]-r*f(s,v,t,r)
            self.assertLess(abs(float(residual)),1e-11)

    def test_iv_roundtrip_and_domain(self):
        for put in (False,True):
            premium=float(price(105,100,.31,.8,.03,.01,put))
            root=implied_vol(105,100,premium,.8,.03,.01,put)
            self.assertAlmostEqual(root.volatility,.31,places=10)
            self.assertLess(abs(root.residual),1e-9)
        with self.assertRaises(ValueError):implied_vol(100,100,100,1)
        with self.assertRaises(ValueError):implied_vol(100,100,-1,1)
        with self.assertRaises(ValueError):greeks(100,100,0,1)

    def test_fd_convergence(self):
        exact=float(price(100,100,.2,1,.03))
        coarse=fd_call(100,100,.2,1,.03,cells=100,steps=200)
        fine=fd_call(100,100,.2,1,.03,cells=200,steps=800)
        self.assertLess(abs(fine-exact),abs(coarse-exact))
        self.assertLess(abs(fine-exact),.02)

    def test_hedge_matches_cash_ledger(self):
        s=np.array([[100.,102.,97.,110.],[100.,95.,98.,90.]])
        t=np.array([0.,.2,.6,1.]);r=.03;fee=.001;vol=.2
        result=hedge_call(s,t,100,vol,r,fee)
        for row in range(len(s)):
            delta=float(call_delta(s[row,0],100,vol,1.,r))
            cash=float(price(s[row,0],100,vol,1.,r))-delta*s[row,0]-fee*abs(delta)*s[row,0]
            for j in range(1,len(t)):
                cash*=np.exp(r*(t[j]-t[j-1]))
                new=float(call_delta(s[row,j],100,vol,1-t[j],r)) if j<len(t)-1 else 0.
                cash-=(new-delta)*s[row,j]+fee*abs(new-delta)*s[row,j]
                delta=new
            cash-=max(s[row,-1]-100,0)
            self.assertAlmostEqual(float(result["net"][row]),cash,places=11)
        np.testing.assert_allclose(result["gross"]-result["net"],result["cost"],atol=1e-13)
