import itertools,unittest
import numpy as np
from evoquant.portfolio.multiperiod import grid_plan,path_value,threshold_trade,cash_step
class MultiPeriodTests(unittest.TestCase):
 def test_exhaustive_oracle(self):
  g=np.linspace(-1,1,5);f=np.array([.004,-.002,.003])
  p=grid_plan(f,0,g,change_limit=.5)
  candidates=[w for w in itertools.product(g,repeat=3) if max(abs(np.diff((0,)+w)))<=.5]
  best=max(path_value(np.array(w),f) for w in candidates)
  self.assertAlmostEqual(p.objective,best,14);self.assertLessEqual(p.feasibility_residual,1e-12)
 def test_terminal_penalty(self):
  g=np.linspace(-1,1,21);f=np.array([.004,.003,-.002])
  p=grid_plan(f,0,g,terminal=.003)
  self.assertAlmostEqual(p.objective,path_value(p.path,f,terminal=.003),14)
 def test_threshold(self):
  self.assertAlmostEqual(threshold_trade(.0005,.002,.2,.0002),.2)
  self.assertAlmostEqual(threshold_trade(.001,.002,.2,.0002),.4)
 def test_no_cost_separability(self):
  g=np.linspace(-1,1,21);f=np.array([.004,-.003,.002]);p=grid_plan(f,0,g,cost=0,impact=0,change_limit=2)
  expected=np.array([g[np.argmax(mu*g-.00072*g*g)] for mu in f]);np.testing.assert_array_equal(p.path,expected)
 def test_cash_identity(self):
  h,c=cash_step(np.array([60.,20.]),20.,np.array([-10.,5.]),np.array([.1,-.05]),.15)
  np.testing.assert_allclose(h,[55,23.75]);self.assertAlmostEqual(c,24.85);self.assertAlmostEqual(h.sum()+c,103.6)
 def test_invalid(self):
  with self.assertRaises(ValueError):grid_plan(np.array([np.nan]),0,np.array([-1.,0.,1.]))
  with self.assertRaises(ValueError):grid_plan(np.array([0.]),5,np.array([-1.,0.,1.]))
  with self.assertRaises(ValueError):threshold_trade(0,0,0,0)
 def test_grid_membership_and_bounds(self):
  g=np.linspace(-1,1,21);p=grid_plan(np.array([.1,-.1,.1]),.2,g)
  self.assertTrue(all(x in g for x in p.path));self.assertLessEqual(max(abs(np.diff(np.r_[.2,p.path]))),.4+1e-12)
 def test_batch_matches_scalar(self):
  from evoquant.portfolio.multiperiod import grid_first_batch
  rng=np.random.default_rng(36);g=np.linspace(-1,1,21)
  for h in [1,5,10]:
   f=rng.normal(0,.002,(20,h));previous=rng.choice(g,size=20)
   batch=grid_first_batch(f,previous,g)
   scalar=np.array([grid_plan(x,p,g).path[0] for x,p in zip(f,previous)])
   np.testing.assert_array_equal(batch,scalar)
if __name__=='__main__':unittest.main()
