import unittest
import numpy as np
from evoquant.matrix import cholesky, qr_solve, shrink, pca, cg
class MatrixTests(unittest.TestCase):
 def test_cholesky(self):
  a=np.array([[4.,2.],[2.,3.]]); l=cholesky(a); np.testing.assert_allclose(l@l.T,a)
 def test_indefinite(self):
  with self.assertRaises(ValueError): cholesky([[1,2],[2,1]])
 def test_qr(self):
  a=np.array([[1.,0.],[1.,1.],[1.,2.]]); np.testing.assert_allclose(qr_solve(a,[2,5,8]),[2,3])
 def test_rank(self):
  with self.assertRaises(ValueError): qr_solve([[1,1],[2,2]],[1,2])
 def test_shrink(self):
  np.testing.assert_allclose(shrink(np.diag([0,2]),.5),np.diag([.5,1.5]))
 def test_pca(self):
  d,v=pca([[-2,0],[0,0],[2,0]],1); np.testing.assert_allclose(d,[4]); np.testing.assert_allclose(v@v.T,np.diag([1,0]))
 def test_cg(self):
  a=np.array([[4.,2.],[2.,3.]]); x,_=cg(a,[6,5]); np.testing.assert_allclose(x,[1,1]); np.testing.assert_array_equal(cg(a,[0,0])[0],[0,0])
