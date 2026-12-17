import unittest
import numpy as np
from dca_core.protocol import rank_threshold, per_class_thresholds, alarm_excess, integer_fp_diagnostic, joint_states, violation_rate

class ProtocolTests(unittest.TestCase):
    def test_finite_boundary(self):
        for alpha, k, n in [(0.001, 1, 999), (0.001, 5, 4999), (0.001, 4, 3999), (0.01, 5, 499)]:
            self.assertTrue(np.isinf(per_class_thresholds(np.zeros((n-1,k)),alpha)).all())
            self.assertTrue(np.isfinite(per_class_thresholds(np.zeros((n,k)),alpha)).all())
    def test_strict_ties_and_infinity(self):
        hit,_=alarm_excess([[1,3],[2,4]],[1,float('inf')]);self.assertEqual(hit.tolist(),[False,True])
    def test_constant_score_offline_budget(self):
        hit,_=integer_fp_diagnostic(np.ones(1000),np.ones(1000,dtype=bool),np.arange(1000),.01)
        self.assertEqual(int(hit.sum()),10)
    def test_joint_states(self):
        x=np.arange(16);a=[(x & (1<<i)) != 0 for i in range(4)]
        np.testing.assert_array_equal(joint_states(*a),np.ones(16,dtype=int))
    def test_violation_strict(self):
        self.assertEqual(violation_rate([.01,.01001,0],.01),1/3)
if __name__ == '__main__':unittest.main()
