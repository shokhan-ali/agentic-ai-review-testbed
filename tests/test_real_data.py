import unittest
from math import comb

import numpy as np

from real_data.study1_horizon import fit_logistic, horizon
from real_data.study3_injection import mcnemar_exact, wilson


class RealDataMethods(unittest.TestCase):
    def test_logistic_recovers_parameters(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-2, 10, 20000)
        a, b = 3.0, -0.6
        y = (rng.random(x.size) < 1 / (1 + np.exp(-(a + b * x)))).astype(float)
        est = fit_logistic(x, y, np.ones_like(x))
        self.assertAlmostEqual(est[0], a, delta=0.1)
        self.assertAlmostEqual(est[1], b, delta=0.02)
        self.assertAlmostEqual(horizon(np.array([a, b]), 0.5), 2 ** (-a / b), places=6)

    def test_pass_k_estimator_is_unbiased(self):
        rng = np.random.default_rng(1)
        p, n, k = 0.7, 8, 4
        est = np.mean([comb(c, k) / comb(n, k) for c in rng.binomial(n, p, 200000)])
        self.assertAlmostEqual(est, p ** k, delta=0.003)

    def test_mcnemar_and_wilson(self):
        x = np.array([True] * 30 + [False] * 70)
        y = np.array([False] * 30 + [False] * 70)
        b, c, pval = mcnemar_exact(x, y)
        self.assertEqual((b, c), (30, 0))
        self.assertLess(pval, 1e-8)
        lo, hi = wilson(0, 629)
        self.assertEqual(lo, 0.0)
        self.assertLess(hi, 0.01)


if __name__ == "__main__":
    unittest.main()
