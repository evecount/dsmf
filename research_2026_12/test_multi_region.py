import copy
import unittest

import numpy as np

from multi_region import (MODELS, generate, init_models, make_data,
                          pred_grads, triangular_cdf, true_params)


class GeneratorTests(unittest.TestCase):
    def test_triangular_cdf(self):
        self.assertEqual(float(triangular_cdf(-2, 0, 1)), 0.0)
        self.assertAlmostEqual(float(triangular_cdf(0, 0, 1)), 0.5)
        self.assertEqual(float(triangular_cdf(2, 0, 1)), 1.0)

    def test_bounded_monotone_fixed_context(self):
        rng = np.random.default_rng(3)
        x = np.linspace(-7, 7, 701)
        for _ in range(20):
            z = np.repeat(rng.normal(scale=2, size=(1, 9)), len(x), 0)
            y = generate(x, z)
            self.assertTrue(np.all((y >= -1e-12) & (y <= 1+1e-12)))
            self.assertTrue(np.all(np.diff(y) >= -1e-12))

    def test_independent_region_variation(self):
        z = np.zeros((1, 9)); mass0, mu0, h0 = true_params(z)
        for r in range(3):
            zl = z.copy(); zl[0, 3 + r] = 2.0
            _, mu, h = true_params(zl)
            self.assertNotAlmostEqual(float(mu[0, r]), float(mu0[0, r]))
            others = [i for i in range(3) if i != r]
            self.assertTrue(np.allclose(mu[0, others], mu0[0, others]))
            self.assertTrue(np.allclose(h, h0))
            zw = z.copy(); zw[0, 6 + r] = 2.0
            _, mu, h = true_params(zw)
            self.assertNotAlmostEqual(float(h[0, r]), float(h0[0, r]))
            self.assertTrue(np.allclose(h[0, others], h0[0, others]))
            self.assertTrue(np.allclose(mu, mu0))
            zm = z.copy(); zm[0, r] = 2.0
            mass, mu, h = true_params(zm)
            self.assertGreater(float(mass[0, r]), float(mass0[0, r]))
            self.assertTrue(np.allclose(mu, mu0) and np.allclose(h, h0))

    def test_no_leakage_by_construction(self):
        # Context is drawn before and independently of x; same context
        # serves every x in a context block, and z has only the 9 declared
        # mass/location/width coordinates.
        x, z, y, zc = make_data(0)["train"]
        self.assertEqual(z.shape[1], 9)
        self.assertTrue(np.allclose(z[:60], zc[0]))
        self.assertGreater(len(np.unique(x[:60])), 50)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.models = init_models(np.random.default_rng(11))
        rng = np.random.default_rng(12)
        self.x = rng.uniform(-6, 6, 40)
        self.z = rng.normal(size=(40, 9))
        self.y = generate(self.x, self.z)

    def test_parameter_counts(self):
        counts = {n: sum(q.size for q in p) for n, p in self.models.items()}
        self.assertEqual(counts, {"granular_dsmf": 100, "static_mixture": 10,
                                  "film_sigmoid": 20, "multi_film": 90,
                                  "dynamic_spline": 100, "mlp": 97})

    def test_bounds_and_monotonicity_where_claimed(self):
        x = np.linspace(-6, 6, 241)
        z = np.repeat(np.array([[0.5, -1, 2, 1, 0, -1, 0.3, -0.2, 1.0]]), len(x), 0)
        for name in MODELS:
            pred, _ = pred_grads(name, self.models[name], x, z)
            self.assertTrue(np.all((pred >= -1e-12) & (pred <= 1+1e-12)), name)
            if name != "mlp":  # MLP is not constrained monotone
                self.assertTrue(np.all(np.diff(pred) >= -1e-12), name)

    def test_analytic_gradients(self):
        for name in MODELS:
            p = self.models[name]
            _, grads = pred_grads(name, p, self.x, self.z, self.y)
            for i in range(len(p)):
                idx = np.unravel_index(0, p[i].shape)
                vals = []
                for s in (1e-6, -1e-6):
                    q = copy.deepcopy(p); q[i][idx] += s
                    pred, _ = pred_grads(name, q, self.x, self.z)
                    vals.append(np.mean((pred - self.y) ** 2))
                self.assertAlmostEqual(float(grads[i][idx]),
                                       float((vals[0] - vals[1]) / 2e-6),
                                       places=6, msg=f"{name} param {i}")


if __name__ == "__main__":
    unittest.main()
