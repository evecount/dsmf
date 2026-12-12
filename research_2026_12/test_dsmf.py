import unittest

import numpy as np

from dsmf_research import (CENTRES, WIDTHS, dsmf_g, dsmf_n, dsmf_n_derivative,
                           granular, granular_derivative_x, legacy_default,
                           sigmoid_derivative, slope_matched_k, softmax)
from experiments import crossover


class LegacyTests(unittest.TestCase):
    def test_discontinuity_at_zero(self):
        self.assertAlmostEqual(float(legacy_default(1e-9)[0]), 0.854187, places=5)
        self.assertAlmostEqual(float(legacy_default(0.0)[0]), 0.912936, places=5)

    def test_nonmonotonic_and_narrow(self):
        self.assertGreater(float(legacy_default(1.639)[0]), float(legacy_default(30)[0]))
        self.assertAlmostEqual(float(legacy_default(-30)[0]), 0.750000, places=5)
        self.assertAlmostEqual(float(legacy_default(30)[0]), 0.918035, places=5)

    def test_relu_noop_defaults(self):
        vals, raw = legacy_default(np.linspace(-10, 10, 2001))
        self.assertTrue(np.all(vals == raw))


class DsmfNTests(unittest.TestCase):
    def test_centre_range_monotone(self):
        x = np.linspace(-10, 10, 401)
        self.assertAlmostEqual(float(dsmf_n(0, 8)), 0.5)
        self.assertTrue(np.all((dsmf_n(x, 8) > 0) & (dsmf_n(x, 8) < 1)))
        self.assertTrue(np.all(np.diff(dsmf_n(x, 8)) > 0))

    def test_derivative_finite_difference(self):
        for x in [-5, -1.54, 0, 2, 5]:
            fd = (dsmf_n(x + 1e-6, 8) - dsmf_n(x - 1e-6, 8)) / 2e-6
            self.assertAlmostEqual(float(dsmf_n_derivative(x, 8)), float(fd), places=6)

    def test_a8_numbers(self):
        k = slope_matched_k(8)
        self.assertAlmostEqual(float(dsmf_n_derivative(0, 8)), 0.518657, places=5)
        self.assertAlmostEqual(crossover(8), 1.538695, places=5)
        self.assertAlmostEqual(float(dsmf_n_derivative(3, 8) / (k * sigmoid_derivative(k * 3))), 2.324592, places=5)
        self.assertAlmostEqual(float(dsmf_n_derivative(5, 8) / (k * sigmoid_derivative(k * 5))), 15.821009, places=5)
        # Not more gradient everywhere: below the crossover it has less.
        self.assertLess(float(dsmf_n_derivative(1, 8)), float(k * sigmoid_derivative(k)))

    def test_dsmf_g(self):
        self.assertAlmostEqual(float(dsmf_g(2, 8)), float(2 * dsmf_n(2, 8)))


class GranularTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.W, self.b = rng.normal(size=(3, len(CENTRES))), np.zeros(len(CENTRES))

    def test_dictionary_and_weights(self):
        self.assertEqual(len(CENTRES), 10)
        self.assertTrue(np.all(WIDTHS > 0))
        pi = softmax(np.array([[1.0, -2.0, 0.5]]) @ self.W + self.b, axis=1)
        self.assertAlmostEqual(float(np.sum(pi)), 1.0)
        self.assertTrue(np.all(pi > 0))

    def test_monotone_in_x_with_z_fixed(self):
        x = np.linspace(-8, 8, 321)
        z = np.repeat(np.array([[0.5, -1.0, 2.0]]), len(x), 0)
        self.assertTrue(np.all(np.diff(granular(x, z, self.W, self.b)) >= 0))
        self.assertTrue(np.all(granular_derivative_x(x, z, self.W, self.b) >= 0))


if __name__ == "__main__":
    unittest.main()
