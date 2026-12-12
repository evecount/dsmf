"""December 2026 DSMF research formalisations.

This module is new work. It does not modify or import the May 2026 legacy
implementation. The legacy default curve is characterised mathematically in
``legacy_default`` from the equations/defaults read at commit b635714, so the
original files can remain untouched.
"""
from __future__ import annotations

import numpy as np


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    # Stable logistic function.
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)),
                    np.exp(x) / (1.0 + np.exp(x)))


def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1.0 - s)


def legacy_default(x):
    """Mathematical transcription of the May ``forward`` defaults.

    Defaults: alpha=0.5, beta=1, a=b=1, c=0. The May code used a backward
    finite difference with h=1e-5 for the nested-sigmoid slope, multiplied
    it by |x|**(1-alpha) except at x=0 (where the factor is 1), added
    alpha*|cos(theta/2) sin(theta/2)| with theta=pi*base, then applied ReLU.
    ``n_recursion`` does not occur in this forward formula.
    """
    x = np.asarray(x, dtype=float)
    base = sigmoid(sigmoid(x))
    theta = np.pi * base
    rotational = np.abs(np.cos(theta / 2.0) * np.sin(theta / 2.0))
    h = 1e-5
    slope = (base - sigmoid(sigmoid(x - h))) / h
    factor = np.where(x == 0.0, 1.0, np.abs(x) ** 0.5)
    raw = base + 0.5 * rotational + slope * factor
    return np.maximum(raw, 0.0), raw


def dsmf_n(x, a=8.0):
    """Normalised double sigmoid g_a, for a > 0. Range (0, 1)."""
    if a <= 0:
        raise ValueError("a must be positive")
    lo, hi = sigmoid(-a / 2.0), sigmoid(a / 2.0)
    return (sigmoid(a * (sigmoid(x) - 0.5)) - lo) / (hi - lo)


def dsmf_n_derivative(x, a=8.0):
    if a <= 0:
        raise ValueError("a must be positive")
    lo, hi = sigmoid(-a / 2.0), sigmoid(a / 2.0)
    return (a * sigmoid_derivative(a * (sigmoid(x) - 0.5))
            * sigmoid_derivative(x) / (hi - lo))


def dsmf_g(x, a=8.0):
    """DSMF-G = x * g_a(x). Defined here; network value is not tested."""
    return np.asarray(x, dtype=float) * dsmf_n(x, a)


def slope_matched_k(a=8.0):
    """k such that sigma(k*x) has g_a's derivative at zero."""
    return float(4.0 * dsmf_n_derivative(0.0, a))


# Fixed granular dictionary: five regions, one narrow and one wide width each.
CENTRES = np.repeat(np.array([-3.0, -1.5, 0.0, 1.5, 3.0]), 2)
WIDTHS = np.tile(np.array([0.30, 0.90]), 5)


def softmax(v, axis=-1):
    v = v - np.max(v, axis=axis, keepdims=True)
    e = np.exp(v)
    return e / np.sum(e, axis=axis, keepdims=True)


def mixture_components(x):
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    return sigmoid((x - CENTRES) / WIDTHS)


def granular(x, z, W, b):
    """F(x,z)=sum_j pi_j(z) sigma((x-c_j)/tau_j), pi=softmax(zW+b)."""
    pi = softmax(np.asarray(z, dtype=float) @ W + b, axis=1)
    return np.sum(pi * mixture_components(x), axis=1)


def granular_derivative_x(x, z, W, b):
    """Partial derivative in x, with context z held fixed."""
    pi = softmax(np.asarray(z, dtype=float) @ W + b, axis=1)
    s = mixture_components(x)
    return np.sum(pi * s * (1.0 - s) / WIDTHS, axis=1)
