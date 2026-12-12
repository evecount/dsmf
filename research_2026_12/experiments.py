"""Run all December 2026 DSMF experiments and write raw results.

Usage, from this directory:  python3 experiments.py
NumPy only. No result is selected or tuned after seeing outcomes: models
share data, full-batch Adam budget and learning rate in the granular tasks.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from dsmf_research import (CENTRES, WIDTHS, dsmf_n, dsmf_n_derivative,
                           granular, granular_derivative_x, legacy_default,
                           mixture_components, sigmoid, sigmoid_derivative,
                           slope_matched_k, softmax)

HERE = Path(__file__).resolve().parent
SEEDS = [0, 1, 2, 3, 4]
J, D, H = len(CENTRES), 3, 6
CONFIG = {
    "seeds": SEEDS, "train_contexts": 40, "heldout_contexts": 20,
    "points_per_context": 60, "x_uniform": [-6, 6], "context_dim": D,
    "context_distribution": "standard normal, independent of x",
    "train_noise_sd": 0.01, "heldout_targets": "clean",
    "granular_centres": CENTRES.tolist(), "granular_widths": WIDTHS.tolist(),
    "optimizer_granular": "full-batch Adam, lr=0.03, 1200 iterations, all models",
    "gate_recovery": "plain SGD, lr=0.5 (stable, no centre overshoot), MSE to target 1, threshold 0.9, max 100000 steps",
    "tuning": "none per model after outcomes; shared budget is a limitation",
}


def legacy_results():
    grid = np.arange(-10, 10.0005, 0.001)
    vals, raw = legacy_default(grid)
    # Exclude the isolated point at zero when locating the smooth hump.
    mask = np.abs(grid) > 0.01
    i = np.argmax(np.where(mask, vals, -np.inf))
    return {
        "limit_at_0_approx_f_1e-9": float(legacy_default(1e-9)[0]),
        "f_0": float(legacy_default(0.0)[0]),
        "smooth_hump_x_grid": float(grid[i]), "smooth_hump_value": float(vals[i]),
        "f_minus_30": float(legacy_default(-30.0)[0]),
        "f_plus_30": float(legacy_default(30.0)[0]),
        "min_raw_before_relu_on_grid": float(np.min(raw)),
        "relu_noop_on_grid": bool(np.all(vals == raw)),
        "recursion_in_forward": False,
        "note": "n_recursion is absent from the May forward formula (source read, b635714).",
    }


def crossover(a):
    k = slope_matched_k(a)
    f = lambda x: float(dsmf_n_derivative(x, a) - k * sigmoid_derivative(k * x))
    lo, hi = 0.01, 10.0
    if f(lo) > 0 or f(hi) < 0:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return (lo + hi) / 2


def gate_results():
    out = {"characterisation": {}, "recovery": []}
    for a in [2.0, 4.0, 8.0, 16.0]:
        k = slope_matched_k(a)
        out["characterisation"][str(a)] = {
            "central_slope": float(dsmf_n_derivative(0, a)),
            "slope_matched_k": k, "crossover_abs_x": crossover(a),
            "derivative_ratio_vs_slope_matched": {
                str(x): float(dsmf_n_derivative(x, a) / (k * sigmoid_derivative(k * x)))
                for x in [1, 3, 5]},
        }
        functions = {
            "dsmf_n": (lambda x, a=a: float(dsmf_n(x, a)),
                       lambda x, a=a: float(dsmf_n_derivative(x, a))),
            "tail_matched_sigmoid": (lambda x: float(sigmoid(x)),
                                     lambda x: float(sigmoid_derivative(x))),
            "slope_matched_sigmoid": (lambda x, k=k: float(sigmoid(k * x)),
                                      lambda x, k=k: float(k * sigmoid_derivative(k * x))),
        }
        for start in [-3.0, -5.0, -8.0]:
            for name, (fn, dfn) in functions.items():
                x, steps = start, None
                for step in range(100001):
                    if fn(x) >= 0.9:
                        steps = step
                        break
                    x -= 0.5 * 2.0 * (fn(x) - 1.0) * dfn(x)  # plain SGD on MSE
                out["recovery"].append({"a": a, "start": start, "model": name,
                                        "steps_to_0.9": steps, "final_x": x})
    return out


def make_data(task, seed):
    rng = np.random.default_rng(seed)
    splits = {}
    for split, nctx in [("train", 40), ("heldout", 20)]:
        zc = rng.normal(size=(nctx, D))
        z = np.repeat(zc, 60, axis=0)
        x = rng.uniform(-6, 6, size=nctx * 60)
        if task == "recovery_exact_mixture":
            r = np.random.default_rng(20261213)
            W, b = r.normal(scale=1.2, size=(D, J)), r.normal(scale=0.3, size=J)
            y, mu = granular(x, z, W, b), None
        else:  # Independently generated: arctan/tanh CDF-like transition.
            mu = 1.1 * z[:, 0] - 0.8 * z[:, 1] + 0.3 * z[:, 2]
            s = np.exp(-0.1 + 0.45 * z[:, 2] - 0.2 * z[:, 0])
            blend, u = sigmoid(1.5 * z[:, 1]), (x - mu) / s
            y = ((1 - blend) * (0.5 + np.arctan(u) / np.pi)
                 + blend * (0.5 + 0.5 * np.tanh(u / 1.3)))
        if split == "train":
            y = y + rng.normal(scale=0.01, size=len(y))
        splits[split] = (x, z, y, mu, zc)
    return splits


def init_models(rng):
    return {
        "sigmoid": [np.zeros(2)],
        "static_mixture": [np.zeros(J)],
        "granular_dsmf": [rng.normal(scale=0.1, size=(D, J)), np.zeros(J)],
        "film_sigmoid": [rng.normal(scale=0.1, size=(D, 2)), np.zeros(2)],
        "mlp": [rng.normal(scale=0.5, size=(4, H)), np.zeros(H),
                rng.normal(scale=0.5, size=H), np.zeros(1)],
    }


def pred_grads(name, p, x, z, y=None):
    """Prediction and, if y is given, analytic MSE gradients."""
    n = len(x)
    if name == "sigmoid":
        mu, logs = p[0]; u = (x - mu) / np.exp(logs); pred = sigmoid(u)
        if y is None: return pred, None
        du = 2 * (pred - y) / n * pred * (1 - pred)
        return pred, [np.array([np.sum(-du / np.exp(logs)), np.sum(-du * u)])]
    if name in ("static_mixture", "granular_dsmf"):
        S = mixture_components(x)
        pi = softmax(p[0]) if name == "static_mixture" else softmax(z @ p[0] + p[1], 1)
        pred = S @ pi if name == "static_mixture" else np.sum(pi * S, 1)
        if y is None: return pred, None
        dy = 2 * (pred - y) / n
        if name == "static_mixture":
            dpi = S.T @ dy
            return pred, [pi * (dpi - np.sum(dpi * pi))]
        dpi = dy[:, None] * S
        dl = pi * (dpi - np.sum(dpi * pi, 1, keepdims=True))
        return pred, [z.T @ dl, np.sum(dl, 0)]
    if name == "film_sigmoid":
        q = z @ p[0] + p[1]; mu, logs = q[:, 0], q[:, 1]
        u = (x - mu) / np.exp(logs); pred = sigmoid(u)
        if y is None: return pred, None
        du = 2 * (pred - y) / n * pred * (1 - pred)
        dq = np.column_stack([-du / np.exp(logs), -du * u])
        return pred, [z.T @ dq, np.sum(dq, 0)]
    # MLP on [x/3, z], tanh hidden layer, sigmoid output.
    inp = np.column_stack([x / 3.0, z])
    h = np.tanh(inp @ p[0] + p[1]); pred = sigmoid(h @ p[2] + p[3][0])
    if y is None: return pred, None
    d = 2 * (pred - y) / n * pred * (1 - pred)
    dh = (d[:, None] * p[2]) * (1 - h ** 2)
    return pred, [inp.T @ dh, np.sum(dh, 0), h.T @ d, np.array([np.sum(d)])]


def train(name, params, x, z, y, iterations=1200, lr=0.03):
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    for t in range(1, iterations + 1):
        _, grads = pred_grads(name, params, x, z, y)
        for i in range(len(params)):
            m[i] = 0.9 * m[i] + 0.1 * grads[i]
            v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
            params[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return params


def centroid_error(params, contexts):
    grid = np.linspace(-7, 7, 561); cents = []
    for zc in contexts:
        z = np.repeat(zc[None], len(grid), 0)
        d = granular_derivative_x(grid, z, params[0], params[1])
        cents.append(float(np.sum(grid * d) / np.sum(d)))
    mu = 1.1 * contexts[:, 0] - 0.8 * contexts[:, 1] + 0.3 * contexts[:, 2]
    return {"derivative_centroid_mae_vs_true_mu": float(np.mean(np.abs(np.array(cents) - mu))),
            "derivative_centroid_corr_with_true_mu": float(np.corrcoef(cents, mu)[0, 1])}


def granular_results():
    out = {}
    for task in ["recovery_exact_mixture", "independent_arctan_tanh"]:
        rows = []
        for seed in SEEDS:
            data = make_data(task, seed)
            x, z, y, _, _ = data["train"]; xh, zh, yh, _, zc = data["heldout"]
            for name, params in init_models(np.random.default_rng(1000 + seed)).items():
                params = train(name, params, x, z, y)
                pred, _ = pred_grads(name, params, xh, zh)
                row = {"seed": seed, "model": name,
                       "parameters": int(sum(p.size for p in params)),
                       "heldout_mse": float(np.mean((pred - yh) ** 2)),
                       "heldout_mae": float(np.mean(np.abs(pred - yh)))}
                if task.startswith("independent") and name == "granular_dsmf":
                    row.update(centroid_error(params, zc))
                rows.append(row)
        summary = {}
        for name in sorted({r["model"] for r in rows}):
            rr = [r for r in rows if r["model"] == name]
            summary[name] = {
                "parameters": rr[0]["parameters"],
                "heldout_mse_mean": float(np.mean([r["heldout_mse"] for r in rr])),
                "heldout_mse_sd": float(np.std([r["heldout_mse"] for r in rr], ddof=1)),
                "heldout_mae_mean": float(np.mean([r["heldout_mae"] for r in rr])),
            }
            if "derivative_centroid_mae_vs_true_mu" in rr[0]:
                summary[name]["centroid_mae_mean"] = float(np.mean(
                    [r["derivative_centroid_mae_vs_true_mu"] for r in rr]))
                summary[name]["centroid_corr_mean"] = float(np.mean(
                    [r["derivative_centroid_corr_with_true_mu"] for r in rr]))
        out[task] = {"runs": rows, "summary": summary}
    return out


def main():
    results = {"config": CONFIG, "legacy": legacy_results(),
               "dsmf_n": gate_results(), "granular": granular_results()}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    k = slope_matched_k(8.0)
    with open(HERE / "results" / "curves.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["x", "dsmf_n_a8", "dsmf_n_a8_derivative", "sigmoid",
                    "slope_matched_sigmoid", "slope_matched_derivative", "legacy_default"])
        for x in np.arange(-8, 8.05, 0.1):
            w.writerow([f"{x:.1f}", float(dsmf_n(x, 8)), float(dsmf_n_derivative(x, 8)),
                        float(sigmoid(x)), float(sigmoid(k * x)),
                        float(k * sigmoid_derivative(k * x)), float(legacy_default(x)[0])])
    print(json.dumps({"legacy": results["legacy"],
                      "dsmf_n_a8": results["dsmf_n"]["characterisation"]["8.0"],
                      "granular_summaries": {t: v["summary"] for t, v in results["granular"].items()}},
                     indent=2))


if __name__ == "__main__":
    main()
