"""Multi-region granular DSMF test. Protocol: MULTI_REGION_PROTOCOL.md.

Locked before the final run. NumPy only. Usage from this directory:
    python3 multi_region.py
Writes results/multi_region_results.json.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from dsmf_research import CENTRES, WIDTHS, mixture_components, sigmoid, softmax

HERE = Path(__file__).resolve().parent
D, J, H, K, BINS = 9, len(CENTRES), 8, 3, 10
BASE = np.array([-3.0, 0.0, 3.0])
KNOTS = np.linspace(-6.0, 6.0, BINS + 1)
EDGES = np.array([-6.0, -1.5, 1.5, 6.0])
CONFIG = {
    "seeds": list(range(10)), "train_contexts": 60,
    "validation_contexts": 24, "interpolation_contexts": 32,
    "extrapolation_contexts": 32, "points_per_context": 60,
    "x_uniform": [-6, 6], "context_dim": D,
    "context_layout": "3 mass, 3 location, 3 width; independent of x, no target",
    "train_noise_sd": 0.01, "validation_and_heldout_targets": "clean",
    "extrapolation_context_sd": 2.0,
    "generator": "softmax(1.3 z_mass) masses; mu=base+0.6 tanh(z_loc); "
                 "halfwidth=1.1 exp(0.35 tanh(z_width)); exact triangular CDFs",
    "optimizer": "full-batch Adam, 1000 iterations, analytic MSE gradients",
    "tuning": "learning rates [0.01,0.03,0.1] for every model, selected on "
              "validation contexts only; same init per model/seed across rates",
    "region_bins": EDGES.tolist(),
}
MODELS = ["granular_dsmf", "static_mixture", "film_sigmoid",
          "multi_film", "dynamic_spline", "mlp"]


def triangular_cdf(x, mu, h):
    """Exact CDF of a symmetric triangular density on [mu-h, mu+h]."""
    x, mu, h = np.asarray(x, float), np.asarray(mu, float), np.asarray(h, float)
    left = (x - (mu - h)) ** 2 / (2.0 * h ** 2)
    right = 1.0 - ((mu + h) - x) ** 2 / (2.0 * h ** 2)
    return np.where(x <= mu - h, 0.0,
                    np.where(x >= mu + h, 1.0, np.where(x <= mu, left, right)))


def true_params(z):
    z = np.atleast_2d(np.asarray(z, float))
    mass = softmax(1.3 * z[:, :3], axis=1)
    mu = BASE + 0.6 * np.tanh(z[:, 3:6])
    h = 1.1 * np.exp(0.35 * np.tanh(z[:, 6:9]))
    return mass, mu, h


def generate(x, z):
    mass, mu, h = true_params(z)
    return np.sum(mass * triangular_cdf(np.asarray(x, float)[:, None], mu, h), axis=1)


def make_data(seed):
    rng = np.random.default_rng(50000 + seed)
    splits = {}
    for split, nctx, sd in [("train", 60, 1.0), ("validation", 24, 1.0),
                            ("interpolation", 32, 1.0), ("extrapolation", 32, 2.0)]:
        zc = rng.normal(scale=sd, size=(nctx, D))
        z = np.repeat(zc, 60, axis=0)
        x = rng.uniform(-6, 6, size=nctx * 60)
        y = generate(x, z)
        if split == "train":
            y = y + rng.normal(scale=0.01, size=len(y))
        splits[split] = (x, z, y, zc)
    return splits


def init_models(rng):
    return {
        "granular_dsmf": [rng.normal(scale=0.05, size=(D, J)), np.zeros(J)],
        "static_mixture": [np.zeros(J)],
        "film_sigmoid": [rng.normal(scale=0.05, size=(D, 2)),
                         np.array([0.0, np.log(1.5)])],
        "multi_film": [rng.normal(scale=0.05, size=(D, 3 * K)),
                       np.concatenate([np.zeros(K), BASE, np.full(K, np.log(0.7))])],
        "dynamic_spline": [rng.normal(scale=0.05, size=(D, BINS)), np.zeros(BINS)],
        "mlp": [rng.normal(scale=np.sqrt(1.0 / (D + 1)), size=(D + 1, H)),
                np.zeros(H), rng.normal(scale=0.5, size=H), np.zeros(1)],
    }


def spline_components(x):
    x = np.asarray(x, float).reshape(-1, 1)
    return np.clip((x - KNOTS[:-1]) / np.diff(KNOTS), 0.0, 1.0)


def _softmax_linear_grads(z, pi, dpi):
    dl = pi * (dpi - np.sum(dpi * pi, 1, keepdims=True))
    return dl


def pred_grads(name, p, x, z, y=None):
    n = len(x)
    if name in ("granular_dsmf", "dynamic_spline", "static_mixture"):
        S = spline_components(x) if name == "dynamic_spline" else mixture_components(x)
        if name == "static_mixture":
            pi = softmax(p[0]); pred = S @ pi
            if y is None:
                return pred, None
            dpi = S.T @ (2 * (pred - y) / n)
            return pred, [pi * (dpi - np.sum(dpi * pi))]
        pi = softmax(z @ p[0] + p[1], 1); pred = np.sum(pi * S, 1)
        if y is None:
            return pred, None
        dl = _softmax_linear_grads(z, pi, (2 * (pred - y) / n)[:, None] * S)
        return pred, [z.T @ dl, np.sum(dl, 0)]
    if name == "film_sigmoid":
        q = z @ p[0] + p[1]; mu, logs = q[:, 0], q[:, 1]
        u = (x - mu) / np.exp(logs); pred = sigmoid(u)
        if y is None:
            return pred, None
        du = 2 * (pred - y) / n * pred * (1 - pred)
        dq = np.column_stack([-du / np.exp(logs), -du * u])
        return pred, [z.T @ dq, np.sum(dq, 0)]
    if name == "multi_film":
        q = z @ p[0] + p[1]
        pi = softmax(q[:, :K], 1); mu, logs = q[:, K:2 * K], q[:, 2 * K:]
        u = (x[:, None] - mu) / np.exp(logs); S = sigmoid(u)
        pred = np.sum(pi * S, 1)
        if y is None:
            return pred, None
        dy = (2 * (pred - y) / n)[:, None]
        dlogits = _softmax_linear_grads(z, pi, dy * S)
        du = dy * pi * S * (1 - S)
        dq = np.hstack([dlogits, -du / np.exp(logs), -du * u])
        return pred, [z.T @ dq, np.sum(dq, 0)]
    inp = np.column_stack([x / 3.0, z])  # MLP
    hh = np.tanh(inp @ p[0] + p[1]); pred = sigmoid(hh @ p[2] + p[3][0])
    if y is None:
        return pred, None
    d = 2 * (pred - y) / n * pred * (1 - pred)
    dh = (d[:, None] * p[2]) * (1 - hh ** 2)
    return pred, [inp.T @ dh, np.sum(dh, 0), hh.T @ d, np.array([np.sum(d)])]


def train(name, params, x, z, y, lr, iterations=1000):
    params = copy.deepcopy(params)
    m = [np.zeros_like(q) for q in params]; v = [np.zeros_like(q) for q in params]
    for t in range(1, iterations + 1):
        _, grads = pred_grads(name, params, x, z, y)
        for i in range(len(params)):
            m[i] = 0.9 * m[i] + 0.1 * grads[i]
            v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
            params[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return params


def bin_masses(predict, contexts):
    """F(edge) differences over the three region bins, per context."""
    out = []
    for zc in contexts:
        vals = predict(EDGES, np.repeat(zc[None], len(EDGES), 0))
        out.append(np.diff(vals))
    return np.array(out)


def run():
    rows = []
    for seed in CONFIG["seeds"]:
        data = make_data(seed)
        x, z, y, _ = data["train"]
        xv, zv, yv, _ = data["validation"]
        inits = init_models(np.random.default_rng(60000 + seed))
        for name in MODELS:
            best = None
            for lr in (0.01, 0.03, 0.1):
                params = train(name, inits[name], x, z, y, lr)
                pv, _ = pred_grads(name, params, xv, zv)
                vmse = float(np.mean((pv - yv) ** 2)) if np.all(np.isfinite(pv)) else float("inf")
                if best is None or vmse < best[0]:
                    best = (vmse, lr, params)
            vmse, lr, params = best
            row = {"seed": seed, "model": name,
                   "parameters": int(sum(q.size for q in params)),
                   "chosen_lr": lr, "validation_mse": vmse,
                   "nonfinite": bool(not np.all(np.isfinite(np.concatenate(
                       [q.ravel() for q in params])))),
                   "unstable_validation_mse_above_0.05": bool(vmse > 0.05)}
            for split in ("interpolation", "extrapolation"):
                xh, zh, yh, zc = data[split]
                pred, _ = pred_grads(name, params, xh, zh)
                row[f"{split}_mse"] = float(np.mean((pred - yh) ** 2))
                row[f"{split}_mae"] = float(np.mean(np.abs(pred - yh)))
                pm = bin_masses(lambda e, zz, n=name, q=params: pred_grads(n, q, e, zz)[0], zc)
                tm = bin_masses(generate, zc)
                row[f"{split}_region_mass_mae"] = float(np.mean(np.abs(pm - tm)))
                row[f"{split}_region_mass_corr"] = float(
                    np.corrcoef(pm.ravel(), tm.ravel())[0, 1])
            rows.append(row)
            print(seed, name, lr, row["interpolation_mse"], flush=True)
    summary, paired = {}, {}
    for name in MODELS:
        rr = [r for r in rows if r["model"] == name]
        summary[name] = {"parameters": rr[0]["parameters"],
                         "chosen_lrs": [r["chosen_lr"] for r in rr],
                         "nonfinite_runs": int(sum(r["nonfinite"] for r in rr)),
                         "unstable_runs": int(sum(r["unstable_validation_mse_above_0.05"] for r in rr))}
        for split in ("interpolation", "extrapolation"):
            for metric in ("mse", "mae", "region_mass_mae", "region_mass_corr"):
                vals = [r[f"{split}_{metric}"] for r in rr]
                summary[name][f"{split}_{metric}_mean"] = float(np.mean(vals))
                summary[name][f"{split}_{metric}_sd"] = float(np.std(vals, ddof=1))
    dsmf = {r["seed"]: r for r in rows if r["model"] == "granular_dsmf"}
    for name in MODELS:
        if name == "granular_dsmf":
            continue
        paired[name] = {}
        for split in ("interpolation", "extrapolation"):
            diffs = [dsmf[r["seed"]][f"{split}_mse"] - r[f"{split}_mse"]
                     for r in rows if r["model"] == name]
            paired[name][split] = {
                "dsmf_minus_baseline_mse_per_seed": [float(d) for d in diffs],
                "mean": float(np.mean(diffs)),
                "dsmf_wins_of_10": int(sum(d < 0 for d in diffs))}
    return {"config": CONFIG, "runs": rows, "summary": summary,
            "paired_dsmf_minus_baseline": paired}


def main():
    results = run()
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "multi_region_results.json").write_text(
        json.dumps(results, indent=2) + "\n")
    print(json.dumps({"summary": results["summary"],
                      "paired": results["paired_dsmf_minus_baseline"]}, indent=2))


if __name__ == "__main__":
    main()
