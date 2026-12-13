# DSMF research package, December 2026

New, separate research work for review. The May 2026 repository files are
untouched; see `PROVENANCE.md`. No novelty, superiority, quantum-advantage,
AGI, or broad machine-learning claim is made here.

## Questions

1. **Legacy:** what does the May default `forward` curve actually do?
2. **DSMF-N:** does a normalised double sigmoid have a sharper centre with
   heavier far tails than a central-slope-matched sigmoid, in a controlled
   plain-SGD gate-recovery test? This is not a network-value test.
3. **Granular DSMF v1:** can separate context learn to move a monotone
   transition's sensitivity between fixed local regions, and how does that
   compare with static and dynamic baselines on held-out contexts?

## Equations

DSMF-N, for `a > 0`, with range `(0,1)`:

```text
g_a(x) = [sigma(a(sigma(x)-1/2)) - sigma(-a/2)] / [sigma(a/2)-sigma(-a/2)]
DSMF-G(x) = x * g_a(x)       (defined; network comparison left as next step)
```

Granular DSMF v1:

```text
F(x,z) = sum_j pi_j(z) * sigma((x-c_j)/tau_j),   pi(z)=softmax(zW+b)
```

Centres are -3, -1.5, 0, 1.5, 3, each with fixed widths 0.30 and 0.90.
Only the context-to-weights parameters train. `x` is the activation input;
`z` is separate context and contains neither `x` nor the target.
Monotonicity is claimed only in `x` with `z` held fixed.

## Run

Python 3 and NumPy only (see `requirements.txt`). From this directory:

```text
python3 -m unittest -v test_dsmf.py test_multi_region.py
python3 experiments.py
python3 multi_region.py
```

Experiments rewrite `results/results.json` and `results/curves.csv` and take
about two minutes, mostly the scalar SGD recovery loops. Seeds, config,
parameter counts and every run are in the JSON. `RESULTS.md` reports only the
actual outputs. `RY_NOTE.md` keeps angle encoding separate. The
multi-region follow-up (three independently context-varying triangular
regions, protocol locked before the final run) is in
`MULTI_REGION_PROTOCOL.md` and `MULTI_REGION_RESULTS.md`, raw data in
`results/multi_region_results.json`; it takes several minutes.

## Prior art to check before any novelty language

Deep Splines and other spline activations, FiLM, KANs, dynamic/context-
conditioned activations, hypernetworks, and logistic mixtures are relevant
comparison families. This package names them as families requiring careful
source checking; it makes no bibliographic or priority claim.
