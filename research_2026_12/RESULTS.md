# Results (actual outputs, seeds 0-4)

Raw runs, config and parameter counts: `results/results.json`.
Curves: `results/curves.csv`. Tests: 9 unittest tests, all passing.

## Legacy May defaults

Mathematical characterisation of the default forward formula read at
`b635714` (the legacy files themselves are untouched):

- Discontinuous at zero: limit about **0.854187**, `f(0)=0.912936`.
- Non-monotonic smooth hump: **0.937880** near `x=1.639`, falling to
  **0.918035** at `x=30`; `f(-30)=0.750000`. Narrow positive range.
- Final ReLU is a no-op under the defaults on the tested grid.
- `n_recursion` is absent from the May `forward` formula.

So a generic network benchmark of legacy `forward` would measure this
accidental composite, not the intended double-sigmoid or granular ideas.

## DSMF-N

For `a=8`: central slope **0.518657**; slope-matched sigmoid `k=2.074629`;
derivative crossover at **|x|=1.538695**. Below the crossover DSMF-N has
slightly less gradient (ratio 0.932 at x=1); above it, more (2.325 at x=3,
15.821 at x=5). The precise property is heavier far tails, not more
gradient everywhere.

Plain SGD (lr 0.5, MSE to target 1, threshold 0.9), `a=8`, steps:

| start | DSMF-N | tail-matched sigmoid | slope-matched sigmoid |
|---:|---:|---:|---:|
| -3 | 98 | 103 | 140 |
| -5 | 906 | 238 | 7,460 |
| -8 | 20,119 | 3,081 | not reached in 100,000 |

Interpretation: DSMF-N recovers much faster than a sigmoid sharpened to the
same central slope, but slower than the ordinary tail-matched sigmoid from
deep saturation. This is a controlled scalar gate test only. Whether the
sharpness/tail trade-off helps a network is untested; a fair DSMF-G versus
SiLU/GELU study is a next step, not claimed here.

## Granular DSMF v1

40 train contexts, 20 held-out contexts, 60 points each, train noise sd
0.01, clean held-out targets, shared full-batch Adam (lr 0.03, 1,200
iterations), no per-model tuning. Held-out MSE, mean +/- sd over 5 seeds:

### (a) Exact-mixture recovery: sanity only, not independent evidence

| model | params | MSE |
|---|---:|---:|
| granular DSMF | 40 | 0.000213 +/- 0.000451 |
| MLP | 37 | 0.002772 +/- 0.000792 |
| FiLM sigmoid | 8 | 0.005084 +/- 0.000855 |
| static mixture | 10 | 0.012224 +/- 0.001606 |
| sigmoid | 2 | 0.012885 +/- 0.001772 |

The generating model is the granular mixture itself, and one seed was much
worse than the others, so this only shows the implementation can often
recover its own family.

### (b) Independent arctan/tanh context-varying transition

Context sets location, scale and arctan/tanh blend; not generated from a
sigmoid mixture.

| model | params | MSE |
|---|---:|---:|
| FiLM sigmoid | 8 | 0.000579 +/- 0.000055 |
| MLP | 37 | 0.000697 +/- 0.000580 |
| granular DSMF | 40 | 0.004394 +/- 0.002161 |
| sigmoid | 2 | 0.035812 +/- 0.007171 |
| static mixture | 10 | 0.036023 +/- 0.007160 |

Granular DSMF clearly beat the context-free baselines, and its derivative
centroid tracked the true context location (MAE 0.197, correlation 0.982),
but it **lost to both dynamic baselines**, including an 8-parameter FiLM
sigmoid. On this task, fixed-centre/fixed-width weight-only control is not
an efficient way to move a transition. That negative result is the finding;
it was not tuned away.

## Limitations

- Two synthetic tasks, five seeds, one shared learning rate and budget.
  Shared settings are transparent but not optimal for every model.
- Granular v1 fixes centres/widths and trains weights only; learnable
  centres, widths, or context-dependent location may behave differently,
  and would need fresh predeclared comparisons.
- The independent task is a single moving transition, which favours
  scale/shift methods; multi-region shape change remains untested.
- No real data, no network activation study, no adaptive-optimizer gate
  test, no Ry experiment, and no novelty/prior-art conclusion.

## Multi-region follow-up

The multi-region test requested in Codex's review is reported separately
in `MULTI_REGION_RESULTS.md`, with its protocol locked in advance in
`MULTI_REGION_PROTOCOL.md`. The v1 results above are preserved exactly;
note FiLM winning v1 with fewer parameters strengthened, not weakened,
that negative result.
