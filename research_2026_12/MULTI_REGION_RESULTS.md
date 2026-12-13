# Multi-region granular DSMF test: results

Protocol locked before the final run: `MULTI_REGION_PROTOCOL.md`. Code:
`multi_region.py`; tests: `test_multi_region.py`; raw per-seed rows,
chosen learning rates, parameter counts, config and seeds:
`results/multi_region_results.json`. Ten seeds, learning rate selected on
validation contexts only from the same three-rate budget for every model,
clean held-out targets. No non-finite runs and no selected run with
validation MSE above 0.05.

The generator is three exact triangular CDFs (compact support, no logistic
component), with separate context variables for each region's mass,
location and width. This is the first test here of context shifting
sensitivity among multiple local regions. It is still one synthetic task.

## Interpolation held-out contexts

MSE mean +/- sd over 10 seeds; region-mass MAE/correlation compare model
`F(edge)` differences over `[-6,-1.5]`, `[-1.5,1.5]`, `[1.5,6]` with the
generator's true bin masses.

| model | params | MSE | region-mass MAE | mass corr |
|---|---:|---:|---:|---:|
| multi-component FiLM | 90 | 0.000423 +/- 0.000180 | 0.007967 | 0.9986 |
| dynamic monotone spline | 100 | 0.002888 +/- 0.000581 | 0.040318 | 0.9744 |
| granular DSMF v1 | 100 | 0.004218 +/- 0.000907 | 0.046886 | 0.9595 |
| single FiLM sigmoid | 20 | 0.016138 +/- 0.003172 | 0.161018 | 0.6093 |
| MLP | 97 | 0.020423 +/- 0.005285 | 0.147215 | 0.6750 |
| static mixture | 10 | 0.032594 +/- 0.005969 | 0.220491 | -0.0434 |

Paired per seed, granular DSMF beat the static mixture, single FiLM and
MLP on 10/10 seeds, beat the dynamic spline on 1/10, and lost to
multi-component FiLM on 10/10 (mean DSMF-minus-baseline MSE +0.003795
against multi-FiLM, +0.001331 against the spline).

## Extrapolation contexts (context sd 2)

| model | params | MSE | region-mass MAE | mass corr |
|---|---:|---:|---:|---:|
| multi-component FiLM | 90 | 0.005369 +/- 0.001986 | 0.036699 | 0.9641 |
| dynamic monotone spline | 100 | 0.012777 +/- 0.003350 | 0.074101 | 0.9353 |
| granular DSMF v1 | 100 | 0.018293 +/- 0.006332 | 0.125050 | 0.8530 |
| single FiLM sigmoid | 20 | 0.047151 +/- 0.008539 | 0.212437 | 0.5930 |
| MLP | 97 | 0.062428 +/- 0.025561 | 0.227586 | 0.5229 |
| static mixture | 10 | 0.063294 +/- 0.007483 | 0.322486 | -0.0022 |

Same ordering and same paired win counts: DSMF 10/10 against static,
single FiLM and MLP; 1/10 against the spline; 0/10 against
multi-component FiLM.

## Reading

Context-controlled local regions clearly do real work here: every
structured dynamic model tracked region mass far better than context-free
or single-transition baselines, and granular DSMF's mass correlation was
0.9595 in interpolation. But weight-only control over a fixed logistic
dictionary was **not** the efficient way to do it on this task. A dynamic
spline with the same 100 parameters did better, and multi-component FiLM,
which can also move and resize its components with context, did much
better with 90. That is the finding; it was not tuned away, and the task
was not redesigned after seeing it.

The MLP's poor showing should not be over-read: 8 hidden units, 9 context
coordinates, 1000 full-batch iterations and the shared tuning budget are
a small, specific regime, not a verdict on MLPs.

## Limits

One synthetic triangular-CDF generator, 10 seeds, linear context maps for
the structured models, fixed DSMF centres/widths, modest location/width
variation, no real data, no network activation study, no Ry experiment,
and no novelty or prior-art conclusion. Learnable or context-dependent
DSMF centres/widths would be a different model, closer to
multi-component FiLM, and would need a fresh predeclared comparison
rather than being claimed from these results.
