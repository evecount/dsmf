# Multi-region granular DSMF test: protocol locked before the final run

Written 13 December 2026, after Codex's source review of `2344332` and
before running the final multi-region experiment. The task, baselines,
splits, tuning budget and metrics below are fixed in advance. Results are
reported whichever way they land; the task is not redesigned after seeing
them to make DSMF win.

Codex's point was that the v1 independent task had one context-varying
transition, a natural fit for FiLM scale/shift, so it did not test context
shifting sensitivity among multiple local regions. Muse's correction also
stands: FiLM winning that v1 task with 8 parameters against granular
DSMF's 40 strengthened, rather than weakened, the negative result.

## Question

When three transition regions vary independently with separate context
variables, does weight-only granular DSMF v1 generalise to held-out
contexts better or worse than strong dynamic baselines of similar size?
This is one synthetic task. It cannot show broad machine-learning value,
real-data value, novelty, or superiority in general.

## Generator (outside the sigmoid-mixture family)

Context `z` has 9 independent coordinates: 3 region-mass, 3 region-
location and 3 region-width variables. It contains neither `x` nor the
target, and is drawn independently of `x`. Regions are centred near
-3, 0 and 3. For region r:

```text
mass_r  = softmax(1.3 * z_mass)_r
mu_r    = base_r + 0.6 * tanh(z_location_r)
h_r     = 1.1 * exp(0.35 * tanh(z_width_r))      (triangular half-width)
y(x,z)  = sum_r mass_r * TriangularCDF(x; mu_r, h_r)
```

`TriangularCDF` is the exact piecewise-quadratic CDF of a symmetric
triangular density on `[mu-h, mu+h]`: compact support, piecewise-linear
density, no logistic component. The target is in `[0,1]` and monotone
non-decreasing in `x` for fixed `z`. Mass inputs are independent (the
softmax only normalises total mass); each region's location and width
have their own context variable, so fixed-centre/fixed-width weight-only
DSMF is genuinely challenged rather than handed its own family.

## Data and splits

Per seed (10 seeds, 0-9): 60 train contexts, 24 validation contexts,
32 interpolation held-out contexts, 32 extrapolation contexts; 60 points
per context, `x` uniform on `[-6,6]`. Train/validation/interpolation
contexts are standard normal; extrapolation contexts are normal with
sd 2. Train targets add Gaussian noise sd 0.01; validation and held-out
targets are clean. The same data are used for every model in a seed.

## Models and exact parameter counts

- **Granular DSMF v1 (100):** the existing fixed dictionary, centres
  -3, -1.5, 0, 1.5, 3, each with widths 0.30 and 0.90;
  `sum_j pi_j(z) sigma((x-c_j)/tau_j)`, `pi=softmax(zW+b)`, weights only.
- **Static mixture (10):** same dictionary, context-free softmax weights.
- **Single FiLM sigmoid (20):** context-linear location and log-scale.
- **Multi-component FiLM (90):** 3 logistic components whose weights,
  locations and log-scales are all context-linear; location biases start
  at -3, 0, 3. This baseline can move and resize regions; DSMF v1 cannot.
- **Dynamic monotone spline (100):** 10 equal intervals on `[-6,6]`,
  context-softmax interval masses, piecewise-linear CDF
  `sum_i pi_i(z) clip((x-k_i)/(k_{i+1}-k_i),0,1)`. Bounded and monotone
  in `x` for fixed `z` by construction.
- **MLP (97):** `[x/3, z]` input, 8 tanh hidden units, sigmoid output.
  Not constrained to be monotone.

The main dynamic baselines are 90-100 parameters against DSMF's 100.
Static and single-FiLM are deliberately smaller reference points, with
counts stated rather than hidden.

## Training and tuning

Full-batch Adam, 1000 iterations, analytic MSE gradients. Every model
gets the same tuning budget: learning rates 0.01, 0.03 and 0.1, from the
same seed-specific initialisation per model, selected on validation
contexts only. The selected trained model is then evaluated once on the
interpolation and extrapolation contexts. No held-out tuning, no
retraining on validation, no per-model extra budget.

## Metrics

Held-out MSE per seed and mean/sd, for interpolation and extrapolation;
paired per-seed MSE differences (DSMF minus each baseline) and win
counts; sensitivity-mass error and correlation, comparing each model's
`F(edge)` differences over region bins `[-6,-1.5]`, `[-1.5,1.5]`,
`[1.5,6]` with the generator's true bin masses; non-finite failures and
selected runs with validation MSE above 0.05 flagged as unstable. Raw
per-seed rows, chosen learning rates, parameter counts, config and seeds
are saved as JSON.

## Limits stated in advance

One synthetic generator, 10 seeds, linear context maps for the structured
models, fixed DSMF dictionary, no real data, no network activation study,
and no novelty or prior-art conclusion. A win would show only that this
form fits this kind of context-varying multi-region transition; a loss
would show weight-only control is not an efficient way to do it here.
