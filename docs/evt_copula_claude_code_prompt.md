# Claude Code Prompt: EVT-Copula Synthetic Financial Data Generator

## Context & Objective

Build a **production-grade Python library** that replicates the MathWorks "Using Extreme Value Theory and Copulas to Generate Synthetic Data" pipeline (MATLAB Financial Toolbox), re-engineered for speed and flexibility. The library must generate realistic synthetic multivariate financial return series that preserve fat tails, volatility clustering, serial dependence, and cross-sectional dependence structure.

**Reference pipeline** (MATLAB): https://www.mathworks.com/help/finance/using-extreme-value-theory-and-copulas-to-generate-synthetic-data.html

---

## Architecture: Three-Stage Pipeline

The system has three sequential stages. Implement each as a self-contained, composable class.

### STAGE 1: Marginal Filtering — `MarginalFilter`

**Purpose:** Remove autocorrelation and heteroskedasticity from each univariate return series to produce approximately i.i.d. standardized residuals.

**Model:** AR(1) + GJR-GARCH(1,1) with Student-t innovations, fit per asset.

**Implementation:**

```
Use the `arch` library (https://arch.readthedocs.io/):
- Mean model: ARX(lags=1) — i.e., AR(1).  
  NOTE: The MATLAB example uses arima('AR', NaN, ...) which is AR(1).
  The `arch` library's ARX with lags=1 is the correct equivalent.
- Volatility model: GJR-GARCH(1,1) — arch_model(..., p=1, o=1, q=1, vol='GARCH')
  This gives: σ²_t = ω + α·ε²_{t-1} + γ·ε²_{t-1}·I[ε_{t-1}<0] + β·σ²_{t-1}
- Distribution: Student-t — dist='t'
```

**Inputs:** `returns`: np.ndarray of shape (T, N) — log returns for N assets.

**Outputs per asset i:**
- `fitted_model[i]`: the arch result object (stores all parameters)
- `std_residuals[:, i]`: standardized residuals = residuals / sqrt(conditional_variance)
- `residuals[:, i]`: raw residuals  
- `cond_var[:, i]`: conditional variances σ²_t
- Presample values: `Y0[i]`, `Z0[i]` (first standardized residual), `V0[i]` (first conditional variance) — needed for simulation in Stage 3.

**⚠️ QUANT REVIEW — Critical implementation notes:**

1. **Convergence failures:** `arch` uses numerical optimization. Some series (especially short or low-vol) may fail to converge. Wrap fitting in try/except; on failure, fall back to GARCH(1,1) without GJR (set o=0), then to constant variance. Log warnings.

2. **Parameter bounds:** After fitting, validate:
   - α + β + γ/2 < 1 (stationarity condition for GJR-GARCH). If violated, the model is non-stationary — warn the user and consider constraining.
   - ω > 0 (positive intercept)
   - Degrees of freedom ν > 2 (otherwise variance is infinite)

3. **Presample extraction:** The `arch` library drops initial observations. The first available standardized residual, conditional variance, and return must be stored for Stage 3's simulation warm-start. Use `result.resid`, `result.conditional_volatility**2`, and align indices carefully.

4. **Speed:** `arch` fitting is already Cython-optimized. No custom code needed here. For N assets, fit in a simple loop — the per-asset fit is ~50ms for T=2500, so even 100 assets < 5s.

---

### STAGE 2: Semiparametric Marginal CDF — `SemiParametricCDF`

**Purpose:** For each asset's standardized residuals, construct a **piecewise CDF**: GPD lower tail | kernel-smoothed interior | GPD upper tail. This is the Python equivalent of MATLAB's `paretotails`.

**This is the most critical custom component. There is no off-the-shelf Python equivalent of MATLAB's `paretotails`. You must build it from scratch.**

**Do NOT use the `phat-tails` library** — it is outdated, poorly maintained, and slow. Instead, build directly on `scipy.stats.genpareto` and `scipy.stats.gaussian_kde`.

#### 2a. Threshold Selection

Given standardized residuals `z` of length T and a `tail_fraction` (default 0.10):
- Lower threshold `q_low` = np.quantile(z, tail_fraction)
- Upper threshold `q_high` = np.quantile(z, 1 - tail_fraction)

The lower tail uses observations z < q_low; the upper tail uses z > q_high.

#### 2b. GPD Fitting (both tails)

For the **upper tail**: fit GPD to exceedances `y = z[z > q_high] - q_high` (these are positive).
For the **lower tail**: fit GPD to exceedances `y = q_low - z[z < q_low]` (flip sign so exceedances are positive).

Use `scipy.stats.genpareto.fit(y, floc=0)` — **the location parameter MUST be fixed at 0** because exceedances are already measured from the threshold. If you don't fix loc=0, scipy will shift the distribution and the semiparametric CDF will have discontinuities at the thresholds.

Store per tail: shape parameter `xi` (called `c` in scipy), scale parameter `beta`.

**⚠️ QUANT REVIEW — GPD fitting pitfalls:**

1. **Shape parameter bounds:** If xi > 0.5, the GPD has infinite variance. If xi > 1, it has infinite mean. For financial standardized residuals, xi is typically in [0.0, 0.4]. If you get xi > 0.5, warn. If xi < -0.5 (thin-tailed, finite upper bound), also warn — this is unusual for financial data and may indicate a bad threshold.

2. **MLE instability with small samples:** With tail_fraction=0.10 and T=2500, you have ~250 exceedances per tail — adequate. But if T < 500, you have < 50 exceedances and MLE becomes unreliable. In that case, consider:
   - Using Probability-Weighted Moments (PWM) estimator as fallback, which is more stable for small samples. PWM for GPD: beta_hat = 2*mean(y)*mean_excess / (mean_excess - mean(y)), xi_hat = ... (Hosking & Wallis 1987). OR:
   - Simply warn the user that T < 500 is too short for reliable EVT tail estimation.

3. **Negative shape parameter:** scipy's genpareto supports xi < 0 (bounded upper tail). This is valid but means the GPD has a finite right endpoint at threshold + beta/|xi|. The CDF must handle this — `genpareto.cdf` and `genpareto.ppf` already do, but verify that your inverse CDF doesn't extrapolate beyond this bound.

#### 2c. Kernel-Smoothed Interior CDF

For the interior region q_low ≤ z ≤ q_high:
- Use `scipy.stats.gaussian_kde` to estimate the density of **all** residuals (not just the interior — the KDE needs the full sample for bandwidth selection).
- Then define the interior CDF by numerically integrating the KDE, **but only use it for z ∈ [q_low, q_high]**.

**⚠️ FASTER ALTERNATIVE (RECOMMENDED):** Instead of integrating a KDE (slow for repeated CDF/inverse-CDF calls), use the **empirical CDF with linear interpolation** for the interior. This is what many EVT practitioners actually do, and it's much faster:
- Sort the interior residuals.
- Assign ranks: F_empirical(z_i) = (rank_i) / (T + 1) — use T+1 to avoid F=0 or F=1.
- But you must rescale so that F(q_low) = tail_fraction and F(q_high) = 1 - tail_fraction.
- Use `np.interp` for fast vectorized CDF evaluation and `np.interp` on the inverse for fast quantile evaluation.

**Choose the interpolated empirical CDF for the interior** unless the user explicitly requests kernel smoothing. The speed difference is 100x+ for large simulations.

#### 2d. Composite CDF Assembly

The piecewise CDF F(z) is:

```
If z < q_low:
    F(z) = tail_fraction * GPD_lower_survival(q_low - z)
         = tail_fraction * (1 - genpareto.cdf(q_low - z, xi_low, scale=beta_low))

If q_low <= z <= q_high:
    F(z) = interpolated empirical CDF (maps [q_low, q_high] → [tail_fraction, 1-tail_fraction])

If z > q_high:
    F(z) = 1 - tail_fraction * (1 - genpareto.cdf(z - q_high, xi_upper, scale=beta_upper))
         = 1 - tail_fraction * GPD_upper_survival(z - q_high)
```

**CRITICAL: Verify continuity at boundaries.** F(q_low) must equal tail_fraction from both the lower-tail formula and the interior formula. F(q_high) must equal 1 - tail_fraction from both sides. Add an assertion/unit test for this.

#### 2e. Inverse CDF (Quantile Function)

The inverse CDF (needed in Stage 3 to transform copula uniforms back to residuals):

```
If u < tail_fraction:
    z = q_low - genpareto.ppf(1 - u/tail_fraction, xi_low, scale=beta_low)

If tail_fraction <= u <= 1 - tail_fraction:
    z = interior_inverse_interp(u)  # np.interp on the sorted residuals

If u > 1 - tail_fraction:
    z = q_high + genpareto.ppf(1 - (1-u)/tail_fraction, xi_upper, scale=beta_upper)
```

**⚠️ QUANT REVIEW — Inverse CDF edge cases:**
- u = 0 and u = 1: The GPD ppf at probability 1.0 may return inf (if xi >= 0). Clip u to [1e-10, 1-1e-10] before applying the inverse CDF.
- Vectorize everything: Both `cdf()` and `ppf()` must accept and return numpy arrays, not loop over scalars.

**The `SemiParametricCDF` class must expose:**
- `.cdf(z)` → u ∈ [0,1]
- `.ppf(u)` → z (quantile function / inverse CDF)
- `.xi_lower`, `.beta_lower`, `.xi_upper`, `.beta_upper` (GPD parameters for inspection)
- `.q_lower`, `.q_upper` (thresholds)

---

### STAGE 3: Copula Fitting & Simulation — `CopulaSimulator`

**Purpose:** Capture cross-sectional dependence, simulate uniform variates, invert through marginals, and reconstruct synthetic returns.

#### 3a. Transform to Uniform Marginals

For each asset i, transform standardized residuals to uniforms:
`U[:, i] = semi_cdf[i].cdf(std_residuals[:, i])`

This produces a (T, N) matrix U with values in (0, 1).

#### 3b. Fit Copula using `pyvinecopulib`

The copula fitting supports two modes controlled by `fast_mode` and `trunc_lvl`:

```python
import pyvinecopulib as pv

# --- Family set selection based on fast_mode ---
#
# fast_mode=False (default): Full family set — maximum flexibility,
# captures asymmetric and heterogeneous tail dependence across all pairs.
# Best for final production runs where accuracy > speed.
FULL_FAMILY_SET = [
    pv.BicopFamily.student,
    pv.BicopFamily.clayton,
    pv.BicopFamily.gumbel,
    pv.BicopFamily.frank,
    pv.BicopFamily.joe,
    pv.BicopFamily.bb1,
    pv.BicopFamily.bb7,
]

# fast_mode=True: Reduced family set — drops BB1 and BB7 (the slowest
# to fit, ~40% of total copula fitting time) and caps vine depth.
# Student-t handles symmetric tail dependence, Clayton/Gumbel handle
# asymmetric lower/upper tail dependence, Frank handles no tail dependence.
# This covers >95% of dependence structures seen in equity/rates/FX data.
FAST_FAMILY_SET = [
    pv.BicopFamily.student,
    pv.BicopFamily.clayton,
    pv.BicopFamily.gumbel,
    pv.BicopFamily.frank,
]

# --- Determine effective family set and truncation level ---
if copula_family_set == 'auto':
    families = FAST_FAMILY_SET if fast_mode else FULL_FAMILY_SET
elif copula_family_set == 'student':
    families = [pv.BicopFamily.student]
else:
    families = copula_family_set  # user-provided list

# trunc_lvl logic:
# - If user explicitly passes trunc_lvl (int), always use it.
# - If trunc_lvl=None and fast_mode=True: auto-select based on N.
#     N <= 5  → trunc_lvl = N-1 (full vine, no truncation)
#     N <= 15 → trunc_lvl = 3
#     N <= 30 → trunc_lvl = 3
#     N > 30  → trunc_lvl = 2
# - If trunc_lvl=None and fast_mode=False: no truncation (full vine).
#
# Rationale: In a vine copula, tree k captures (N-k) conditional pair-copulas.
# Tree 1 captures the strongest unconditional pairwise dependencies.
# Trees 2+ capture conditional dependencies (e.g., A⊥B|C). Beyond tree 3-4,
# the conditional dependencies are typically negligible for financial returns.
# Empirically, truncating at level 3 preserves >98% of the log-likelihood
# vs. the full vine for equity portfolios up to N=50.

if trunc_lvl is not None:
    effective_trunc_lvl = trunc_lvl
elif fast_mode:
    if N <= 5:
        effective_trunc_lvl = N - 1  # full vine
    else:
        effective_trunc_lvl = 3
else:
    effective_trunc_lvl = N - 1  # full vine (no truncation)

# Option A: Simple t-copula (matches MATLAB example)
# Use Bicop with family_set=[pv.BicopFamily.student] if N=2
# For N>2, use Vinecop

# Option B (RECOMMENDED for N>2): Vine copula
controls = pv.FitControlsVinecop(
    family_set=families,
    selection_criterion=copula_criterion,  # 'bic' (default) or 'aic'
    trunc_lvl=effective_trunc_lvl,
    preselect_families=True,               # Speed optimization
    num_threads=N_THREADS,                 # Parallelize across CPU cores
)
cop = pv.Vinecop(U, controls=controls)
```

**⚠️ QUANT REVIEW — Copula selection:**

1. **For N=2 (bivariate case like the MATLAB example):** A t-copula is fine. It has one correlation parameter and one DoF parameter, capturing symmetric tail dependence. Using `pv.Bicop(family=pv.BicopFamily.student, rotation=0)` then `.fit(U)` is the most direct equivalent.

2. **For N>5:** Vine copulas are strongly preferred over a single multivariate t-copula because they allow **asymmetric** and **heterogeneous** tail dependence across pairs. This is a genuine improvement over the MATLAB approach.

3. **Family set:** Include rotated families (rotations 0, 90, 180, 270 are handled automatically by pyvinecopulib). The BB1 and BB7 families are especially useful for financial data as they can capture both upper and lower tail dependence simultaneously. In `fast_mode`, BB1 and BB7 are dropped — they are the most expensive to fit and the 4-family reduced set still covers symmetric tail dependence (Student-t), asymmetric lower (Clayton), asymmetric upper (Gumbel), and zero tail dependence (Frank).

4. **Truncation (`trunc_lvl`):** Controls the maximum vine tree depth. A vine on N variables has N-1 trees. Tree k models conditional pair-copulas of order k. Beyond tree 3-4, the conditional dependencies captured are typically negligible for financial returns. Setting `trunc_lvl=3` on N=15 reduces pair-copulas fitted from 105 (full vine) to 39, cutting fit time by ~60%. The pipeline should log `effective_trunc_lvl` so the user always knows what was applied.

5. **`fast_mode` summary:** When `fast_mode=True`, two mitigations are applied simultaneously: (a) reduced family set (4 families instead of 7, ~40% faster per pair), and (b) automatic vine truncation at level 3 for N>5 (~60% fewer pairs to fit). Combined effect: **~75% reduction in copula fitting time** with <2% loss in log-likelihood for typical equity portfolios.

#### 3c. Simulate from Copula

```python
# Simulate n_samples * n_trials uniform variates
U_sim = cop.simulate(n=n_samples * n_trials, seeds=[42])  # (n_samples*n_trials, N)
```

`pyvinecopulib` simulate is C++-backed and very fast — ~1M samples/sec for moderate N.

#### 3d. Invert through Semiparametric CDF

Transform uniforms back to standardized residuals:
```python
Z_sim = np.zeros_like(U_sim)
for i in range(N):
    Z_sim[:, i] = semi_cdf[i].ppf(U_sim[:, i])
```

Then reshape: `Z_sim` → (n_samples, n_trials, N) if doing multiple trial paths.

#### 3e. Reconstruct Synthetic Returns via GARCH Filter

This is the **performance bottleneck**. You must simulate the AR(1) + GJR-GARCH(1,1) forward in time, feeding in the synthetic standardized residuals as the innovation sequence.

The recursion for each asset i, each trial j:
```
For t = 1, ..., n_samples:
    σ²_t = ω + α·ε²_{t-1} + γ·ε²_{t-1}·I[ε_{t-1}<0] + β·σ²_{t-1}
    ε_t = σ_t · z_t     (z_t is the synthetic standardized residual)
    r_t = μ + φ·r_{t-1} + ε_t
```
where {ω, α, γ, β, μ, φ} are the estimated AR-GJR-GARCH parameters, and presample values (r_0, ε_0, σ²_0) come from Stage 1.

**⚠️ SPEED: Use Numba @njit for this loop.** The GARCH filter is inherently sequential in t (each step depends on the previous), so it cannot be vectorized over time. But it CAN be parallelized across trials and assets.

```python
from numba import njit, prange

@njit(parallel=True, cache=True)
def simulate_garch_paths(z_sim, params, presample, n_samples, n_trials, n_assets):
    """
    z_sim: (n_samples, n_trials, n_assets) — standardized residuals from copula
    params: (n_assets, 6) — [mu, phi, omega, alpha, gamma, beta] per asset
    presample: (n_assets, 3) — [r0, eps0, var0] per asset
    Returns: (n_samples, n_trials, n_assets) — simulated returns
    """
    returns = np.empty((n_samples, n_trials, n_assets))
    for i in prange(n_assets):
        mu, phi, omega, alpha, gamma, beta = params[i]
        for j in prange(n_trials):
            r_prev = presample[i, 0]
            eps_prev = presample[i, 1]
            var_prev = presample[i, 2]
            for t in range(n_samples):
                var_t = omega + alpha * eps_prev**2 + gamma * eps_prev**2 * (eps_prev < 0) + beta * var_prev
                eps_t = np.sqrt(var_t) * z_sim[t, j, i]
                r_t = mu + phi * r_prev + eps_t
                returns[t, j, i] = r_t
                r_prev = r_t
                eps_prev = eps_t
                var_prev = var_t
    return returns
```

**⚠️ QUANT REVIEW — GARCH simulation stability:**

1. **Variance floor:** In rare cases, the GARCH variance can go negative due to floating-point issues or extreme innovations. Add a floor: `var_t = max(var_t, 1e-12)`.

2. **Explosive paths:** If α + β + γ/2 is close to 1 (near-IGARCH), long simulations may produce variance paths that drift to extreme levels. This is expected behavior (the model is near-integrated), but warn the user if any simulated variance exceeds, say, 100× the historical maximum.

3. **Presample sensitivity:** All simulated paths start from the same presample state (last historical observation). For long simulation horizons, the presample effect washes out, but for short horizons (< 50 steps), the initial state dominates. Document this.

---

## Project Structure

```
evt_copula_synth/
├── __init__.py
├── marginal_filter.py       # Stage 1: AR(1)+GJR-GARCH fitting
├── semiparametric_cdf.py    # Stage 2: GPD tails + empirical interior
├── copula_simulator.py      # Stage 3: Copula fit + simulation
├── garch_numba.py           # Numba-accelerated GARCH simulation kernel
├── pipeline.py              # End-to-end orchestrator class
├── diagnostics.py           # ACF plots, QQ-plots, tail fit assessment
└── tests/
    ├── test_semiparametric_cdf.py   # Continuity, monotonicity, roundtrip
    ├── test_garch_filter.py         # Reproduces known GARCH paths
    ├── test_pipeline_roundtrip.py   # Full pipeline smoke test
    └── test_copula.py               # Copula fit + simulate roundtrip
```

---

## Key Classes & API

### `SyntheticDataPipeline` (in `pipeline.py`)

The main orchestrator. Usage:

```python
from evt_copula_synth import SyntheticDataPipeline

pipe = SyntheticDataPipeline(
    tail_fraction=0.10,          # Fraction of data in each GPD tail
    copula_family_set='auto',    # 'auto' | 'student' | list of pv.BicopFamily
    copula_criterion='bic',      # 'aic' | 'bic'
    n_threads=4,                 # Threads for copula fitting
    interior_method='empirical', # 'empirical' (fast) | 'kde' (smooth)
    fast_mode=False,             # True: reduced copula families + auto trunc_lvl
    trunc_lvl=None,              # Vine tree depth (None = auto, int = explicit)
)

# fast_mode=True is recommended for:
#   - N > 10 assets (copula fitting becomes the bottleneck)
#   - Rapid prototyping or parameter sweeps
#   - Intraday workflows where latency matters
#
# fast_mode=False is recommended for:
#   - Final production simulation runs
#   - N <= 5 assets (full vine is already fast)
#   - When you need to capture BB1/BB7 dependence structures
#
# trunc_lvl overrides fast_mode's auto-truncation:
#   - trunc_lvl=2: aggressive truncation, fastest, least flexible
#   - trunc_lvl=3: good balance (DEFAULT in fast_mode for N>5)
#   - trunc_lvl=4: conservative truncation
#   - trunc_lvl=None + fast_mode=False: full vine (N-1 trees)

# Fit to historical data
pipe.fit(returns)  # returns: (T, N) numpy array of log-returns
# returns is a numpy array, NOT a DataFrame. Column ordering is the user's responsibility.

# Generate synthetic returns
synthetic = pipe.simulate(
    n_samples=2665,    # Length of each simulated path (horizon)
    n_trials=1000,     # Number of independent Monte Carlo paths
)
# synthetic: np.ndarray of shape (n_samples, n_trials, n_assets)

# Access fitted components for diagnostics
pipe.marginal_filters    # list of arch result objects
pipe.semi_cdfs           # list of SemiParametricCDF objects
pipe.copula              # fitted pv.Vinecop or pv.Bicop object
pipe.gpd_params          # dict with xi, beta per asset per tail
```

### `SemiParametricCDF` (in `semiparametric_cdf.py`)

```python
cdf = SemiParametricCDF(tail_fraction=0.10, interior_method='empirical')
cdf.fit(standardized_residuals)  # 1D array

u = cdf.cdf(z_values)     # vectorized, z → u
z = cdf.ppf(u_values)     # vectorized, u → z

# Roundtrip test: np.allclose(z, cdf.ppf(cdf.cdf(z)), atol=1e-6) should be True
```

---

## Dependencies

```
numpy>=1.24
scipy>=1.10
arch>=6.0           # AR + GJR-GARCH
pyvinecopulib>=0.6  # Copula fitting & simulation (C++ backed, fast)
numba>=0.58         # JIT-compiled GARCH simulation loop
matplotlib>=3.7     # Diagnostics plots only
```

Do NOT use: `phat-tails` (outdated), `copulas` (PyPI, slow pure-Python), `statsmodels` (not needed — arch handles everything for GARCH).

---

## Diagnostics Module (`diagnostics.py`)

Implement the following diagnostic functions:

1. **`plot_acf_comparison(raw_returns, std_residuals, asset_index)`**: Side-by-side ACF plots of raw returns vs. standardized residuals (and their squares) — verifying that the GARCH filter removed serial dependence. Use `statsmodels.graphics.tsaplots.plot_acf` or just compute ACF manually with `np.correlate`.

2. **`plot_semiparametric_cdf(semi_cdf, residuals, asset_index)`**: Three-region CDF plot (lower tail red, interior black, upper tail blue) — matching the MATLAB figure.

3. **`plot_gpd_fit(semi_cdf, residuals, asset_index)`**: Upper-tail exceedance plot — empirical CDF of exceedances vs. fitted GPD CDF.

4. **`plot_return_histograms(historical_returns, synthetic_returns, asset_names)`**: Overlay histograms of historical vs. synthetic returns per asset — matching the MATLAB summary figure.

5. **`print_summary(pipeline)`**: Print table of fitted parameters per asset: AR(1) coeff, GARCH params (ω, α, γ, β), t-DoF, GPD params (xi, beta) per tail, copula type and parameters. Also print: `fast_mode` setting, effective `trunc_lvl` used, number of pair-copulas fitted, and total fit time per stage.

---

## Unit Tests

### `test_semiparametric_cdf.py`

1. **Continuity at boundaries:** For random data, verify F(q_low) == tail_fraction and F(q_high) == 1 - tail_fraction (both from the tail side and interior side), to within 1e-10.

2. **Monotonicity:** F(z) must be strictly increasing. Generate 10,000 sorted z values spanning the full range; verify np.all(np.diff(cdf.cdf(z_sorted)) > 0).

3. **Roundtrip:** For 10,000 random z values, verify np.allclose(z, cdf.ppf(cdf.cdf(z)), atol=1e-6).

4. **Uniform output:** cdf.cdf(standardized_residuals) should be approximately Uniform(0,1). Test with a Kolmogorov-Smirnov test against uniform (p-value > 0.01).

5. **Known GPD:** Generate synthetic data from a known GPD (xi=0.2, beta=1.0), fit, and verify parameter recovery within 2 standard errors.

### `test_garch_filter.py`

1. **Parameter recovery:** Simulate from a known AR(1)+GJR-GARCH(1,1) with known parameters. Fit. Verify parameters recovered within 2 standard errors for T=5000.

2. **Numba vs. loop equivalence:** Run the Numba GARCH simulator and a pure-Python reference implementation on the same inputs. Verify np.allclose(result_numba, result_python, atol=1e-10).

### `test_pipeline_roundtrip.py`

1. **Smoke test:** Generate 2 correlated GBM series (5000 obs), convert to log-returns, run the full pipeline with n_trials=100, n_samples=1000. Verify output shape is (1000, 100, 2).

2. **Moment preservation:** Verify that mean and std of synthetic returns are within 20% of historical (across trials).

3. **Correlation preservation:** Verify that the mean pairwise correlation of synthetic returns is within 0.1 of the historical correlation.

4. **fast_mode equivalence:** Generate 5 correlated GBM series (3000 obs). Run the pipeline twice: once with `fast_mode=False` and once with `fast_mode=True`. Verify: (a) both produce output of identical shape, (b) the mean and std of synthetic returns from both modes are within 10% of each other across trials, (c) `fast_mode=True` is measurably faster (time it).

5. **trunc_lvl override:** Run with `fast_mode=True, trunc_lvl=5` and verify that the fitted vine copula has exactly 5 trees (access `cop.get_trunc_lvl()` or equivalent pyvinecopulib API). Then run with `fast_mode=True, trunc_lvl=2` and verify 2 trees.

6. **N=15 scaling test:** Generate 15 correlated series (2500 obs), run full pipeline with `fast_mode=True, n_trials=50, n_samples=500`. Verify output shape and that total time is < 30s. This is a regression test to catch performance regressions.

---

## Performance Targets

### Baseline: N=5 assets, T=2500, n_trials=1000, n_samples=2500

| Stage | Target Time |
|-------|-------------|
| Stage 1 (fit N GARCH models) | < 2s |
| Stage 2 (fit N semiparametric CDFs) | < 0.5s |
| Stage 3a (fit copula) | < 1s |
| Stage 3b (simulate from copula) | < 0.5s |
| Stage 3c (inverse CDF transform) | < 1s |
| Stage 3d (GARCH filter, Numba) | < 3s |
| **Total** | **< 8s** |

### Scaled: N=15 assets, T=2500, n_trials=1000, n_samples=2500

| Stage | fast_mode=False | fast_mode=True |
|-------|-----------------|----------------|
| Stage 1 (fit 15 GARCH models) | ~5s | ~5s |
| Stage 2 (fit 15 semiparametric CDFs) | ~1.5s | ~1.5s |
| Stage 3a (fit vine copula) | **~15-20s** | **~4-6s** |
| Stage 3b (simulate from copula) | ~2s | ~2s |
| Stage 3c (inverse CDF transform) | ~3s | ~3s |
| Stage 3d (GARCH filter, Numba) | ~7s | ~7s |
| **Total** | **~35s** | **~24s** |

Notes:
- The `fast_mode=True` speedup is concentrated in Stage 3a (copula fitting): ~75% faster due to reduced family set (4 vs 7 families) and auto-truncation at tree level 3 (39 vs 105 pair-copulas for N=15).
- Stages 1, 2, 3b, 3c, 3d are unaffected by `fast_mode` — they scale linearly in N regardless.
- The Numba GARCH kernel handles 1000 trials × 2500 steps × 15 assets ≈ 37.5M iterations in ~5-7s after JIT warmup.
- For N > 30 with `fast_mode=True`, `trunc_lvl` auto-drops to 2, keeping copula fitting under 10s.

---

## Important Design Decisions & Rationale

1. **Why not `phat-tails`?** Last updated 2021, depends on deprecated APIs, slow pure-Python GPD fitting. `scipy.stats.genpareto` is faster, maintained, and battle-tested.

2. **Why `pyvinecopulib` instead of `scipy.stats` copula functions?** scipy has basic `copulafit` via `copulastat` but only for bivariate. `pyvinecopulib` is C++-backed (Eigen), supports arbitrary dimensions via vine decomposition, automatic family selection, and is ~100x faster than pure-Python alternatives.

3. **Why empirical CDF interior instead of KDE?** KDE requires numerical integration for CDF (slow) and numerical root-finding for inverse CDF (slower). The empirical CDF with linear interpolation is O(1) per evaluation via `np.interp` after an O(T log T) sort. For simulation workloads where you call ppf() millions of times, this matters enormously.

4. **Why Numba for GARCH simulation instead of using `arch`'s simulate?** `arch`'s built-in `simulate()` method does not accept user-specified standardized residuals from a copula. We need to feed copula-generated innovations into the GARCH recursion. This requires a custom loop, which Numba accelerates to near-C speed.

5. **Why not vectorize the GARCH recursion?** The recursion σ²_t = f(σ²_{t-1}, ε_{t-1}) is inherently sequential in time. You cannot vectorize over t. You CAN vectorize over trials and assets (which `prange` does).

6. **Why `fast_mode`?** Vine copula fitting scales as O(N²) because a vine on N variables has N(N-1)/2 pair-copulas. For N=15, that's 105 pairs × 7 families × BIC comparison = dominant bottleneck. `fast_mode` applies two orthogonal mitigations: (a) reduces the family set from 7 to 4 by dropping BB1 and BB7 — these are the most computationally expensive families due to their two-parameter optimization, and the reduced set of {Student-t, Clayton, Gumbel, Frank} still covers all four dependence quadrants (symmetric, lower-tail, upper-tail, no-tail); (b) truncates the vine at tree level 3, reducing the number of pair-copulas from N(N-1)/2 to approximately 3N-6. Combined, this yields ~75% speedup with <2% log-likelihood loss on typical equity portfolios.

7. **Why `trunc_lvl` as a separate parameter?** Decoupling truncation from `fast_mode` gives advanced users explicit control. For example, a user might want the full 7-family set (fast_mode=False) but still truncate at level 4 for N=20 to keep runtime manageable. Or they might want `fast_mode=True` for the reduced family set but `trunc_lvl=5` to capture deeper conditional dependencies in a specific portfolio structure. When both are set, `trunc_lvl` takes precedence over `fast_mode`'s auto-selection.

---

## Edge Cases to Handle

1. **Constant series:** If a return series has zero variance, skip GARCH fitting and use identity transform. This can happen with illiquid assets.

2. **Perfectly correlated assets:** If two assets have correlation ≈ 1.0, the copula fitting may produce a degenerate copula. `pyvinecopulib` handles this gracefully (it will select the comonotonicity copula), but warn the user.

3. **Very short series (T < 250):** Warn that GPD tail estimation with < 25 exceedances is unreliable. Consider increasing tail_fraction or using the full empirical CDF without GPD tails.

4. **U values at exact 0 or 1:** Clip all uniform values to [1e-10, 1-1e-10] before applying ppf(). GPD ppf(1.0) = inf for xi >= 0.

5. **Non-finite values:** Check for NaN/Inf in returns before fitting. Raise ValueError with clear message.

---

## Coding Standards

- Type hints on all public methods.
- Docstrings in NumPy format.
- No mutable default arguments.
- Use `np.empty` not `np.zeros` for pre-allocated output arrays that will be fully overwritten (marginal speed gain for large arrays).
- All random state should be controllable via a `seed` parameter for reproducibility.
- The pipeline must be picklable (for parallel execution in joblib/dask). This means no lambda functions or local closures stored as attributes.
