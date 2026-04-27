# Claude Code Prompt: Create Tutorial Notebook for evt_copula_synth

## Objective

Create a comprehensive Jupyter notebook (`tutorials/tutorial.ipynb`) that serves as a hands-on guide to the `evt_copula_synth` library. The notebook must be executable end-to-end without any external data downloads — generate all data synthetically within the notebook. The target audience is a quantitative analyst who understands finance and statistics but has never used this library before.

---

## Notebook Structure

The notebook should follow this exact section structure. Each section must include **explanatory markdown cells** before the code, not just code with inline comments. The markdown should explain the *why* — what modeling problem each stage solves and what can go wrong.

---

### Section 0: Setup & Synthetic Data Generation

**Title:** `## 0. Setup & Generating Realistic Test Data`

- Install/import all dependencies.
- **Generate synthetic test data that mimics real financial returns.** Do NOT use yfinance or any external data source. Instead, simulate N=5 correlated assets with realistic properties:

```python
import numpy as np

def generate_test_returns(n_assets=5, n_obs=2500, seed=42):
    """
    Generate synthetic log-returns with:
    - Realistic daily return scale (~0.05% mean, ~1% std)
    - Cross-asset correlation structure (correlation matrix with off-diags ~0.3-0.7)
    - Volatility clustering (simulate from a GARCH(1,1) DGP)
    - Fat tails (Student-t innovations with df=5)
    - Mild autocorrelation in returns (AR(1) with phi ~0.03)
    
    This ensures the tutorial exercises all stages of the pipeline
    on data that actually needs GARCH filtering and EVT tail modeling.
    """
    rng = np.random.default_rng(seed)
    
    # Build a realistic correlation matrix
    # Use random Cholesky factor to get a valid positive-definite matrix
    # Scale off-diagonal correlations to the 0.3-0.7 range typical of equities
    ...
    
    # For each asset, simulate AR(1) + GARCH(1,1) + Student-t innovations
    # Use different parameters per asset to make the tutorial interesting:
    # Asset 0: low vol, low persistence (e.g., bond-like)
    # Asset 1: high vol, high persistence (e.g., equity-like)
    # Asset 2: moderate vol, strong leverage effect (e.g., equity index)
    # Asset 3: high vol, low persistence (e.g., commodity-like)
    # Asset 4: moderate vol, moderate persistence (e.g., FX-like)
    ...
    
    return returns, asset_names, true_params
    # true_params: dict with the true DGP parameters for later comparison
```

- Assign meaningful asset names: `['UST_10Y', 'SPX', 'EUROSTOXX', 'WTI_OIL', 'EURUSD']`
- Plot the cumulative returns and a histogram grid to give the reader visual intuition.
- **Print the true DGP parameters** in a clean table so the reader can later compare them with the fitted values.

---

### Section 1: Stage 1 — Marginal Filtering (AR + GJR-GARCH)

**Title:** `## 1. Stage 1: Removing Serial Dependence with AR(1) + GJR-GARCH(1,1)`

#### 1a. Explanation (markdown cell)

Explain in 3-4 paragraphs:
- Why raw returns cannot be fed directly into a copula (they have autocorrelation and heteroskedasticity, violating the i.i.d. assumption).
- What the AR(1) component captures (mild serial correlation in mean).
- What GJR-GARCH(1,1) captures (volatility clustering + leverage effect).
- What the standardized residuals are and why they should be approximately i.i.d.

#### 1b. Fitting

```python
from evt_copula_synth import SyntheticDataPipeline

# Show the low-level MarginalFilter usage first, before the full pipeline
from evt_copula_synth.marginal_filter import MarginalFilter

mf = MarginalFilter()
mf.fit(returns)
```

#### 1c. Inspecting Fitted Parameters

Show a **formatted table** (use pandas DataFrame for display) of all fitted parameters across the 5 assets:

| Asset | μ (mean) | φ (AR1) | ω | α | γ (leverage) | β | α+β+γ/2 | ν (t-DoF) |
|-------|----------|---------|---|---|--------------|---|---------|-----------|

- Highlight the `α+β+γ/2` column — explain that values close to 1 indicate near-IGARCH (integrated) behavior where volatility shocks are very persistent.
- Highlight the `γ` column — explain that positive γ means negative returns increase volatility more than positive returns (leverage effect), typical for equities but not for FX.
- Highlight `ν` — explain that ν < 10 indicates fat tails in the standardized residuals even after GARCH filtering, which is why we need EVT in Stage 2.
- **Compare fitted values with the true DGP parameters** from Section 0 to show parameter recovery.

#### 1d. Diagnostic: ACF Before vs. After

Plot ACF of raw returns and ACF of standardized residuals (and their squares) for 2-3 assets side by side. Show that:
- Raw returns may have significant ACF at lag 1 → gone after AR(1) filtering.
- Raw squared returns have significant ACF at many lags → gone after GARCH filtering.
- Standardized residuals look approximately i.i.d.

Use `diagnostics.plot_acf_comparison()` if available, otherwise build the plot manually with `matplotlib`.

#### 1e. Diagnostic: Distribution of Standardized Residuals

Plot histogram + fitted Student-t overlay for one asset's standardized residuals. Show that even after GARCH filtering, the residuals are heavier-tailed than Gaussian — motivating Stage 2.

---

### Section 2: Stage 2 — Semiparametric CDF (EVT Tails)

**Title:** `## 2. Stage 2: Modeling Fat Tails with Extreme Value Theory`

#### 2a. Explanation (markdown cell)

Explain in 3-4 paragraphs:
- Why we need EVT: the Student-t distribution from GARCH is a parametric assumption. The semiparametric CDF lets the data speak for itself in the tails.
- What `paretotails` does conceptually: GPD for extreme losses, GPD for extreme gains, empirical CDF for the middle.
- What the `tail_fraction` parameter controls and how to think about choosing it.
- What the GPD shape parameter ξ means: ξ > 0 = heavy tail (Pareto-like), ξ = 0 = exponential tail, ξ < 0 = bounded tail.

#### 2b. Fitting the Semiparametric CDF

```python
from evt_copula_synth.semiparametric_cdf import SemiParametricCDF

# Show explicit single-asset usage
cdf_model = SemiParametricCDF(tail_fraction=0.10, interior_method='empirical')
cdf_model.fit(mf.std_residuals[:, 0])  # fit to first asset's residuals
```

#### 2c. Inspecting GPD Parameters

Show a **formatted table** of GPD parameters for all 5 assets:

| Asset | ξ_lower | β_lower | ξ_upper | β_upper | q_lower | q_upper |
|-------|---------|---------|---------|---------|---------|---------|

- Explain what each parameter means in plain language.
- Flag any ξ > 0.5 (infinite variance tail) or ξ < 0 (bounded tail) with a note.
- Compare upper vs. lower tail: for equity-like assets, the lower tail (losses) often has higher ξ than the upper tail (gains) — asymmetric tail risk.

#### 2d. Key Parameter Deep-Dive: `tail_fraction`

**This is the most important parameter in Stage 2.** Show the effect of varying it:

```python
# Fit SemiParametricCDF with different tail_fractions and compare
for tf in [0.05, 0.10, 0.15, 0.25]:
    cdf_tmp = SemiParametricCDF(tail_fraction=tf)
    cdf_tmp.fit(residuals)
    print(f"tail_fraction={tf}: ξ_upper={cdf_tmp.xi_upper:.4f}, β_upper={cdf_tmp.beta_upper:.4f}")
```

Add a markdown cell explaining the bias-variance tradeoff:
- Small tail_fraction (0.05): fewer exceedances → higher variance in GPD estimates, but less bias from including non-extreme observations.
- Large tail_fraction (0.25): more exceedances → lower variance, but GPD assumption may not hold deep into the body of the distribution.
- 0.10 is a widely-used default in the EVT literature (McNeil & Frey 2000).

#### 2e. Key Parameter Deep-Dive: `interior_method`

Show timing comparison between `'empirical'` and `'kde'`:

```python
import time

for method in ['empirical', 'kde']:
    cdf_tmp = SemiParametricCDF(tail_fraction=0.10, interior_method=method)
    cdf_tmp.fit(residuals)
    
    start = time.perf_counter()
    u = cdf_tmp.cdf(test_values)        # forward pass
    z = cdf_tmp.ppf(u)                  # inverse pass
    elapsed = time.perf_counter() - start
    
    roundtrip_error = np.max(np.abs(z - test_values))
    print(f"{method:10s}: time={elapsed*1000:.1f}ms, max roundtrip error={roundtrip_error:.2e}")
```

Explain that `'empirical'` is ~100x faster with negligible accuracy loss for simulation workloads.

#### 2f. Diagnostic: Three-Region CDF Plot

Plot the piecewise CDF with three colors (lower GPD tail in red, empirical interior in black, upper GPD tail in blue) for 2 assets. Overlay the empirical CDF of the raw residuals as gray dots.

Use `diagnostics.plot_semiparametric_cdf()` if available.

#### 2g. Diagnostic: Roundtrip Verification

```python
# Demonstrate that cdf(ppf(u)) ≈ u — this is the critical sanity check
u_test = np.linspace(0.001, 0.999, 10000)
z_test = cdf_model.ppf(u_test)
u_roundtrip = cdf_model.cdf(z_test)
print(f"Max roundtrip error: {np.max(np.abs(u_test - u_roundtrip)):.2e}")
# Should be < 1e-6
```

#### 2h. Diagnostic: Probability Integral Transform

Show that `cdf(residuals)` is approximately Uniform(0,1) using a histogram and a KS test:

```python
from scipy.stats import kstest
u_transformed = cdf_model.cdf(mf.std_residuals[:, 0])
stat, pval = kstest(u_transformed, 'uniform')
print(f"KS test: statistic={stat:.4f}, p-value={pval:.4f}")
# p-value should be > 0.01 (fail to reject uniformity)
```

Plot histogram of `u_transformed` — should look flat.

---

### Section 3: Stage 3 — Copula Fitting & Simulation

**Title:** `## 3. Stage 3: Capturing Cross-Asset Dependence with Vine Copulas`

#### 3a. Explanation (markdown cell)

Explain in 3-4 paragraphs:
- What a copula is: separates marginal behavior from dependence structure (Sklar's theorem, one sentence).
- Why vine copulas are better than a single multivariate t-copula for N > 2: they allow heterogeneous and asymmetric tail dependence across different pairs.
- What `fast_mode` does and when to use it.
- What `trunc_lvl` controls and the bias-speed tradeoff.

#### 3b. Copula Fitting — Default vs. Fast Mode

Show both modes and compare:

```python
from evt_copula_synth.copula_simulator import CopulaSimulator

# Full mode
cop_full = CopulaSimulator(
    copula_family_set='auto',
    copula_criterion='bic',
    fast_mode=False,
    n_threads=4,
)
t0 = time.perf_counter()
cop_full.fit(U)  # U is the (T, N) uniform matrix from Stage 2
time_full = time.perf_counter() - t0

# Fast mode
cop_fast = CopulaSimulator(
    copula_family_set='auto',
    copula_criterion='bic',
    fast_mode=True,
    n_threads=4,
)
t0 = time.perf_counter()
cop_fast.fit(U)
time_fast = time.perf_counter() - t0

print(f"Full mode: {time_full:.2f}s")
print(f"Fast mode: {time_fast:.2f}s ({time_full/time_fast:.1f}x speedup)")
```

#### 3c. Key Parameter Deep-Dive: `copula_family_set`

Show what families were selected for each pair in the vine:

```python
# Print the vine structure: which families were chosen for each pair-copula
# pyvinecopulib stores this information in the Vinecop object
# Show a summary table or matrix of selected families
```

Explain in markdown:
- `'auto'` selects from the full or reduced set depending on `fast_mode`.
- `'student'` forces all pair-copulas to be Student-t (closest to MATLAB).
- User can pass a custom list for maximum control.

#### 3d. Key Parameter Deep-Dive: `trunc_lvl`

```python
# Compare different truncation levels
for tl in [2, 3, 5, None]:
    cop_tmp = CopulaSimulator(fast_mode=False, trunc_lvl=tl, n_threads=4)
    t0 = time.perf_counter()
    cop_tmp.fit(U)
    elapsed = time.perf_counter() - t0
    
    actual_tl = cop_tmp.copula.get_trunc_lvl() if tl else 'full'
    loglik = cop_tmp.copula.loglik(U)
    n_pairs = ...  # count non-independence pair-copulas
    print(f"trunc_lvl={str(tl):>4s}: trees={actual_tl}, pairs fitted={n_pairs}, "
          f"loglik={loglik:.1f}, time={elapsed:.2f}s")
```

Add markdown explaining the diminishing returns: tree 1 captures the strongest pairwise dependencies, tree 2 captures conditional dependencies, and beyond tree 3-4 the improvement is negligible.

#### 3e. Key Parameter Deep-Dive: `copula_criterion`

```python
# Compare AIC vs BIC selection
for crit in ['aic', 'bic']:
    cop_tmp = CopulaSimulator(copula_criterion=crit, fast_mode=False, n_threads=4)
    cop_tmp.fit(U)
    print(f"{crit.upper()}: loglik={cop_tmp.copula.loglik(U):.1f}")
```

Explain that BIC is generally preferred because it penalizes complexity more, reducing overfitting risk — especially important when T is limited relative to the number of pair-copulas.

#### 3f. Simulating from the Copula

```python
# Simulate uniform variates
U_sim = cop_full.simulate(n_samples=2500, n_trials=100, seed=42)
print(f"Simulated uniforms shape: {U_sim.shape}")  # (2500, 100, 5)
```

Show a scatter plot of simulated U[:,0] vs U[:,1] alongside historical U[:,0] vs U[:,1] — the dependence structure should look similar (especially in the tails).

---

### Section 4: Full Pipeline — End to End

**Title:** `## 4. Full Pipeline: From Raw Returns to Synthetic Data`

#### 4a. Default Pipeline

```python
from evt_copula_synth import SyntheticDataPipeline

pipe = SyntheticDataPipeline(
    tail_fraction=0.10,
    copula_family_set='auto',
    copula_criterion='bic',
    n_threads=4,
    interior_method='empirical',
    fast_mode=False,
    trunc_lvl=None,
)

pipe.fit(returns)

synthetic = pipe.simulate(n_samples=2500, n_trials=1000, seed=42)
print(f"Output shape: {synthetic.shape}")  # (2500, 1000, 5)
```

#### 4b. Fast Pipeline for Large Portfolios

```python
pipe_fast = SyntheticDataPipeline(
    tail_fraction=0.10,
    fast_mode=True,      # reduced families + auto truncation
    n_threads=8,
)

pipe_fast.fit(returns)
synthetic_fast = pipe_fast.simulate(n_samples=2500, n_trials=1000, seed=42)
```

#### 4c. Pipeline Parameter Summary

```python
# Print the full summary of all fitted parameters
from evt_copula_synth.diagnostics import print_summary
print_summary(pipe)
```

#### 4d. Timing Breakdown

Time each stage of the pipeline separately and display as a table:

| Stage | Time (s) | % of Total |
|-------|----------|------------|
| Stage 1: GARCH fitting | ... | ... |
| Stage 2: Semiparametric CDF | ... | ... |
| Stage 3a: Copula fitting | ... | ... |
| Stage 3b: Copula simulation | ... | ... |
| Stage 3c: Inverse CDF | ... | ... |
| Stage 3d: GARCH filter | ... | ... |
| **Total** | ... | 100% |

---

### Section 5: Validation — Does the Synthetic Data Look Real?

**Title:** `## 5. Validation: Comparing Synthetic vs. Historical Data`

This is the most important section for a practitioner. Show multiple validation checks.

#### 5a. Histogram Overlay

Plot overlaid histograms (historical vs. mean synthetic) for each asset. Use `diagnostics.plot_return_histograms()`.

#### 5b. Moment Comparison Table

| Asset | Hist Mean | Synth Mean | Hist Std | Synth Std | Hist Skew | Synth Skew | Hist Kurt | Synth Kurt |
|-------|-----------|------------|----------|-----------|-----------|------------|-----------|------------|

Compute synthetic moments as the mean across all trials.

#### 5c. Correlation Matrix Comparison

Show historical correlation matrix vs. mean synthetic correlation matrix side by side as heatmaps.

#### 5d. Tail Behavior Comparison

For 2 assets, plot QQ-plot of historical returns vs. synthetic returns. The tails should align closely — this is the whole point of EVT.

#### 5e. Volatility Clustering Preservation

Plot ACF of squared synthetic returns (averaged across trials) for 2 assets. Show that the GARCH-induced volatility clustering is preserved in the synthetic data.

---

### Section 6: Parameter Reference Card

**Title:** `## 6. Parameter Reference`

Create a comprehensive reference table as a markdown cell. **This is the section users will bookmark.**

```markdown
### SyntheticDataPipeline Parameters

| Parameter | Type | Default | Stage | Description |
|-----------|------|---------|-------|-------------|
| `tail_fraction` | float | 0.10 | 2 | Fraction of data in each GPD tail. Lower = fewer exceedances but less bias. Range: [0.01, 0.25]. Recommended: 0.05-0.15. |
| `interior_method` | str | 'empirical' | 2 | CDF method for interior region. 'empirical' (~100x faster) or 'kde' (smoother). Use 'empirical' unless you have a specific reason for KDE. |
| `copula_family_set` | str/list | 'auto' | 3 | Copula families to consider. 'auto' (respects fast_mode), 'student' (t-copula only, matches MATLAB), or explicit list of pv.BicopFamily values. |
| `copula_criterion` | str | 'bic' | 3 | Model selection criterion for pair-copulas. 'bic' (more conservative, preferred) or 'aic' (less penalty). |
| `fast_mode` | bool | False | 3 | Reduces copula family set to 4 (drops BB1, BB7) and auto-truncates vine. ~75% faster copula fitting for N>5. |
| `trunc_lvl` | int/None | None | 3 | Maximum vine tree depth. None = auto (full vine if fast_mode=False, 3 if fast_mode=True and N>5). Explicit int always overrides. |
| `n_threads` | int | 1 | 3 | CPU threads for copula fitting. Set to number of physical cores. |
| `seed` | int/None | None | 3 | Random seed for reproducible simulation. Passed to copula simulator and Numba GARCH kernel. |

### SemiParametricCDF Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `tail_fraction` | float | 0.10 | See above. |
| `interior_method` | str | 'empirical' | See above. |

### Key Fitted Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `pipe.marginal_filters` | list | Fitted arch model results per asset. Access `.params` for coefficients. |
| `pipe.semi_cdfs` | list | Fitted SemiParametricCDF objects per asset. Access `.xi_upper`, `.xi_lower`, `.beta_upper`, `.beta_lower`. |
| `pipe.copula` | Vinecop/Bicop | Fitted copula object. Access `.loglik()`, `.get_trunc_lvl()`, `.get_all_families()`. |
| `pipe.gpd_params` | dict | Consolidated GPD parameters for quick inspection. |

### Recommended Configurations

| Use Case | fast_mode | trunc_lvl | copula_family_set | Notes |
|----------|-----------|-----------|-------------------|-------|
| Quick prototype (any N) | True | auto | 'auto' | Fastest. Good for iteration. |
| Production run, N ≤ 5 | False | None | 'auto' | Full vine is fast enough. |
| Production run, N = 10-20 | False | 3 or 4 | 'auto' | Balance speed vs. accuracy. |
| Match MATLAB exactly (N=2) | False | None | 'student' | Direct t-copula equivalent. |
| Maximum speed, N > 20 | True | 2 | 'auto' | Aggressive truncation. |
```

---

### Section 7: Common Pitfalls & Troubleshooting

**Title:** `## 7. Common Pitfalls`

Create markdown cells covering:

1. **"My GPD shape parameter is > 0.5"** — Possible causes: too few observations (T < 500), structural breaks in the data, tail_fraction too large. Mitigations: reduce tail_fraction, increase sample size, check for regime changes.

2. **"GARCH fitting failed for one asset"** — The library falls back to simpler models automatically. Check which fallback was used via the fitted model summary. Common cause: constant or near-constant return series (illiquid assets).

3. **"Synthetic returns have much higher/lower volatility than historical"** — Check if the GARCH model is near-IGARCH (α+β+γ/2 ≈ 1). Near-IGARCH models produce variance paths that can drift significantly from historical levels over long simulation horizons. This is expected behavior, not a bug.

4. **"The copula fitting takes too long"** — Use `fast_mode=True`. If still too slow, reduce `trunc_lvl` to 2 or use `copula_family_set='student'` to force a simple t-copula for all pairs.

5. **"I get NaN or Inf in simulated returns"** — Check for NaN/Inf in input data. The GARCH Numba kernel has a variance floor (1e-12), but extreme standardized residuals from the copula can still produce very large returns. Clip uniform values to [1e-10, 1-1e-10] before inverse CDF.

---

## Notebook Formatting Requirements

1. **All code cells must be runnable.** No placeholder `...` or `# your code here`. Every cell should execute without errors.
2. **Use consistent random seeds** (`seed=42`) throughout so the notebook is reproducible.
3. **Display tables with pandas DataFrames** — use `df.style.format('{:.4f}')` for clean numeric display.
4. **All plots must have:** titles, axis labels, legends, and `plt.tight_layout()`. Use `figsize=(12, 5)` for side-by-side plots, `figsize=(10, 6)` for single plots.
5. **Use `%matplotlib inline`** at the top.
6. **Print execution times** for every fitting and simulation step using `time.perf_counter()`.
7. **Mark the first Numba call** with a note: "First call includes JIT compilation (~2-3s). Subsequent calls will be much faster."
8. **Add a Table of Contents** at the top of the notebook using markdown links.
9. **Total notebook length:** aim for 40-60 cells (roughly half markdown, half code).
10. **Color scheme for plots:** use a consistent professional palette. Suggested: `tab10` colormap for assets, red/blue for historical/synthetic comparisons.
