# Multi-Asset Pricer

![CI](https://github.com/zlchang/multi-asset-pricer/actions/workflows/cmake-single-platform.yml/badge.svg)

C++20 Monte Carlo pricer for multi-asset equity derivatives: Heston (Andersen QE) and stochastic-local-vol dynamics, randomized Sobol with Brownian bridge, pathwise / likelihood-ratio Greeks, and PDE/ADI cross-checks.

## Validation
| Check | Result |
|---|---|
| Heston QE vs semi-analytic (Fourier) call prices, 7 strikes | 4 steps/year: time-step bias visible (max abs z = 3.3 at K=120). 8 and 16 steps: all strikes agree within 2σ (max abs z = 1.1 and 1.7) |
| Heston forward test, 3 assets, $\rho \in \{-0.7, -0.3, 0\}$ | $E[S_T] = S_0e^{(r-q)T}$ to within $3.3\times10^{-5}$ relative ($\approx$ SE); test tolerance 4 $\times$ SE + $2\times 10^{-4}$ relative |
| Heston autocall (worst-of 3, $\xi=0.05$, $\rho$=0) vs GBM autocall | 84.95 vs 84.94, difference $0.5\sigma$ |
| SLV vs local-vol Monte Carlo, calls at 5 strikes | within 1% of price ( $\approx$ 0.15 implied-vol points ); the difference is larger than the Monte Carlo error (max  $\lvert z \rvert$ = 8.0 at K=100), likely from leverage binning and the Euler time step |

*Implied-vol point = 1 percentage point of implied volatility (e.g. 22% → 23%), so 0.15 points means 22.00% $\rightarrow$ 22.15%. Estimated at the money as $\frac{\text{price difference}}{\text{Vega}} \times 100$, $\text{Vega}=\partial C/\partial\sigma$ from Black-Scholes.*

## Build and test
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```
## Limitations
- QE with a trapezoid `v̄` is not exactly martingale-preserving when v0 ≠ θ (relative forward error ~1e-4 at 8 steps/year).
- Models are not calibrated to market data. The SLV is calibrated to a parametric local-vol surface.

## Pseudorandom numbers vs. Sobol quasi sequence
Comparison of random generators: PRNs, Sobol sequence with Cranley-Patterson shift, and Sobol sequence with bit Xor scrambling
![Comparison of PRNS, Sobol(CP shift) and Sobol (bit Xor)](images/sobol_vs_prng.png)
## Brownian bridge


![Brownian motion via Brownian bridge](images/bbridge.png)
### LogN-LogE convergence using PRNs, PRNs with antithetic variate, Sobol, Sobol with Brownian Bridge, and Sobol with Brownian Bridge and antithetic variate (32 replica for Sobol sequence)
#### Example: 3-asset, initial price: [100, 105, 95], rates: [0.04, 0.04, 0.04], dividends: [0.015, 0.02, 0.01], volatilities: [0.18, 0.24, 0.22], and correlation: [[1.0,  0.5,  0.3], [0.5,  1.0,  0.4], [0.3,  0.4,  1.0]]
Log(Error, Std) vs. Log(Number of paths) for 2-step geometric basket

![Comparison for 2-step geometric basket](images/log-log-slope.png)

Log(Error, Std) vs. Log(Number of paths) for quarterly one year autocallable, autocall barrier: 0.9, protection barrier: 0.65, coupon: 0.1, nominal: 100

![Comparison for 4-step 1-year autocallable](images/log-log-slope-autocall.png)
## Heston model
$dS_t = (r-q)S_tdt + \sqrt{v_t}S_tdW_t^S$ \
$dX_t = d\big(\text{ln}(S_t)\big) = (r-q-\frac{1}{2}v_t)dt + \sqrt{v_t}dW_t^S$ \
Quadratic variation: $\langle X \rangle_t = \int_0^{t} v_s ds$\
$dv_t = \kappa(\theta-v_t)dt + \xi\sqrt{v_t}dW_t^v$ \
$dW^SdW^v = \rho dt$ \
$dW_t^S = \rho \, dW_t^v + \sqrt{1-\rho^2}\, dW_t^{\perp}$, with $W^{\perp}$ independent of $W^v$
* Parameters:
  - $\kappa$: mean reversion speed
  - $\theta$: long-run mean variance
  - $\xi$: volatility of volatility, (smile curvature)
  - $\rho$: correlation between $S_t$ and $v_t$ (skew)

### Quadratic-Exponential (QE) Scheme (Andersen 2008)

![Comparison for Heston models and semi-analytic results ](images/heston_vs_analytic.png)

## [Theory note](docs/doc.md)

## Directory tree
```text
.
  |-- CMakeLists.txt
  |-- images
  |  |-- bbridge.png
  |  |-- log-log-slope.png
  |  |-- log-log-slope-autocall.png
  |  |-- heston_vs_analytic.png
  |  |-- sobol_vs_prng.png
  |-- include
  |  |-- pricer
  |  |  |-- MonteCarloEngine.hpp
  |  |  |-- MathUtils.hpp
  |  |  |-- TwoAssetADI.hpp
  |  |  |-- ParametricLocalVol.hpp
  |  |  |-- HestonEngine.hpp
  |  |  |-- Payoff.hpp
  |  |  |-- BlackScholesCN.hpp
  |  |  |-- HestonAnalytic.hpp
  |  |  |-- HestonSLVEngine.hpp
  |  |  |-- MonteCarloGreeks.hpp
  |  |  |-- Process.hpp
  |  |  |-- BrownianBridge.hpp
  |  |  |-- Parallel.hpp
  |  |  |-- RandomizedSobol.hpp
  |-- tests
  |  |-- test_two_asset_adi.cpp
  |  |-- test_sobol_slope.cpp
  |  |-- test_geometric_basket.cpp
  |  |-- test_pathwise_lrm.cpp
  |  |-- test_pde_rqmc_1d.cpp
  |  |-- test_heston_autocall.cpp
  |  |-- test_bridge_autocall.cpp
  |  |-- test_margrabe.cpp
  |  |-- test_heston_analytic.cpp
  |  |-- test_autocall.cpp
  |  |-- test_lrm_fd_autocall.cpp
  |  |-- test_heston_slv.cpp
  |  |-- test_heston_forward.cpp
  |-- docs
  |  |-- doc.md
  |-- README.md
  |-- src
  |  |-- MonteCarloGreeks.cpp
  |  |-- Process.cpp
  |  |-- python
  |  |  |-- pricer_binding.cpp
  |  |-- HestonSLVEngine.cpp
  |  |-- HestonEngine.cpp
  |  |-- MonteCarloEngine.cpp
‘''
