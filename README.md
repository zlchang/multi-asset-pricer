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
## Geometric Brownian Motion (GBM)
### Brownian bridge
* For time, $t \in (0, T)$: $B_t = W_t - \frac{t}{T}W_T$ and $B_0 = B_T = 0$ \
Note: $\text{cov}(W_t, W_T) = t$, then \
$E(B_t) = 0$, \
$\text{Var}(B_t) = t+(\frac{t}{T})^2T - 2 \frac{t}{T} t = t - \frac{t^2}{T}$ \
$\text{cov}(B_s, B_t) = \text{min}(s,t) - \frac{st}{T}$ \

* Conditional probability:

$E(W_t | W_T = y) = \frac{t}{T} y$, and $\text{Var}(W_t | W_T = y) = t - \frac{t^2}{T}$ \
Note: $W_t = \frac{t}{T}W_T + (W_t - \frac{t}{T}W_T)$ \
For $X_0 = a$ and $X_T = b$, $X_t = a + \frac{t}{T} (b-a) + B_t$

* Implementation:

$W_T = \sqrt{T} Z_0$, and $t_m = \frac{t_l+t_r}{2}$ \
$W_m = W_l + \alpha (W_r - W_l) + \beta Z_i$ \
$\alpha = \frac{t_m - t_l}{t_r - t_l}$ \
$\beta = \sqrt{\frac{(t_m-t_l)\times(t_r-t_m)}{t_r-t_l}}$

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
* Feller condition: $2\kappa\theta \ge \xi^2$
* Implementation: two independent normal vectors ($Z_v$, $\epsilon_S$) and $Z_S = L\epsilon_S$ (L is the Cholesky decomposition of the correlation matrix among assets):
   $X = \text{log}(S)$ \
   $dX = (r-q-\frac{1}{2}v)dt + \sqrt{v}dW^S$ \
  $dW^v = \frac{1}{\xi\sqrt{v}}(dv - \kappa(\theta-v)dt)$ \
  $dW^{\perp} = Z_S\sqrt{dt}$

$$
\begin{aligned}
dX &=  (r-q-\frac{1}{2}v)dt + \sqrt{v}(\rho dW^v + \sqrt{1-\rho^2}Z_S\sqrt{dt}) \\
&= (r-q-\frac{1}{2}v)dt + \frac{\rho}{\xi}\big(dv - \kappa(\theta-v)dt\big) +  \sqrt{1-\rho^2}Z_S\sqrt{vdt}
\end{aligned}
$$

, where $dv = v_{t+\Delta t} - v_{t}$, and $v = \bar{v} = \frac{1}{2}(v_{t+\Delta t}+v_t)$ (a trapezoid rule for $\int v\,dt$, so the scheme is approximately, not exactly, a martingale)
### Quadratic-Exponential (QE) Scheme (Andersen 2008)
#### Volatility moments:
$m = E[v] = \theta - (\theta - v_t) e^{-\kappa \Delta t}$, given $\frac{dm}{d\Delta t} = \kappa(\theta - m)$ \
$g = E[v^2]$ and $\frac{dg}{d\Delta t} + 2\kappa g = (2\kappa\theta+\xi^2)m$ \
$s^2 = \text{Var}[v] = E[v^2] - (E[v])^2 = g - m^2 = \frac{v_t \xi^2}{\kappa}e^{-\kappa \Delta t}(1-e^{-\kappa \Delta t}) + \frac{\theta \xi^2}{2\kappa}(1-e^{-\kappa\Delta t})^2$ 
#### Dispersion ratio: $\psi=\frac{s^2}{m^2}$
* $\psi \le \psi_c = 1.5$, high variance, $v(t+\Delta t) = a(b+Z_v)^2$, where $Z_v \sim N(0,1)$, scaled non-central $\chi^2$ distribution
  - $E[v] = a(b^2+1)$
  - $E[v^2] = a^2(b^4+6b^2+3)$
  - Solve for: $\psi b^4 + (2\psi-4) b^2 + \psi -2 = 0$, and $a = \frac{m}{b^2+1}$
  - $b^2 = \frac{2}{\psi}-1+\sqrt{\frac{2}{\psi}(\frac{2}{\psi}-1)}$
  - $\psi \le 2$ 
* $\psi \gt \psi_c = 1.5$, variance approaches zero, $f(v) = p\delta(v) + (1-p)\beta e^{-\beta v} I_{v > 0}$, Dirac $\delta$ mass $p$ and an exponential tail with rate $\beta$
  - $E[v] = \frac{1-p}{\beta}$
  - $E[v^2] = \frac{2(1-p)}{\beta^2}$
  - $\beta = \frac{2m}{m^2+s^2} = \frac{2}{m(1+\psi)}$, and $p = \frac{s^2-m^2}{m^2+s^2} = \frac{\psi-1}{\psi+1}$
  - $\psi > 1$
  - When  $u = \frac{1}{2}\text{erfc}(\frac{-Z_v}{\sqrt{2}}) \sim \text{Uniform}(0,1) $:
    
$$
v = \begin{cases} 0, & \text{if } u \le p \\
\frac{1}{\beta}\text{ln}(\frac{1-p}{1-u}), & \text{if } u \gt p \end{cases}
$$

![Comparison for Heston models and semi-analytic results ](images/heston_vs_analytic.png)

## Dupire local volatility

### Fokker-Planck equation: 
Probability density of a stochastic process, $p(t, X_t)$, where $dX_t = \mu(t, X_t) dt + \sigma(t, X_t) dW_t$, satisfies:

$$
\frac{\partial p}{\partial t} = -\frac{\partial}{\partial X}(\mu p) + \frac{1}{2}\frac{\partial^2}{\partial X^2}(\sigma^2p)
$$
### Breeden-Litzenberger link:
The discounted value ($T=0$) of a European call option with strike $K$ and maturity $T$: $C(T,K) = e^{-rT}\int_{K}^{+\infty}(S_T-K)p(T, S_T)dS_T$, where $dS_t = (r-q)S_tdt + \sigma(t, S_t) S_t dW_t$. Using Leibniz rule, we can get:

$$
\begin{aligned}
\frac{\partial C}{\partial K} &= -e^{-rT}\int_{K}^{+\infty}pdS_T \\
\frac{\partial^2 C}{\partial K^2} &= e^{-rT}p(T,K)
\end{aligned}
$$

### Dupire formula:

$$
\begin{aligned}
\frac{\partial C}{\partial T} &= -rC + e^{-rT}\int_{K}^{+\infty}(S_T-K)\frac{\partial p}{\partial T}dS_T \\
&= -qC - (r-q)K\frac{\partial C}{\partial K} + \frac{1}{2}\sigma^2(T, K)K^2 \frac{\partial^2 C}{\partial K^2} \\
\sigma^2(T,K) &= \frac{\frac{\partial C}{\partial T} + qC + (r-q)K\frac{\partial C}{\partial K}}{\frac{1}{2}K^2\frac{\partial^2 C}{\partial K^2}} \\
&= \sigma_{\text{dup}}^{2}(T,K)
\end{aligned}
$$

## Stochastic Local Volatility (SLV)
### SLV dynamics with leverage function $L(t, S_t)$
Under a risk-neutral measure:
$dS_t = (r-q) S_t dt + L(t, S_t)\sqrt{v_t}S_tdW_t^S$ \
$dv_t = \kappa(\theta - v_t)dt + \xi\sqrt{v_t} dW^v$ with $dW^S dW^v = \rho dt$
### Gyöngy's theorem (1986)
For a multidimensional Itô process $dX_t = \beta_t dt + \delta_t dW_t$, there exist deterministic coefficients: $\mu(t,x) = E(\beta_t|X_t =x)$ and $\sigma(t,x)\sigma^T(t,x) = E[\delta_t\delta^T_t|X_t =x]$ such that the process $dY_t = \mu(t,Y_t)dt + \sigma(t,Y_t)d\tilde{W}_t$ has the same one-dimensional marginal distribution as $X_t$.
### Variance matching

$$
\begin{aligned}
\sigma^2_{\text{dup}}(t,S)S^2 &= L(t,S)^2S^2E[v_t|S_t=S] \\
L(t,S) &= \sqrt{\frac{\sigma_{\text{dup}}^2(t,S)}{E[v_t|S_t=S]}} = \frac{\sigma_{\text{dup}}(t,S)}{\sqrt{E[v_t|S_t=S]}}
\end{aligned}
$$
## Greek Calculations
### Likelihood ratio method (LRM)
For an asset with prices across time steps, $S = (S_{t_0}, S_{t_1}, \cdots, S_{t_M=T})$, constant volatility, $\sigma$, and its joint probability density, $p_{\theta}(S)$ (smooth in $\theta$ with a common support), the payoff of a derivative, $Y = e^{-rT}f(S)$, can be written as

$$
\begin{aligned}
\frac{\partial}{\partial \theta}E[Y] &= \frac{\partial}{\partial \theta} \int e^{-rT}f(x)p_{\theta}(x) dx = \int e^{-rT}f(x) \frac{\partial}{\partial \theta} p_{\theta}(x) dx \\
&= \int e^{-rT}f(x) \frac{\partial \text{ln}\big (p_{\theta}(x) \big)}{\partial \theta} p_{\theta}(x) dx \\
&= E[YU_{\theta}]
\end{aligned}
$$

, where $U_{\theta}(S) = \frac{\partial \text{ln}\big (p_{\theta}(S) \big)}{\partial \theta}$ is the score function.

Multistep Markovian paths: $\text{ln}\big (p (S_{t_0}, S_{t_1}, \cdots, S_{t_M})\big) = \sum_{m=1}^{M} \text{ln}\big ( p(S_{t_m}\vert S_{t_{m-1}}) \big)$

For Delta ($\Delta$): $\frac{\partial\text{ln}\big ( p_{\Delta}(S_{t_m}\vert S_{t_{m-1}}) \big)}{\partial S_0} = 0$ when $m > 1$

Under risk-neutral, one asset with $S_T = S_0 e^{(\mu - \frac{1}{2}\sigma^2)T + \sigma \sqrt{T} Z}$, where $\mu = r-q$ and $Z = \frac{\text{ln}\frac{S_T}{S_0}-(\mu-\frac{1}{2}\sigma^2)T}{\sigma \sqrt{T}} = u(S_T, S_0) \sim N(0, 1)$

From $t$ to $t+\Delta t$, $p(S_{t+\Delta t} \vert S_t) = \frac{\partial u(S_{t+\Delta t}, S_t)}{\partial S_{t+\Delta t}}\frac{1}{\sqrt{2\pi}}e^{-\frac{u^2(S_{t+\Delta t}, S_t)}{2}} = \frac{1}{S_{t+\Delta t}\sigma \sqrt{\Delta t}} \frac{1}{\sqrt{2\pi}}e^{-\frac{u^2(S_{t+\Delta t}, S_t)}{2}}$, and $\text{ln}\big( p(S_{t+\Delta t} \vert S_t) \big) = \text{ln}(\frac{1}{\sigma}) - \frac{1}{2} u^2(S_{t+\Delta t}, S_t) + \text{const}$

One period example:
$$
\begin{aligned}
U_\Delta &= \frac{\partial \text{ln}\big( p(S_{T} \vert S_0) \big)}{\partial S_0} = -u(S_T, S_0)\frac{\partial u(S_T, S_0)}{\partial S_0} \\
&= \frac{Z}{S_0\sigma \sqrt{T}} \\
U_\mathcal{V} &= \frac{\partial \text{ln}\big( p(S_{T} \vert S_0) \big)}{\partial \sigma} = -\frac{1}{\sigma} - u(S_T, S_0)\frac{\partial u(S_T, S_0)}{\partial \sigma} \\
&= \frac{Z^2-1}{\sigma} - Z\sqrt{T}
\end{aligned}
$$

For multi-asset derivatives with $d$ assets and correlation of log returns $R = LL^{T}$: we define $Z = u = L\epsilon = L\frac{dW}{\sqrt{dt}} \sim N(0, R)$

$$
\begin{aligned}
S_{i, t+\Delta t} &= S_{i,t} e^{(\mu_i - \frac{1}{2}\sigma_i^2)\Delta t + \sigma_i \sqrt{\Delta t} Z_i} \\
u_i &= Z_i = \frac{\text{ln}\frac{S_{i,t+\Delta t}}{S_{i,t}}-(\mu_i-\frac{1}{2}\sigma_i^2)\Delta t}{\sigma_i \sqrt{\Delta t}} \\
\frac{\partial u_i}{\partial S_{i,t}} &= \frac{-1}{S_{i,t}\sigma_i \sqrt{\Delta t}} \\
\frac{\partial u_i}{\partial S_{i,t+\Delta t}} &= \frac{1}{S_{i,t+\Delta t}\sigma_i \sqrt{\Delta t}}
\end{aligned}
$$

$ \frac{\partial u_i}{\partial S_j} = 0$ when $i \neq j$, therefore the Jacobian determinant of the transformation from $S$ to $u$ is $\mathcal{J} = \prod_{i=1}^d \frac{1}{S_{i, t+\Delta t}\sigma_i \sqrt{\Delta t}}$

$$
\begin{aligned}
p(S_{t+\Delta t} \vert S_{t}) &= \frac{1}{(\sqrt{2\pi})^{d}\sqrt{\lvert R \rvert}} \lvert \mathcal{J} \rvert e^{-\frac{1}{2}u^TR^{-1}u} \\
\text{ln}\big ( p(S_{t+\Delta t} \vert S_{t}) \big) &= \sum_{i=1}^d\text{ln}(\frac{1}{\sigma_i}) - \frac{1}{2}u^T R^{-1} u + \text{const}
\end{aligned}
$$

$$
\begin{aligned}
U_{\Delta_i} &= \frac{\partial \text{ln}(p)}{\partial S_{i,0}} = - (\frac{\partial u}{\partial S_{i,0}})^TR^{-1}u \\
R^{-1}u & = (LL^T)^{-1} L \epsilon = L^{-T}\epsilon \\
U_{\Delta_i}  &= \frac{(L^{-T}\epsilon)_i}{S_{i,0}\sigma_i \sqrt{\Delta t}} = \frac{(L^{-T}dW)_i}{S_{i,0}\sigma_i \Delta t}
\end{aligned}
$$

$$
\begin{aligned}
U_{\mathcal{V_i}} &= \frac{\partial \text{ln}(p)}{\partial \sigma_i} \\
& = -\frac{1}{\sigma_i} - (\frac{\partial u}{\partial \sigma_i})^TR^{-1}u \\
&= -\frac{1}{\sigma_i} - (-\frac{(L\epsilon)_i}{\sigma_i}+\sqrt{\Delta t}) (L^{-T}\epsilon)_i \\
& = \frac{(L\epsilon)_i(L^{-T}\epsilon)_i-1}{\sigma_i} - \sqrt{\Delta t}(L^{-T}\epsilon)_i \\
& = \frac{(LdW)_i(L^{-T}dW)_i-\Delta t}{\sigma_i \Delta t} - (L^{-T}dW)_i
\end{aligned}
$$

For multiple periods from $t_0$ to $t_M$ with equal interval $\Delta t$:

$$
\begin{aligned}
U_{\Delta_i}  &= \sum_{m=1}^{M} \frac{\partial \text{ln}(p_m)}{\partial S_{i,0}} \\
& = \frac{(L^{-T}dW_1)_i}{S_{i,0}\sigma_i \Delta t} \\
U_{\mathcal{V_i}} &= \sum_{m=1}^{M} \frac{\partial \text{ln}(p_m)}{\partial \sigma_i} \\
&= \sum_{m=1}^{M}  \frac{(LdW_m)_i(L^{-T}dW_m)_i-\Delta t}{\sigma_i \Delta t} - (L^{-T}dW_m)_i
\end{aligned}
$$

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
