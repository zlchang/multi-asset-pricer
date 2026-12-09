## Pseudorandom numbers vs. Sobol quasi sequence
Comparison of random generators: PRNs, Sobol sequence with Cranley-Patterson shift, and Sobol sequence with bit Xor scrambling
![Comparison of PRNS, Sobol(CP shift) and Sobol (bit Xor)](images/sobol_vs_prng.png)
## Geometric Brown Motion (GBM)
### Brownian bridge
* For time, $t \in (0, T)$: $B_t = W_t - \frac{t}{T}W_T$ and $B_0 = B_T = 0$ \
Note: $\text{cov}(W_t, W_T) = t$, then \
$E(B_t) = 0$, \
$\text{Var}(B_t) = t+(\frac{t}{T})^2T - 2 \frac{t}{T} t = t - \frac{t^2}{T}$ \
$\text{cov}(B_s, B_t) = \text{min}(s,t) - \frac{st}{T}$ \

* Conditional probability:

$E(W_t | W_T = y) = \frac{t}{T} y$, and $\text{Var}(W_t | W_T = y) = t - \frac{t^2}{T}$ \
Note: $W_t = \frac{t}{T}W_T + (W_t - \frac{t}{T}W_T)$ \
For $X_0 = a$ and $X_T = b$, $X_t = a + \frac{t}{T} (b-a) + B_t$ \

* Implementation:

$W_T = \sqrt{T}dZ_0$, and $t_m = \frac{t_l+t_r}{2}$ \
$W_m = W_l + \alpha (W_r - W_l) + \beta dZ_i$ \
$\alpha = \frac{t_m - t_l}{t_r - t_l}$ \
$\beta = \sqrt{\frac{(t_m-t_l)\times(t_r-t_m)}{t_r-t_l}}$

![Brownian motion via Brownian bridge](images/bbridge.png)
### LogN-LogE convergence using PRNs, PRNs with antithetic variate, Sobol, Sobol with Brownian Bridge, and Sobol with Brownian Bridge and antithetic variate (32 replica for Sobol sequence)
#### Example: 3-asset, initial price: [100, 105, 95], rates: [0.04, 0.04, 0.04], dividends: [0.015, 0.02, 0.1], volatilities: [0.18, 0.24, 0.22], and correlation: [[1.0,  0.5,  0.3], [0.5,  1.0,  0.4], [0.3,  0.4,  1.0]]
Log(Error, Std) vs. Log(Number of paths) for 2-step geometric basket

![Comparison for 2-step geometric basket](images/log-log-slope.png)

Log(Error, Std) vs. Log(Number of paths) for quarterly one year autocallable, autocall barrier: 0.9, protection barrier: 0.65, coupon: 0.1, nominal: 100

![Comparison for 4-step 1-year autocallable](images/log-log-slope-autocall.png)
## Heston volatility model (without a local-volatility leverage surface)
$dS_t = (r-q)S_tdt + \sqrt{v_t}S_tdW_t^S$ \
$dv_t = \kappa(\theta-v_t)dt + \xi\sqrt{v_t}dW_t^v$ \
$dW^SdW^v = \rho dt$ \
$dW_t^v = \rho dW_t^S + \sqrt{1-\rho^2} dW_t^{\perp}$
* Parameters:
  - $\kappa$: mean reversion speed
  - $\theta$: long-run mean variance
  - $\xi$: volatility of volatility, (smile curvature)
  - $\rho$: correlation between $S_t$ and $\sigma_t$ (skew)
* Feller condition: $2\kappa\theta > \xi^2$
* Implementation: three independent normal vectors ($Z_v$, $Z_{\perp}$, $\epsilon_S$) and $Z_S = L\epsilon_S$ (L is the Cholesky decomposition of the correlation matrix among assets):
  $dW^S = [\rho Z_v + \sqrt{1-\rho^2}\sqrt{\frac{1}{2}}(Z_{\perp} + Z_S)]\sqrt{dt}$, \
  where $Z_{\perp}$ is  a shared factor among assets and $Z_S$ allows correlations among assets
### Quadratic-Exponential (QE) Scheme (Andersen 2008)
#### Volatility moments:
$m = E[v] = \theta - (\theta - v_t) e^{-\kappa \Delta t}$, given $\frac{dm}{d\Delta t} = \kappa(\theta - m)$ \
$g = E[v^2]$ and $\frac{dg}{d\Delta t} + 2\kappa g = 2(\kappa\theta+\xi^2)m$ \
$s^2 = \text{Var}[v^2] = E[v^2] - (E[v])^2 = g - m^2 = \frac{v_t \xi^2}{\kappa}e^{-\kappa \Delta t}(1-e^{-\kappa \Delta t}) + \frac{\theta \xi^2}{2\kappa}(1-e^{-\kappa\Delta t})^2$ 
#### Dispersion ratio: $\psi=\frac{s^2}{m^2}$
* $\psi \le \psi_c = 1.5$, high variance compared to volatility, $v(t+\Delta t) = a(b+Z)^2$, where $Z \sim N(0,1)$, scaled non-central $\chi^2$ distribution
  - $E[v] = a(b^2+1)$
  - $E[v^2] = a^2(b^4+6b^2+3)$
  - Solve for: $\psi b^4 + (2\psi-4) b^2 + \psi -2 = 0$, and $a = \frac{m}{b^2+1}$
  - $b^2 = \frac{2}{\psi}-1+\sqrt{\frac{2}{\psi}(\frac{2}{\psi}-1)}$
  - $\psi < 2$ 
* $\psi \gt \psi_c = 1.5$, volatility approach zeros, $f(v) = p\delta(v) + (1-p)\beta e^{-\beta x} I_{v > 0}$, Dirac $\delta$ mass $p$ and an exponential tail with rate $\beta$
  - $E[v] = \frac{1-p}{\beta}$
  - $E[v^2] = \frac{2(1-p)}{\beta^2}$
  - $\beta = \frac{2}{m^2+s^2} = \frac{2}{m^2(1+\psi)}$, and $p = \frac{s^2-m^2}{m^2+s^2} = \frac{\psi-1}{\psi+1}$
  - $\psi > 1$
  - When  $u \sim \text{Uniform}(0,1)$:
     $$ v = \begin{cases} 0, & \text{if } u \le p \\ \frac{1}{\beta}\text{ln}(\frac{1-p}{1-u}), & \text{if } u \gt p \end{cases}.$$


=== DIRECTORY TREE ===
.\
  |-- CMakeLists.txt\
  |-- images\
  |  |-- log-log-slope.png\
  |  |-- log-log-slope-autocall.png\
  |  |-- sobol_vs_prng.png\
  |-- include\
  |  |-- pricer\
  |  |  |-- MonteCarloEngine.hpp\
  |  |  |-- MathUtils.hpp\
  |  |  |-- TwoAssetADI.hpp\
  |  |  |-- DupireLocalVol.hpp\
  |  |  |-- HestonEngine.hpp\
  |  |  |-- Payoff.hpp\
  |  |  |-- BlackScholesCN.hpp\
  |  |  |-- HestonSLVEngine.hpp\
  |  |  |-- MonteCarloGreeks.hpp\
  |  |  |-- Parallel.hpp\
  |  |  |-- Process.hpp\
  |  |  |-- BrownianBridge.hpp\
  |  |  |-- RandomizedSobol.hpp\
  |-- tests\
  |  |-- test_two_asset_adi.cpp\
  |  |-- test_sobol_slope.cpp\
  |  |-- test_geometric_basket.cpp\
  |  |-- test_pathwise_lrm.cpp\
  |  |-- test_pde_rqmc_1d.cpp\
  |  |-- test_heston_autocall.cpp\
  |  |-- test_bridge_autocall.cpp\
  |  |-- test_margrabe.cpp\
  |  |-- test_autocall.cpp\
  |  |-- test_lrm_fd_autocall.cpp\
  |  |-- test_heston_slv.cpp\
  |  |-- test_heston_geometric_basket.cpp\
  |-- README.md\
  |-- src\
  |  |-- MonteCarloGreeks.cpp\
  |  |-- Process.cpp\
  |  |-- python\
  |  |  |-- pricer_binding.cpp\
  |  |-- HestonSLVEngine.cpp\
  |  |-- HestonEngine.cpp\
  |  |-- MonteCarloEngine.cpp\
cmake -S . -B build -G "Ninja" -DCMAKE_BUILD_TYPE=Debug \
cmake --build build -j \
cd build \
ctest --output-on-failure