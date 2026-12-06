## Pseudorandom numbers vs. Sobol quasi sequence
Comparison of random generators: PRNs, Sobol sequence with Cranley-Patterson shift, and Sobol sequence with bit Xor scrambling
![Comparison of PRNS, Sobol(CP shift) and Sobol (bit Xor)](images/sobol_vs_prng.png)
## Geometric Brown Motion (GBM)
### Brownian bridge
![Comparison of PRNS, Sobol(CP shift) and Sobol (bit Xor)](images/bbridge.png)
### LogN-LogE convergence using PRNs, PRNs with antithetic variate, Sobol, Sobol with Brownian Bridge, and Sobol with Brownian Bridge and antithetical variate (32 replica for Sobol sequence)
#### Example: 3-asset, initial price: [100, 105, 95], rates: [0.04, 0.04, 0.04], dividends: [0.015, 0.02, 0.1], volatilities: [0.18, 0.24, 0.22], and correlation: [[1.0,  0.5,  0.3], [0.5,  1.0,  0.4], [0.3,  0.4,  1.0]]
Log(Error, Std) vs. Log(Number of paths) for 2-step geometric basket

![Comparison for 2-step geometric basket](images/log-log-slope.png)

Log(Error, Std) vs. Log(Number of paths) for quarterly one year autocallable, autocall barrier: 0.9, protection barrier: 0.65, coupon: 0.1, nominal: 100

![Comparison for 4-step 1-year autocallable](images/log-log-slope-autocall.png)
## Heston volatility model (without a local-volatility leverage surface)
$dS_t = (r-q)S_tdt + \sqrt{v_t}S_tdW_t^S$ \
$dv_t = \kappa(\theta-v_t)dt + \xi\sqrt{v_t}dW_t^v$ \
$dW^SdW^v = \rho dt$ \
$dW_t^s = dZ_t^1, \quad dW_t^v = \rho dZ_t^1 + \sqrt{1-\rho^2} dZ_t^2$ \
Feller condition: $2\kappa\theta > \xi^2$
### Quadratic-Exponential (QE) Scheme (Andersen 2008)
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
  |-- pricer_test.ipynb\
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