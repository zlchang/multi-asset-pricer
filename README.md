=== DIRECTORY TREE === \
.\
  |— CMakeLists.txt \
  |— include \
  |  |— pricer \
  |  |  |— MonteCarloEngine.hpp \
  |  |  |— MathUtils.hpp \
  |  |  |— TwoAssetADI.hpp \
  |  |  |— DupireLocalVol.hpp \
  |  |  |— HestonEngine.hpp \
  |  |  |— Payoff.hpp \
  |  |  |— BlackScholesCN.hpp \
  |  |  |— HestonSLVEngine.hpp \
  |  |  |— MonteCarloGreeks.hpp \
  |  |  |— Process.hpp \
  |  |  |— BrownianBridge.hpp \
  |  |  |— RandomizedSobol.hpp \
  |— tests \
  |  |— test_two_asset_adi.cpp \
  |  |— test_sobol_slope.cpp \
  |  |— test_geometric_basket.cpp \
  |  |— test_pathwise_lrm.cpp \
  |  |— test_pde_rqmc_1d.cpp \
  |  |— test_bridge_autocall.cpp \
  |  |— test_margrabe.cpp \
  |  |— test_autocall.cpp \
  |  |— test_lrm_fd_autocall.cpp \
  |  |— test_heston_slv.cpp \
  |  |— test_heston_geometric_basket.cpp \
  |— README \
  |— src \
  |  |— MonteCarloGreeks.cpp \
  |  |— Process.cpp \
  |  |— HestonSLVEngine.cpp \
  |  |— HestonEngine.cpp \
  |  |— MonteCarloEngine.cpp \
cmake -S . -B build -G "Ninja" -DCMAKE_BUILD_TYPE=Debug \
cmake --build build -j \
cd build \
ctest --output-on-failure
## Pseudorandom numbers vs. Sobol quasi sequence
Comparison of random generators: PRNs, Sobol sequence with Cranley-Patterson shift, and Sobol sequence with bit Xor
![Comparison of PRNS, Sobol(Cranley-Patterson shift) and Sobol (bit Xor shift)](images/sobol_vs_prng.png)
## Heston volatility model (without a local-volatility leverage surface)
$dS_t = (r-q)S_tdt + \sqrt{v_t}S_tdW_t^S$ \
$dv_t = \kappa(\theta-v_t)dt + \xi\sqrt{v_t}dW_t^v$ \
$dW^SdW^v = \rho dt$ \
$dW_t^s = dZ_t^1, \quad dW_t^v = \rho dZ_t^1 + \sqrt{1-\rho^2} dZ_t^2$ \
Fella condition: $2\kappa\theta > \xi^2$
### Quadratic-Exponential (QE) Scheme (Andersen 2008)


