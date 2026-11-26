#include "pricer/BlackScholesCN.hpp"
#include "pricer/MonteCarloGreeks.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

TEST(Week4PDETest, EuropeanCallMatchesRQMCMonteCarlo) {
    const double s0 = 100.0;
    const double strike = 100.0;
    const double r = 0.04;
    const double q = 0.015;
    const double vol = 0.22;
    const double T = 1.0;

    const auto pde = pricer::solveBlackScholesCrankNicolson(
        s0, r, q, vol, T,
        pricer::EuropeanCallPayoff(strike),
        300, 600, 6.0, 0.0, 0.0);

	pricer::MarketParams params;
    params.spots = Eigen::Vector<double, 1>(s0);
    params.rates = Eigen::Vector<double, 1>(r);
    params.dividends = Eigen::Vector<double, 1>(q);
    params.vols = Eigen::Vector<double, 1>(vol); // Near zero vol -> deterministic drift

    params.corr = Eigen::Matrix<double, 1, 1>(1.0);

    // Autocall barrier at 90%, coupon 10% p.a.
    pricer::EuropeanCallPayoff payoff(strike);

    pricer::MultivariateGBM gbm(params);
	size_t N = 1u << 18;
	constexpr size_t R = 32;
    constexpr size_t M = 4096;
	
	pricer::EstimateGreeks estimator(gbm, R*M, 4, 42);

    const auto lrm = estimator.estimateLRMGreeksRQMC(payoff, T, r);

    std::cout << "PDE Price : " << pde.price << " | RQMC Price: " << lrm.price
              << " +- " << lrm.priceStdErr << "\n"
              << "PDE Delta : " << pde.delta << " | RQMC Delta: " << lrm.delta[0]
              << " +- " << lrm.deltaStdErr[0] << "\n"
              << "PDE Gamma : " << pde.gamma << "\n";

    EXPECT_NEAR(lrm.price, pde.price, 4.0 * lrm.priceStdErr + 1e-2);
    EXPECT_NEAR(lrm.delta[0], pde.delta, 4.0 * lrm.deltaStdErr[0] + 1e-2);
}