#include "pricer/MonteCarloGreeks.hpp"
#include "pricer/TwoAssetADI.hpp"
#include <Eigen/Dense>
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

TEST(TwoAssetADITest, GeometricBasketCallMatchesCorrelatedRQMC) {
    const double s1_0 = 100.0;
    const double s2_0 = 105.0;
    const double r = 0.04;
    const double q1 = 0.015;
    const double q2 = 0.020;
    const double vol1 = 0.20;
    const double vol2 = 0.24;
    const double rho = 0.45;
    const double maturity = 1.0;
    const double strike = 100.0;

    pricer::GeometricBasketCallPayoff payoff(strike);
	
    const auto adi = pricer::solveTwoAssetADI(
        s1_0, s2_0, r, r, q1, q2, vol1, vol2, rho, r, maturity,
        payoff, 160, 140, 140, 5.5);

	pricer::MarketParams params;
    params.spots = Eigen::Vector2d(s1_0, s2_0);
    params.rates = Eigen::Vector2d(r, r);
    params.dividends = Eigen::Vector2d(q1, q2);
    params.vols = Eigen::Vector2d(vol1, vol2); // Near zero vol -> deterministic drift

	Eigen::Matrix2d corr;
    corr << 1.0, rho,
            rho, 1.0;
			
	params.corr = corr;

    pricer::MultivariateGBM gbm(params);

	constexpr size_t R = 32;
    constexpr size_t M = 4096;
	
	pricer::EstimateGreeks estimator(gbm, R*M, 4, 42);

    const auto lrm = estimator.estimateLRMGreeksRQMC(payoff, maturity, r);

    std::cout << "2D ADI Price  : " << adi.price << " | RQMC: " << lrm.price
              << " +- " << lrm.priceStdErr << "\n"
              << "2D ADI Delta1 : " << adi.delta1 << " | RQMC: " << lrm.delta[0]
              << " +- " << lrm.deltaStdErr[0] << "\n"
              << "2D ADI Delta2 : " << adi.delta2 << " | RQMC: " << lrm.delta[1]
              << " +- " << lrm.deltaStdErr[1] << "\n"
              << "2D ADI Gamma1 : " << adi.gamma1 << " | Gamma2: " << adi.gamma2
              << " | CrossGamma: " << adi.crossGamma << "\n";

    EXPECT_NEAR(lrm.price, adi.price, 4.0 * lrm.priceStdErr + 2e-2);
    EXPECT_NEAR(lrm.delta[0], adi.delta1, 4.0 * lrm.deltaStdErr[0] + 2e-2);
    EXPECT_NEAR(lrm.delta[1], adi.delta2, 4.0 * lrm.deltaStdErr[1] + 2e-2);
}