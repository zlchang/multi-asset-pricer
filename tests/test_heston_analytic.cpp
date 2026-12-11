#include "pricer/HestonEngine.hpp"
#include "pricer/HestonAnalytic.hpp"
#include <Eigen/Dense>
#include <gtest/gtest.h>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

TEST(HestonAnalyticTest, EuropeanCallAcrossStrikes) {
    const double s0 = 100.0;
    const double r = 0.04;
    const double q = 0.015;
    const double maturity = 1.0;

    // Heston parameters (intentionally violating Feller to stress QE + leverage calibration)
    const pricer::HestonParams hp{
		.v0 = 0.04,
		.kappa = 1.5,
		.theta = 0.04,
		.xi = 0.40,
		.rho = -0.70,
	};

    pricer::MultiAssetHestonParams params;
    params.spots = (Eigen::VectorXd(1) << s0).finished();
    params.rates = (Eigen::VectorXd(1) << r).finished();
    params.dividends = (Eigen::VectorXd(1) << q).finished();
    params.heston = {hp};
    params.corr = Eigen::MatrixXd::Identity(1, 1);

    pricer::MultiAssetHeston hes(params);

    constexpr size_t R = 32;
    constexpr size_t M = 1u << 12;
	const size_t numSteps = 4;
    const std::vector<double> strikes = {80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0};
	pricer::HestonMCEngine engine(hes, M, numSteps, R);
	
	// 1. Precompute once (takes ~15-30 microseconds)
    pricer::CachedHestonPricer analytic(s0, r, q, maturity, hp, 100.0, 1000);

    // 2. Price an entire option chain (each strike takes < 1 microsecond)
    std::vector<double> res_a = analytic.price_chain(strikes);

    std::cout << std::left
              << std::setw(10) << "Strike"
              << std::setw(14) << "Heston"
              << std::setw(12) << "Hesto_SE"
              << std::setw(14) << "Analytic"
              << std::setw(12) << "Diff" << "\n";

    for (size_t i = 0; i < strikes.size(); ++i) {
		double K = strikes[i];
		pricer::EuropeanCallPayoff payoff(K);
        const auto res = engine.price(payoff, maturity, r);

        const double diff = res.price - res_a[i];
        const double combinedSE = res.stdError;
		
        std::cout << std::setw(10) << K
                  << std::setw(14) << res.price
                  << std::setw(12) << res.stdError
                  << std::setw(14) << res_a[i]
                  << std::setw(12) << diff << "\n";

        EXPECT_TRUE(std::isfinite(res.price));
        EXPECT_NEAR(res.price, res_a[i], 4.0 * combinedSE + 0.03);
    }
}	