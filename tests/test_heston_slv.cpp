#include "pricer/ParametricLocalVol.hpp"
#include "pricer/HestonSLVEngine.hpp"
#include <Eigen/Dense>
#include <gtest/gtest.h>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

TEST(HestonSLVMarginalTest, CalibratedSLVMatchesLocalVolCallAcrossStrikes) {
    const double s0 = 100.0;
    const double r = 0.04;
    const double q = 0.015;
    const double maturity = 1.0;

    const size_t numSteps = 24;
    // Target local-volatility surface with negative skew and smile
    pricer::ParametricSkewLocalVol skewSurface{
        .s0 = s0,
        .atmVol = 0.22,
        .skew = -0.35,
        .smile = 0.15,
        .minVol = 0.05,
        .maxVol = 1.50
    };

    // Heston parameters (intentionally violating Feller to stress QE + leverage calibration)
    pricer::HestonParams hp{
        .v0 = 0.05,
        .kappa = 1.4,
        .theta = 0.05,
        .xi = 0.55,
        .rho = -0.2
    };

    pricer::MultiAssetHestonParams slvParams;
    slvParams.spots = (Eigen::VectorXd(1) << s0).finished();
    slvParams.rates = (Eigen::VectorXd(1) << r).finished();
    slvParams.dividends = (Eigen::VectorXd(1) << q).finished();
    slvParams.heston = {hp};
    slvParams.corr = Eigen::MatrixXd::Identity(1, 1);

	pricer::MultiAssetParametricSkew adapter;
	adapter.surfaces.push_back(skewSurface);

    // Stage 1: Calibrate leverage slices forward across particle ensemble
    pricer::MultiAssetHeston hslv(slvParams);

    constexpr size_t R = 32;
    constexpr size_t M = 1u << 14;
    const std::vector<double> strikes = {80.0, 90.0, 100.0, 110.0, 120.0};
	pricer::HestonSLVMCEngine engine(hslv, M, numSteps, R);
	const auto leverageGrid = engine.calibrate(maturity, adapter, 1u << 16, 1u << 6);
    std::cout << std::left
              << std::setw(10) << "Strike"
              << std::setw(14) << "LocVol_MC"
              << std::setw(12) << "LocVol_SE"
              << std::setw(14) << "Heston_SLV"
              << std::setw(12) << "SLV_SE"
              << std::setw(12) << "Diff" << "\n";

    for (double K : strikes) {
		pricer::EuropeanCallPayoff payoff(K);
        const auto lvBench = engine.price_LV(adapter, payoff, maturity, r);
        const auto slvRes = engine.price(leverageGrid, payoff, maturity, r);

        const double diff = slvRes.price - lvBench.price;
        const double combinedSE = std::sqrt(
            slvRes.stdError * slvRes.stdError + lvBench.stdError * lvBench.stdError);

        std::cout << std::setw(10) << K
                  << std::setw(14) << lvBench.price
                  << std::setw(12) << lvBench.stdError
                  << std::setw(14) << slvRes.price
                  << std::setw(12) << slvRes.stdError
                  << std::setw(12) << diff << "\n";

        EXPECT_TRUE(std::isfinite(slvRes.price));
        EXPECT_NEAR(slvRes.price, lvBench.price, 5.0 * combinedSE + 0.05);
    }
	//forward test
	const auto res = engine.price(leverageGrid, pricer::EuropeanCallPayoff(0.0), maturity, r);
    const double expected = s0 * std::exp(-q * maturity);
	std::cout<<"Forward test SLV: "<< std::setw(14) << res.price
                  << std::setw(12) << res.stdError
			<<"Expected: "<< std::setw(14) << expected << std::endl;
    EXPECT_NEAR(res.price, expected, 4.0 * res.stdError + 1e-3 * expected);
}