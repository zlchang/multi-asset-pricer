#include "pricer/MonteCarloGreeks.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <iostream>

TEST(MonteCarloGreeksTest, PathwiseVsLRMGeometricBasket) {
	pricer::MarketParams params;
    params.spots = Eigen::Vector3d(100.0, 105.0, 95.0);
    params.rates = Eigen::Vector3d(0.04, 0.04, 0.04);
    params.dividends = Eigen::Vector3d(0.015, 0.02, 0.01);
    params.vols = Eigen::Vector3d(0.18, 0.24, 0.22);

    Eigen::Matrix3d corr;
    corr << 1.0,  0.5,  0.3,
            0.5,  1.0,  0.4,
            0.3,  0.4,  1.0;
	params.corr = corr;
	
    const double T = 1.0;
    const double r = 0.04;
    const double strike = 100.0;
    pricer::GeometricBasketCallPayoff payoff(strike);

	pricer::MultivariateGBM gbm(params);
	
    constexpr size_t R = 32;
    constexpr size_t M = 4096;
	
	pricer::EstimateGreeks estimator(gbm, R*M, 8, 42);

    const auto pw = estimator.estimatePathwiseGreeksRQMC(payoff, T, r);
    const auto lrm = estimator.estimateLRMGreeksRQMC(payoff, T, r);
	const auto fd = estimator.estimateFDGreeksRQMC(payoff, T, r);

    std::cout << "PW  Price: " << pw.price << " +- " << pw.priceStdErr << "\n"
              << "LRM Price: " << lrm.price << " +- " << lrm.priceStdErr << "\n"
			  << "FD Price: " << fd.price << " +- " << fd.priceStdErr << "\n"
              << "PW  Delta: " << pw.delta.transpose() << "\n"
              << "PW  Delta SE: " << pw.deltaStdErr.transpose() << "\n"
			  << "LRM  Delta: " << lrm.delta.transpose() << "\n"
              << "LRM Delta SE: " << lrm.deltaStdErr.transpose() << "\n"
			  << "FD  Delta: " << fd.delta.transpose() << "\n"
              << "FD Delta SE: " << fd.deltaStdErr.transpose() << "\n"
              << "PW  Vega : " << pw.vega.transpose() << "\n"
              << "PW  Vega SE : " << pw.vegaStdErr.transpose() << "\n"
				<< "LRM  Vega : " << lrm.vega.transpose() << "\n"
              << "LRM Vega SE : " << lrm.vegaStdErr.transpose() << "\n"
			  << "FD  Vega : " << fd.vega.transpose() << "\n"
              << "FD Vega SE : " << fd.vegaStdErr.transpose() << "\n";

    EXPECT_TRUE(pw.delta.allFinite());
    EXPECT_TRUE(lrm.delta.allFinite());
	EXPECT_TRUE(fd.delta.allFinite());
    EXPECT_TRUE(pw.vega.allFinite());
    EXPECT_TRUE(lrm.vega.allFinite());
	EXPECT_TRUE(fd.vega.allFinite());

    // PW and LRM Delta estimates should agree within combined standard errors
    for (Eigen::Index j = 0; j < 3; ++j) {
        const double seComb = std::sqrt(
            pw.deltaStdErr[j] * pw.deltaStdErr[j] + lrm.deltaStdErr[j] * lrm.deltaStdErr[j]);
        EXPECT_LT(std::abs(pw.delta[j] - lrm.delta[j]), 4.0 * seComb + 1e-4);
    }
	    // PW and LRM Vega estimates should agree within combined standard errors
    for (Eigen::Index j = 0; j < 3; ++j) {
        const double seComb = std::sqrt(
            pw.vegaStdErr[j] * pw.vegaStdErr[j] + lrm.vegaStdErr[j] * lrm.vegaStdErr[j]);
        EXPECT_LT(std::abs(pw.vega[j] - lrm.vega[j]), 4.0 * seComb + 1e-4);
    }
	   // PW and FD Delta estimates should agree within combined standard errors
    for (Eigen::Index j = 0; j < 3; ++j) {
        const double seComb = std::sqrt(
            pw.deltaStdErr[j] * pw.deltaStdErr[j] + fd.deltaStdErr[j] * fd.deltaStdErr[j]);
        EXPECT_LT(std::abs(pw.delta[j] - fd.delta[j]), 4.0 * seComb + 1e-4);
    }
	    // PW and FD Vega estimates should agree within combined standard errors
    for (Eigen::Index j = 0; j < 3; ++j) {
        const double seComb = std::sqrt(
            pw.vegaStdErr[j] * pw.vegaStdErr[j] + fd.vegaStdErr[j] * fd.vegaStdErr[j]);
        EXPECT_LT(std::abs(pw.vega[j] - fd.vega[j]), 4.0 * seComb + 1e-4);
    }
}