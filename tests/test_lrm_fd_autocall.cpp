#include "pricer/MonteCarloGreeks.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <iostream>

TEST(MonteCarloGreeksTestAutocallable, LRMVsFD) {
	pricer::MarketParams params;
    params.spots = Eigen::Vector3d(100.0, 100.0, 100.0);
    params.rates = Eigen::Vector3d(0.04, 0.04, 0.04);
    params.dividends = Eigen::Vector3d(0.02, 0.02, 0.02);
    params.vols = Eigen::Vector3d(0.20, 0.22, 0.25);
    params.corr = (Eigen::MatrixXd(3,3) << 1.0,  0.5,  0.4,
                   0.5,  1.0,  0.5,
                   0.4,  0.5,  1.0).finished();

	const double r = 0.04;
    const size_t numObsDates = 8; // Quarterly checks over 2 years
    const double dt = 0.25;
    std::vector<double> obsTimes(numObsDates);
    for (size_t k = 0; k < numObsDates; ++k) {
        obsTimes[k] = (k+1)*dt;
    }

	pricer::WorstOfAutocallablePayoff payoff(obsTimes, 1.00, 0.65, 0.10, 100.0);
	
    const double T = dt*static_cast<double>(numObsDates);

	pricer::MultivariateGBM gbm(params);
	
    constexpr size_t R = 32;
    constexpr size_t M = 4096;
	
	pricer::EstimateGreeks estimator(gbm, R*M, numObsDates, 42);

    const auto lrm = estimator.estimateLRMGreeksRQMC(payoff, T, r);
	const auto fd = estimator.estimateFDGreeksRQMC(payoff, T, r);

    std::cout << "LRM Price: " << lrm.price << " +- " << lrm.priceStdErr << "\n"
			  << "FD Price: " << fd.price << " +- " << fd.priceStdErr << "\n"
			  << "LRM  Delta: " << lrm.delta.transpose() << "\n"
              << "LRM Delta SE: " << lrm.deltaStdErr.transpose() << "\n"
			  << "FD  Delta: " << fd.delta.transpose() << "\n"
              << "FD Delta SE: " << fd.deltaStdErr.transpose() << "\n"
				<< "LRM  Vega : " << lrm.vega.transpose() << "\n"
              << "LRM Vega SE : " << lrm.vegaStdErr.transpose() << "\n"
			  << "FD  Vega : " << fd.vega.transpose() << "\n"
              << "FD Vega SE : " << fd.vegaStdErr.transpose() << "\n";

    EXPECT_TRUE(lrm.delta.allFinite());
	EXPECT_TRUE(fd.delta.allFinite());
    EXPECT_TRUE(lrm.vega.allFinite());
	EXPECT_TRUE(fd.vega.allFinite());

	   // LRM and FD Delta estimates should agree within combined standard errors
    for (Eigen::Index j = 0; j < 3; ++j) {
        const double seComb = std::sqrt(
            lrm.deltaStdErr[j] * lrm.deltaStdErr[j] + fd.deltaStdErr[j] * fd.deltaStdErr[j]);
        EXPECT_LT(std::abs(lrm.delta[j] - fd.delta[j]), 4.0 * seComb + 1e-4);
    }
	    // LRM and FD Vega estimates should agree within combined standard errors
    for (Eigen::Index j = 0; j < 3; ++j) {
        const double seComb = std::sqrt(
            lrm.vegaStdErr[j] * lrm.vegaStdErr[j] + fd.vegaStdErr[j] * fd.vegaStdErr[j]);
        EXPECT_LT(std::abs(lrm.vega[j] - fd.vega[j]), 4.0 * seComb + 1e-4);
    }
}