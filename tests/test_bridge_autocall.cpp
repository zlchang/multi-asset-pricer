#include "pricer/Process.hpp"
#include "pricer/Payoff.hpp"
#include "pricer/MonteCarloEngine.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

TEST(WorstOfAutocallBridgeTest, BaselineVsBrownianBridgeConvergence) {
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

	pricer::WorstOfAutocallablePayoff autocall(obsTimes, 1.00, 0.65, 0.10, 100.0);
 
    pricer::MultivariateGBM gbm(params);

    const std::vector<size_t> pathsPerRepList = {       
		1u << 8,   // 256
        1u << 10,  // 1,024
        1u << 12,  // 4,096
        1u << 14,  // 16,384
        1u << 16,  // 65,536
        1u << 18   // 262,144};
	};

    std::cout << std::left
              << std::setw(10) << "N_total"
              << std::setw(14) << "Base_Mean"
              << std::setw(13) << "Base_SE"
              << std::setw(14) << "Bridge_Mean"
              << std::setw(13) << "Bridge_SE" << "\n";
	pricer::MCResult lastBase{};
    pricer::MCResult lastBridge{};

	size_t i = 0;
	bool bbridge = true;
    for (size_t m : pathsPerRepList) {
        const size_t totalN = m;
		pricer::MonteCarloEngine engine(gbm, totalN, numObsDates, 32);
        const auto baseStats = engine.pricePathDependent(autocall, obsTimes, r, false);
        const auto bridgeStats = engine.pricePathDependent(autocall, obsTimes, r, bbridge);

        std::cout << std::setw(10) << totalN
                  << std::setw(14) << baseStats.price
                  << std::setw(13) << baseStats.stdError
                  << std::setw(14) << bridgeStats.price
                  << std::setw(13) << bridgeStats.stdError << "\n";

        EXPECT_TRUE(std::isfinite(baseStats.price));
        EXPECT_TRUE(std::isfinite(baseStats.stdError));
        EXPECT_TRUE(std::isfinite(bridgeStats.price));
        EXPECT_TRUE(std::isfinite(bridgeStats.stdError));

        lastBase = baseStats;
        lastBridge = bridgeStats;
		i++;
    }

    // Both estimators should agree within several standard errors at the largest budget
    const double combinedSE = std::sqrt(
        lastBase.stdError * lastBase.stdError + lastBridge.stdError * lastBridge.stdError);
    EXPECT_LT(std::abs(lastBase.price - lastBridge.price), 4.0 * combinedSE + 1e-6);
}