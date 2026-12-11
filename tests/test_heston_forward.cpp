#include <gtest/gtest.h>
#include "pricer/Payoff.hpp"
#include "pricer/HestonEngine.hpp"
#include "pricer/MathUtils.hpp"
#include <cmath>

TEST(HestonForwardTest, ThreeAssetsEachSpotIsMartingale) {
    pricer::MultiAssetHestonParams params;
    params.spots = Eigen::Vector3d(100.0, 105.0, 95.0);
    params.rates = Eigen::Vector3d(0.04, 0.04, 0.04);
    params.dividends = Eigen::Vector3d(0.015, 0.02, 0.01);
    Eigen::VectorXd vols = Eigen::Vector3d(0.18, 0.24, 0.22);

    params.corr = (Eigen::MatrixXd(3,3) << 1.0,  0.5,  0.3,
                   0.5,  1.0,  0.4,
                   0.3,  0.4,  1.0).finished();

	pricer::HestonParams hp1, hp2, hp3;
	hp1.v0 = hp1.theta = vols[0]*vols[0]; 
	hp2.v0 = hp2.theta = vols[1]*vols[1]; 
	hp3.v0 = hp3.theta = vols[2]*vols[2];
	hp1.rho = -0.7; hp2.rho = -0.3; hp3.rho = 0.;
	params.heston = {hp1, hp2, hp3};
	
    const double r = 0.04;
    const double strike = 100.0;
    const double T = 1.0;

    pricer::MultiAssetHeston MH(params);
    pricer::HestonMCEngine engine(MH, 1u<<14, 16, 32);
	double meanExpected = 0;
	for(size_t j = 0; j < 3; j++){
		pricer::TerminalSpotPayoff payoff(j);
		const pricer::MCResult res = engine.price(payoff, T, r);
		const double expected = params.spots[j] * std::exp(-params.dividends[j] * T); 
		meanExpected += expected;
		std::cout <<"Asset "<<j<<": "<< std::setw(16) << res.price
                  << std::setw(16) << res.stdError
				  << std::setw(16) << expected<< "\n";
			  
		EXPECT_NEAR(res.price, expected, 4.0 * res.stdError + 2e-4 * expected);
	}
	meanExpected /= 3.;
	const auto basket = engine.price(pricer::GeometricBasketCallPayoff(0.0), T, r);
	std::cout <<"Geometric Basket: "<< std::setw(16) << basket.price
                  << std::setw(16) << basket.stdError
				  << std::setw(16) << meanExpected<< "\n";
	EXPECT_GT(basket.price, 0.0);
    EXPECT_LE(basket.price, meanExpected + 4.0 * basket.stdError);

}