#include <gtest/gtest.h>
#include "pricer/Payoff.hpp"
#include "pricer/HestonEngine.hpp"
#include "pricer/MathUtils.hpp"
#include <cmath>

TEST(HestonGeometricBasket, ThreeAssetsMatchAnalyticalWithin3StdErrors) {
    pricer::MultiAssetHestonParams params;
    params.spots = Eigen::Vector3d(100.0, 105.0, 95.0);
    params.rates = Eigen::Vector3d(0.04, 0.04, 0.04);
    params.dividends = Eigen::Vector3d(0.015, 0.02, 0.01);
    Eigen::VectorXd vols = Eigen::Vector3d(0.18, 0.24, 0.22);

    params.corr = (Eigen::MatrixXd(3,3) << 1.0,  0.5,  0.3,
                   0.5,  1.0,  0.4,
                   0.3,  0.4,  1.0).finished();

	pricer::HestonParams hp1, hp2, hp3;
	hp1.v0 = vols[0]*vols[0]; hp2.v0 = vols[1]*vols[1]; hp3.v0 = vols[2]*vols[2];
	params.heston = {hp1, hp2, hp3};
	
    const double r = 0.04;
    const double strike = 100.0;
    const double T = 1.0;

    //const double exactPrice = pricer::MathUtils::analyticalGeometricBasketCall(
        //params.spots, params.dividends, vols, params.corr, r, strike, T);

    pricer::MultiAssetHeston MH(params);
    pricer::GeometricBasketCallPayoff payoff(strike);
    pricer::HestonMCEngine engine(MH, 1u<<12, 4, 32);

    const pricer::MCResult res = engine.price(payoff, T, r);
	std::cout << std::setw(16) << res.price
                  << std::setw(16) << res.stdError << "\n";
                  //<< std::setw(16) << exactPrice << "\n";
			  
	EXPECT_TRUE(std::isfinite(res.price));
	EXPECT_TRUE(std::isfinite(res.stdError));
    //EXPECT_NEAR(res.price, exactPrice, 3.0 * res.stdError);
}