#include <gtest/gtest.h>
#include "pricer/Payoff.hpp"
#include "pricer/HestonEngine.hpp"
#include "pricer/MonteCarloEngine.hpp"
#include "pricer/DupireLocalVol.hpp"
#include "pricer/HestonSLVEngine.hpp"
#include "pricer/MathUtils.hpp"
#include <cmath>

TEST(HestonAutocallable, AutocallableGBMHestonSLV) {
    pricer::MarketParams params;
    params.spots = Eigen::Vector3d(100.0, 100.0, 100.0);
    params.rates = Eigen::Vector3d(0.04, 0.04, 0.04);
    params.dividends = Eigen::Vector3d(0.02, 0.02, 0.02);
    params.vols = Eigen::Vector3d(0.20, 0.22, 0.25);
    params.corr = (Eigen::MatrixXd(3,3) << 1.0,  0.5,  0.4,
                   0.5,  1.0,  0.5,
                   0.4,  0.5,  1.0).finished();

	const double r = params.rates[0];
    const size_t numObsDates = 16; // Quarterly checks over 2 years
    const double dt = 0.25;
    std::vector<double> obsTimes(numObsDates);
    for (size_t k = 0; k < numObsDates; ++k) {
        obsTimes[k] = (k+1)*dt;
    }
	
    const double T = numObsDates*dt;
	
    pricer::MultivariateGBM gbm(params);
	
	pricer::WorstOfAutocallablePayoff autocall(obsTimes, 1.00, 0.65, 0.10, 100.0);
	
	pricer::MonteCarloEngine engine(gbm, 1u << 14, numObsDates, 32);
	const auto gbmStats = engine.pricePathDependent(autocall, obsTimes, r, true);

	pricer::MultiAssetHestonParams h_params;
    h_params.spots = params.spots;
    h_params.rates = params.rates;
    h_params.dividends = params.dividends;
    h_params.corr = params.corr;
	
	pricer::HestonParams hp1, hp2, hp3;
	hp1.v0 = hp1.theta = std::pow(params.vols[0], 2); 
	hp2.v0 = hp2.theta = std::pow(params.vols[1], 2); 
	hp3.v0 = hp3.theta = std::pow(params.vols[2], 2);
	hp1.rho = 0.; hp2.rho = 0.; hp3.rho = 0.;
	hp1.xi = 0.05; hp2.xi = 0.05; hp3.xi = 0.05;
	//xi = 0.05: the Heston price matches the GBM price within 4 standard errors plus a small floor
	h_params.heston = {hp1, hp2, hp3};

    //const double exactPrice = pricer::MathUtils::analyticalGeometricBasketCall(
        //params.spots, params.dividends, vols, params.corr, r, strike, T);

    pricer::MultiAssetHeston MH(h_params);
    pricer::HestonMCEngine h_engine(MH, 1u<<14, numObsDates, 43);

    const pricer::MCResult res = h_engine.price(autocall, T, r);
	
	pricer::MultiAssetParametricSkew adapter;
	for(size_t j = 0; j < 3; ++j){
		pricer::ParametricSkewLocalVol skewSurface{
			.s0 = params.spots[j],
			.atmVol = 0.22,
			.skew = -0.35,
			.smile = 0.15,
			.minVol = 0.05,
			.maxVol = 1.50
		};
		adapter.surfaces.push_back(skewSurface);
	}
	
	pricer::MultiAssetHestonSLV hslv(h_params);
	pricer::HestonSLVMCEngine hslv_engine(hslv, 1u<<12, numObsDates, 44);
	
	const auto leverageGrid = hslv_engine.calibrate(T, adapter, 1u << 16, 1u << 6);
	const auto slvRes = hslv_engine.price(leverageGrid, autocall, T, r);
	
	std::cout<< "GBM: "<<std::setw(16) << gbmStats.price
			<< std::setw(16) << gbmStats.stdError << "\n"
			<< "Heston: "<< std::setw(16) << res.price
			<< std::setw(16) << res.stdError << "\n"
			<< "Heston SLV: "<< std::setw(16) << slvRes.price
			<< std::setw(16) << slvRes.stdError << "\n";
                  //<< std::setw(16) << exactPrice << "\n";
	const double diff = res.price - gbmStats.price;
	const double se   = std::hypot(res.stdError, gbmStats.stdError);
	EXPECT_NEAR(diff, 0.0, 4.0 * se + 0.05);			  
	EXPECT_TRUE(std::isfinite(slvRes.price));
	EXPECT_TRUE(std::isfinite(slvRes.stdError));
    //EXPECT_NEAR(res.price, exactPrice, 3.0 * res.stdError);
}