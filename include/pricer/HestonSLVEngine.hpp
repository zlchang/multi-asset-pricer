#pragma once
#include "HestonEngine.hpp"
#include "MathUtils.hpp"
#include "RandomizedSobol.hpp"
#include "Parallel.hpp"
#include <future>
#include <random>
#include <cmath>

namespace pricer{
// Per-asset timeline of calibrated leverage slices: assetLeverage[j][k] is slice at step k
using MultiAssetLeverageGrid = std::vector<std::vector<LeverageSlice>>;

class HestonSLVMCEngine : public HestonMCEngine{
protected:
	double runRep(const MultiAssetLeverageGrid& leverageGrid, const Payoff& payoff, 
	double maturity, double riskFreeRate, double psiCrit, uint64_t seed, size_t npaths) const;
	template <typename LocalVolFn> double runLV(LocalVolFn && localVolFn, const Payoff& payoff, 
	double maturity, double riskFreeRate, uint64_t seed, size_t npaths) const;
public:
    HestonSLVMCEngine(const MultiAssetHeston& process, size_t numPaths, size_t numSteps, size_t numReps, unsigned int seed = 42)
        : HestonMCEngine(process, numPaths, numSteps, numReps, seed){}
	template <typename DupireVolFnForAsset> MultiAssetLeverageGrid calibrate(double maturity, DupireVolFnForAsset&& dupireVolFn,
		size_t numCalParticles = 16384, size_t numBins = 32, double psiCrit = 1.5) const;
    MCResult price(const MultiAssetLeverageGrid& leverageGrid, const Payoff& payoff, 
		double maturity, double riskFreeRate, double psiCrit = 1.5) const;
	template <typename LocalVolFn> MCResult price_LV(LocalVolFn && localVolFn, const Payoff& payoff, 
	double maturity, double riskFreeRate) const;
};
template <typename DupireVolFnForAsset> MultiAssetLeverageGrid HestonSLVMCEngine::calibrate(double maturity, DupireVolFnForAsset&& dupireVolFn,
		size_t numCalParticles, size_t numBins, double psiCrit) const
{
	const size_t nAssets = process_.numAssets();
	const size_t numObs = numSteps_;

	size_t dim = 2*nAssets*numObs;
// State per particle m and asset j: logS[j][m], v[j][m]
	
    PathMatrix logS(numCalParticles, Eigen::VectorXd(nAssets));
	PathMatrix vCurr(numCalParticles, Eigen::VectorXd(nAssets));

	Eigen::VectorXd Z(2 * nAssets);

	SobolEngine sobol(dim, seed_*seed_);
	sobol.redraw();
			
	double dt = maturity / static_cast<double>(numSteps_);
	for(size_t m = 0; m < numCalParticles; m++){
		logS[m] = process_.initialLogSpots();
		vCurr[m] = process_.get_v0s();
	}
	MultiAssetLeverageGrid leverageGrid(numObs, std::vector<LeverageSlice>(nAssets));
	
	// Pre-generate all particle normals for step-by-step slice calibration
    std::vector<std::vector<double>> particleNormals(numCalParticles, std::vector<double>(dim, 0.0));
    for (size_t m = 0; m < numCalParticles; ++m) {
        sobol.nextNormal(particleNormals[m]);
    }
	
    double elapsedTime = 0.0;
			
	for (size_t step = 0; step < numObs; ++step) {
		// Calibrate leverage slice at current time elapsedTime before stepping to t_{k+1}
        for (size_t j = 0; j < nAssets; ++j) {
			std::vector<double> pLogS(numCalParticles);
			std::vector<double> pVCurr(numCalParticles);
			for (size_t m = 0; m < numCalParticles; ++m) {
				pLogS[m] = logS[m][j];
				pVCurr[m] = vCurr[m][j];
			}
            leverageGrid[step][j] = calibrateLeverageSliceFromParticles(elapsedTime, pLogS, pVCurr,
                [&](double spot, double tVal) {
                    return dupireVolFn(j, spot, tVal);
                }, numBins);
        }
		const size_t base = 2 * nAssets * step;
		// Advance all particles across step k
        for (size_t m = 0; m < numCalParticles; ++m) {
			for (size_t j = 0; j < 2 * nAssets; ++j) {
				//Z[i] = normalPoint[step*nAssets+i];
				Z[j] = particleNormals[m][base + j];
			}
			process_.evolveStep(logS[m], vCurr[m], dt, leverageGrid[step], Z, psiCrit);
		}
		elapsedTime += dt;
	}
	
	return leverageGrid;	
}
template <typename LocalVolFn> MCResult HestonSLVMCEngine::price_LV(LocalVolFn && localVolFn, const Payoff& payoff, 
	double maturity, double riskFreeRate) const{
	auto reps = parallelReplications(numReps_, numPaths_, seed_, 
	[&](uint64_t sd, size_t n){
		return runLV(localVolFn, payoff, maturity, riskFreeRate, sd, n);
	});
    auto [mean, stdError] = MathUtils::summarizeScalar(reps);
    return {mean, stdError};
	}
template <typename LocalVolFn> double HestonSLVMCEngine::runLV(LocalVolFn && localVolFn, const Payoff& payoff, 
	double maturity, double riskFreeRate, uint64_t seed, size_t npaths) const{
		const size_t nAssets = process_.numAssets();
		const size_t numObs = numSteps_;
		const double dt = maturity / static_cast<double>(numObs);
		size_t dim = nAssets*numObs;
			
		PathMatrix logSpots(numObs + 1);
		PathMatrix spotsOut(numObs + 1);

		Eigen::VectorXd Z(nAssets);

		SobolEngine sobol(dim, seed);
		sobol.redraw();
		
		std::vector<double> normalPoint(dim, 0.0);
		
		double sumP = 0.0;
		for (size_t p = 0; p < npaths; ++p) {
			sobol.nextNormal(normalPoint);
			logSpots[0] = process_.initialLogSpots();
			double elapsed = 0;
			for (size_t step = 0; step < numObs; ++step) {
				// Generate standard normal increments
				const size_t base = nAssets * step;
				for (size_t i = 0; i < nAssets; ++i) {
					Z[i] = normalPoint[base + i];
				}	
				logSpots[step+1] = logSpots[step];
				process_.evolveStep(logSpots[step+1], dt, elapsed, localVolFn, Z);
				elapsed += dt;
			}
			for (size_t step = 0; step <= numObs; ++step) {
				spotsOut[step] = logSpots[step].array().exp();
			}
				
			auto [pay, tpay] = payoff(spotsOut, process_.initialSpots());
			double discountFactor = std::exp(-riskFreeRate * static_cast<double>(tpay) * dt);
			double discountedPayoff = discountFactor * pay;
			sumP += discountedPayoff;
		}
		const double invM = 1.0 / static_cast<double>(npaths);
		sumP = sumP * invM;
		return sumP;	
	}
}