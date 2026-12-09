// src/MonteCarloEngine.cpp
#include "pricer/MonteCarloEngine.hpp"
#include "pricer/RandomizedSobol.hpp"
#include "pricer/BrownianBridge.hpp"
#include "pricer/Parallel.hpp"
#include <future>
#include <random>
#include <cmath>

namespace pricer {

MCResult MonteCarloEngine::price(const Payoff& payoff, double maturity, double riskFreeRate, bool flag_anti) const {
	const size_t numPaths = numPaths_ * numReps_;
	size_t nproc = std::thread::hardware_concurrency();
	if(numPaths < nproc)
		nproc = numPaths;
	if(nproc == 0) nproc = 2;
	
	const size_t numPathProc = numPaths / nproc;
	const size_t numPathRemn = numPaths % nproc;

	size_t nAssets = process_.numAssets();
	size_t dim = nAssets*numSteps_;
	
    double sumPayoffs = 0.0;
    double sumSquaredPayoffs = 0.0;

	auto run = [&](unsigned int seed, size_t npaths)->std::pair<double, double>{
		
		// Pre-allocate vectors outside the simulation loop to avoid heap fragmentation
		Eigen::VectorXd spots(nAssets);
		Eigen::VectorXd Z(nAssets);
		Eigen::VectorXd spots_anti(nAssets); // For antithetic variates
		double dt = maturity / static_cast<double>(numSteps_);
		double discountFactor = std::exp(-riskFreeRate * maturity);
		double localSumPayoffs = 0.0;
		double localSumSquaredPayoffs = 0.0;
		
		PseudoEngine pseudo(dim, seed);
		std::vector<double> normalPoint(dim, 0.0);

		for(size_t p = 0; p < npaths; ++p){
			pseudo.nextNormal(normalPoint);
			spots = process_.initialSpots();
			if(flag_anti) spots_anti = process_.initialSpots();
			for (size_t step = 0; step < numSteps_; ++step) {
				for (size_t i = 0; i < nAssets; ++i) {
					Z[i] = normalPoint[step*nAssets+i];
				}
				process_.evolveStep(spots, dt, Z);
				if(flag_anti) process_.evolveStep(spots_anti, dt, -Z);
			}
			double pay = payoff(spots);
			if(flag_anti){
				pay = (payoff(spots) + payoff(spots_anti)) / 2.;
			}
			double discountedPayoff = discountFactor * pay;
			localSumPayoffs += discountedPayoff;
			localSumSquaredPayoffs += discountedPayoff * discountedPayoff;
		}
		return std::pair<double, double>{localSumPayoffs, localSumSquaredPayoffs};
	};
	std::vector<std::future<std::pair<double, double>>> futures;
	futures.reserve(nproc);
    for (size_t p = 0; p < nproc; ++p) {
		size_t npaths = numPathProc + (p < numPathRemn ? 1:0);
		futures.push_back(std::async(std::launch::async, run, seed_+p, npaths));
    }
	for(std::future<std::pair<double, double>> &fut: futures){
		const auto [lsum, lsumSquared] = fut.get();
		sumPayoffs += lsum;
		sumSquaredPayoffs += lsumSquared;
	}
    double mean = sumPayoffs / static_cast<double>(numPaths);
    double variance = (sumSquaredPayoffs / static_cast<double>(numPaths)) - (mean * mean);
    double stdError = std::sqrt(variance / static_cast<double>(numPaths));

    return {mean, stdError};
}

MCResult MonteCarloEngine::priceSobol(const Payoff& payoff, 
									double maturity,
									double riskFreeRate, bool flag_bbridge, bool flag_anti) const {
	std::vector<double> obsTimes(numSteps_);
    for (size_t k = 0; k < numSteps_; ++k) {
        obsTimes[k] = static_cast<double>(k+1)*maturity/static_cast<double>(numSteps_);
    }
	return pricePathDependent(payoff, obsTimes, riskFreeRate, flag_bbridge, flag_anti);
}
MCResult MonteCarloEngine::pricePathDependent(const Payoff& payoff, 
                                              const std::vector<double>& obsTimes, 
                                              double riskFreeRate, bool flag_bbridge, bool flag_anti) const { 
	auto reps = parallelReplications(numReps_, numPaths_, seed_, 
	[&](uint64_t sd, size_t n){
		return runRep(payoff, obsTimes, riskFreeRate, flag_bbridge, flag_anti, sd, n);
	});
    auto [mean, stdError] = MathUtils::summarizeScalar(reps);
    return {mean, stdError};
}
double MonteCarloEngine::runRep(const Payoff& payoff, const std::vector<double>& obsTimes, 
	double riskFreeRate, bool flag_bbridge, bool flag_anti, uint64_t seed, size_t npaths) const{ 
		
	const size_t nAssets = process_.numAssets();
    const size_t numObs = obsTimes.size();
	const size_t dim = nAssets*numObs;
	// Allocate storage for paths: path[0] = S_0, path[1] = S(t_1), etc.
	PathMatrix path1(numObs + 1);
	// For antithetic variates size_t totalPathsSimulated = numPaths_ * 2; 
	PathMatrix path2(numObs + 1); 
	for (auto& p : path1) p.resize(nAssets);
	for (auto& p : path2) p.resize(nAssets);

	BrownianBridge bbridge(obsTimes);
	Eigen::MatrixXd dZ(numObs, nAssets);
		
	SobolEngine sobol(dim, seed);
	sobol.redraw();
	
	std::vector<double> normalPoint(dim, 0.0);
	
	double meanP = 0;
	for (size_t p = 0; p < npaths; ++p) {
		sobol.nextNormal(normalPoint);
		double prevT = 0.0, dt = 0, tt = 0;
		if(flag_bbridge){
			for (size_t i = 0; i < nAssets; ++i) {
				std::vector<double> increments;
				bbridge.transformIncrements(&normalPoint[i*numObs], increments);
				dZ.col(i) = Eigen::Map<const Eigen::VectorXd>(increments.data(), increments.size());
			}
		}else{
			// Generate standard normal increments
			for (size_t step = 0; step < numObs; ++step) {
				tt = obsTimes[step];
				dt = tt - prevT;
				for (size_t i = 0; i < nAssets; ++i) {
					dZ(step, i) = normalPoint[i*numObs+step]*std::sqrt(dt);
				}
				prevT = tt;
			}
		}					
		// Initialize spots
		path1[0] = process_.initialSpots();
		if(flag_anti) path2[0] = process_.initialSpots();

		prevT = 0;
		for (size_t step = 0; step < numObs; ++step) {
			tt = obsTimes[step];
			dt = tt - prevT;
			// Evolve path 1 with +Z, path 2 with -Z (Antithetic pair)
			path1[step + 1] = path1[step];
			Eigen::VectorXd sdZ= dZ.row(step);
			process_.evolveStep_dW(path1[step + 1], dt, sdZ);
			if(flag_anti){
				path2[step + 1] = path2[step];
				process_.evolveStep_dW(path2[step + 1], dt, -sdZ);
			}
			prevT = tt;
		}

		auto [pay1, t1] = payoff(path1, process_.initialSpots());
		const double discountFactor1 = std::exp(-riskFreeRate * obsTimes[t1-1]);
		double discountedPayoff = discountFactor1 * pay1;
		if(flag_anti){
			auto [pay2, t2] = payoff(path2, process_.initialSpots());
			const double discountFactor2 = std::exp(-riskFreeRate * obsTimes[t2-1]);
			discountedPayoff = 0.5 * (discountedPayoff + discountFactor2 * pay2);
		}
			
		meanP += discountedPayoff;
	}
	const double invM = 1.0 / static_cast<double>(npaths);
	meanP *= invM;
	return meanP;	
}
} // namespace pricer
