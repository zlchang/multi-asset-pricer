// src/MonteCarloEngine.cpp
#include "pricer/MonteCarloEngine.hpp"
#include "pricer/RandomizedSobol.hpp"
#include "pricer/BrownianBridge.hpp"
#include <future>
#include <random>
#include <cmath>

namespace pricer {

MCResult MonteCarloEngine::price(const Payoff& payoff, double maturity, double riskFreeRate) const {
    //std::mt19937_64 rng(seed_);
	size_t nproc = std::thread::hardware_concurrency();
	if(numPaths_ < nproc)
		nproc = numPaths_;
	if(nproc == 0) nproc = 2;
	
	const size_t numPathProc = numPaths_ / nproc;
	const size_t numPathRemn = numPaths_ % nproc;
	//printf("nproc=%zu, numPathProc=%zu\n", nproc, numPathProc);
	// Create a seed sequence from the master seed
    //std::seed_seq seq{seed_};
	//std::vector<unsigned int> thread_seeds(nproc);
    //seq.generate(thread_seeds.begin(), thread_seeds.end());

    double sumPayoffs = 0.0;
    double sumSquaredPayoffs = 0.0;

	auto run = [&](unsigned int seed, size_t npaths)->std::pair<double, double>{
		std::mt19937_64 rng(seed);
		size_t nAssets = process_.numAssets();
		std::normal_distribution<double> normDist(0.0, 1.0);
		// Pre-allocate vectors outside the simulation loop to avoid heap fragmentation
		Eigen::VectorXd spots(nAssets);
		Eigen::VectorXd Z(nAssets);
	
		double dt = maturity / static_cast<double>(numSteps_);
		double discountFactor = std::exp(-riskFreeRate * maturity);
		double localSumPayoffs = 0.0;
		double localSumSquaredPayoffs = 0.0;

		for(size_t p = 0; p < npaths; ++p){
			spots = process_.initialSpots();
			for (size_t step = 0; step < numSteps_; ++step) {
				for (size_t i = 0; i < nAssets; ++i) {
					Z[i] = normDist(rng);
				}
				process_.evolveStep(spots, dt, Z);
			}	
			double discountedPayoff = discountFactor * payoff(spots);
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
    double mean = sumPayoffs / static_cast<double>(numPaths_);
    double variance = (sumSquaredPayoffs / static_cast<double>(numPaths_)) - (mean * mean);
    double stdError = std::sqrt(variance / static_cast<double>(numPaths_));

    return {mean, stdError};
}

MCResult MonteCarloEngine::priceSobol(const Payoff& payoff, 
									double maturity,
									double riskFreeRate) const {
	size_t nproc = std::thread::hardware_concurrency();
	if(numPaths_ < nproc)
		nproc = numPaths_;
	if(nproc == 0) nproc = 2;

	const size_t numPathProc = numPaths_ / nproc;
	const size_t numPathRemn = numPaths_ % nproc;
	//printf("nproc=%zu, numPathProc=%zu\n", nproc, numPathProc);
	// Create a seed sequence from the master seed
    //std::seed_seq seq{seed_};
	//std::vector<unsigned int> thread_seeds(nproc);
    //seq.generate(thread_seeds.begin(), thread_seeds.end());

    const size_t nAssets = process_.numAssets();
    //size_t numObs = obsTimes.size();
	const size_t numObs = numSteps_;
    //double discountFactor = std::exp(-riskFreeRate * obsTimes.back());
	double discountFactor = std::exp(-riskFreeRate * maturity);

    // Allocate storage for paths: path[0] = S_0, path[1] = S(t_1), etc.

    double sumPayoffs = 0.0;
    double sumSquaredPayoffs = 0.0;
    //size_t totalPathsSimulated = numPaths_ * 2; // 2x due to antithetic pairing
	size_t dim = nAssets*numObs;

	auto run = [&](unsigned int seed, size_t npaths)->std::pair<double, double>{
		Eigen::VectorXd spot1(nAssets);
		Eigen::VectorXd spot2(nAssets);
		
		Eigen::VectorXd Z(nAssets);

		SobolEngine sobol(dim, seed);
		std::vector<double> normalPoint(dim, 0.0);
		
		double lSumPayoffs = 0.0;
		double lSumSquaredPayoffs = 0.0;
		const size_t nreps = 1u << 3;
		const size_t nri = npaths/nreps;
		const size_t nrr = npaths%nreps;
		std::vector<size_t> rpaths(nreps);
		for(size_t i = 0; i < nreps; i++){
			rpaths[i] = nri + (i < nrr ? 1 : 0);
		}
		//std::normal_distribution<double> normDist(0.0, 1.0);
		for(size_t rp = 0; rp < nreps; ++rp){
			sobol.redraw();
			for (size_t p = 0; p < rpaths[rp]; ++p) {
				sobol.nextNormal(normalPoint);
			
				//if(p == 0) printf("normalPoint=%lf seed=%ud\n", normalPoint[0], seed);
			
				double dt = maturity / static_cast<double>(numSteps_);
				//if(p == 0) printf("numSteps=%zu\n", numSteps_);
				spot1 = process_.initialSpots();
				spot2 = process_.initialSpots();
				for (size_t step = 0; step < numObs; ++step) {
					// Generate standard normal increments
					for (size_t i = 0; i < nAssets; ++i) {
						//Z[i] = normalPoint[step*nAssets+i];
						Z[i] = normalPoint[i*numObs+step];
					}
					//if(p < 5){
						//printf("%lf %lf %lf\n", Z[0], Z[1], Z[2]);
					//}
				
					process_.evolveStep(spot1, dt, Z);
					process_.evolveStep(spot2, dt, -Z);
				}

				double pay1 = payoff(spot1);
				double pay2 = payoff(spot2);

				double avgPayoff = 0.5 * (pay1 + pay2);
			
				double discountedPayoff = discountFactor * avgPayoff;
				lSumPayoffs += discountedPayoff;
				lSumSquaredPayoffs += discountedPayoff * discountedPayoff;
			}
		}
		return std::pair<double, double>{lSumPayoffs, lSumSquaredPayoffs};	
    };
	std::vector<std::future<std::pair<double, double>>> futures;
	futures.reserve(nproc);
	for(size_t i = 0; i < nproc; i++){
		size_t nps = numPathProc + (i < numPathRemn ? 1:0);
		futures.push_back(std::async(std::launch::async, run, seed_+i, nps));
	}
	for(auto &fut: futures){
		auto [lSum, lSumSquared] = fut.get();
		sumPayoffs += lSum;
		sumSquaredPayoffs += lSumSquared;
	}
    double mean = sumPayoffs / static_cast<double>(numPaths_);
    double variance = (sumSquaredPayoffs / static_cast<double>(numPaths_)) - (mean * mean);
    double stdError = std::sqrt(variance / static_cast<double>(numPaths_));

    return {mean, stdError};
}
MCResult MonteCarloEngine::pricePathDependent(const Payoff& payoff, 
                                              const std::vector<double>& obsTimes, 
                                              double riskFreeRate) const {
	size_t nproc = std::thread::hardware_concurrency();
	if(numPaths_ < nproc)
		nproc = numPaths_;
	if(nproc == 0) nproc = 2;
	
	const size_t numPathProc = numPaths_ / nproc;
	const size_t numPathRemn = numPaths_ % nproc;
	//printf("nproc=%zu, numPathProc=%zu\n", nproc, numPathProc);
	// Create a seed sequence from the master seed
    //std::seed_seq seq{seed_};
	//std::vector<unsigned int> thread_seeds(nproc);
    //seq.generate(thread_seeds.begin(), thread_seeds.end());

    const size_t nAssets = process_.numAssets();
    const size_t numObs = obsTimes.size();
    
	const size_t dim = nAssets*numObs;

    double sumPayoffs = 0.0;
    double sumSquaredPayoffs = 0.0;
    //size_t totalPathsSimulated = numPaths_ * 2; // 2x due to antithetic pairing

	auto run = [&](unsigned int seed, int npaths)->std::pair<double, double>{ 
		// Allocate storage for paths: path[0] = S_0, path[1] = S(t_1), etc.
		PathMatrix path1(numObs + 1);
		PathMatrix path2(numObs + 1); // For antithetic variates
		for (auto& p : path1) p.resize(nAssets);
		for (auto& p : path2) p.resize(nAssets);

		Eigen::VectorXd Z(nAssets);

		double lSumPayoffs = 0.0;
		double lSumSquaredPayoffs = 0.0;
		
		SobolEngine sobol(dim, seed);
		std::vector<double> normalPoint(dim, 0.0);
		
		const size_t nreps = 1u << 3;
		const size_t nri = npaths/nreps;
		const size_t nrr = npaths%nreps;
		std::vector<size_t> rpaths(nreps);
		for(size_t i = 0; i < nreps; i++){
			rpaths[i] = nri + (i < nrr ? 1 : 0);
		}
		
		for(size_t rp = 0; rp < nreps; ++rp){
			sobol.redraw();
			for (size_t p = 0; p < rpaths[rp]; ++p) {
				sobol.nextNormal(normalPoint);

				// Initialize spots
				path1[0] = process_.initialSpots();
				path2[0] = process_.initialSpots();

				double prevT = 0.0;
				for (size_t step = 0; step < numObs; ++step) {
					double t = obsTimes[step];
					double dt = t - prevT;

					// Generate standard normal increments
					for (size_t i = 0; i < nAssets; ++i) {
						Z[i] = normalPoint[i*numObs+step];
					}

					// Evolve path 1 with +Z, path 2 with -Z (Antithetic pair)
					path1[step + 1] = path1[step];
					path2[step + 1] = path2[step];

					process_.evolveStep(path1[step + 1], dt, Z);
					process_.evolveStep(path2[step + 1], dt, -Z);

					prevT = t;
				}

				auto [pay1, t1] = payoff(path1, process_.initialSpots());
				auto [pay2, t2] = payoff(path2, process_.initialSpots());
				
				const double discountFactor1 = std::exp(-riskFreeRate * obsTimes[t1-1]);
				const double discountFactor2 = std::exp(-riskFreeRate * obsTimes[t2-1]);
				
				double discountedPayoff = 0.5 * (discountFactor1 * pay1 + discountFactor2 * pay2);
			
				lSumPayoffs += discountedPayoff;
				lSumSquaredPayoffs += discountedPayoff * discountedPayoff;
			}
		}
		return std::pair<double, double>{lSumPayoffs, lSumSquaredPayoffs};	
    };
	std::vector<std::future<std::pair<double, double>>> futures;
	futures.reserve(nproc);
	for(size_t i = 0; i < nproc; i++){
		size_t nps = numPathProc + (i < numPathRemn ? 1:0);
		futures.push_back(std::async(std::launch::async, run, seed_+i, nps));
	}
	for(auto &fut: futures){
		auto [lSum, lSumSquared] = fut.get();
		sumPayoffs += lSum;
		sumSquaredPayoffs += lSumSquared;
	}
    double mean = sumPayoffs / static_cast<double>(numPaths_);
    double variance = (sumSquaredPayoffs / static_cast<double>(numPaths_)) - (mean * mean);
    double stdError = std::sqrt(variance / static_cast<double>(numPaths_));

    return {mean, stdError};
}

MCResult MonteCarloEngine::priceBBridge(const Payoff& payoff, 
                                              const std::vector<double>& obsTimes, 
                                              double riskFreeRate) const {
	size_t nproc = std::thread::hardware_concurrency();
	if(numPaths_ < nproc)
		nproc = numPaths_;
	if(nproc == 0) nproc = 2;
	
	const size_t numPathProc = numPaths_ / nproc;
	const size_t numPathRemn = numPaths_ % nproc;
	//printf("nproc=%zu, numPathProc=%zu\n", nproc, numPathProc);
	// Create a seed sequence from the master seed
    //std::seed_seq seq{seed_};
	//std::vector<unsigned int> thread_seeds(nproc);
    //seq.generate(thread_seeds.begin(), thread_seeds.end());

    const size_t nAssets = process_.numAssets();
    const size_t numObs = obsTimes.size();

	const size_t dim = nAssets*numObs;

	//const double discountFactor = std::exp(-riskFreeRate * obsTimes.back());
    double sumPayoffs = 0.0;
    double sumSquaredPayoffs = 0.0;
    //size_t totalPathsSimulated = numPaths_ * 2; // 2x due to antithetic pairing

	auto run = [&](unsigned int seed, int npaths)->std::pair<double, double>{ 
		// Allocate storage for paths: path[0] = S_0, path[1] = S(t_1), etc.
		PathMatrix path1(numObs + 1);
		PathMatrix path2(numObs + 1); // For antithetic variates
		for (auto& p : path1) p.resize(nAssets);
		for (auto& p : path2) p.resize(nAssets);

		SobolEngine sobol(dim, seed);
		std::vector<double> normalPoint(dim, 0.0);
		
		const size_t nreps = 1u << 3;
		const size_t nri = npaths/nreps;
		const size_t nrr = npaths%nreps;
		std::vector<size_t> rpaths(nreps);
		for(size_t i = 0; i < nreps; i++){
			rpaths[i] = nri + (i < nrr ? 1 : 0);
		}

		BrownianBridge bbridge(obsTimes);
	
		double lSumPayoffs = 0.0;
		double lSumSquaredPayoffs = 0.0;
		
		Eigen::MatrixXd dZ(numObs, nAssets);
		for(size_t rp = 0; rp < nreps; ++rp){
			sobol.redraw();
			for (size_t p = 0; p < rpaths[rp]; ++p) {
				sobol.nextNormal(normalPoint);

				for (size_t i = 0; i < nAssets; ++i) {
					std::vector<double> increments;
					bbridge.transformIncrements(&normalPoint[i*numObs], increments);
					dZ.col(i) = Eigen::Map<const Eigen::VectorXd>(increments.data(), increments.size());
				}
			
				// Initialize spots
				path1[0] = process_.initialSpots();
				path2[0] = process_.initialSpots();
				
				double prevT = 0.0;

				for (size_t step = 0; step < numObs; ++step) {
					double t = obsTimes[step];
					double dt = t - prevT;

					// Evolve path 1 with +Z, path 2 with -Z (Antithetic pair)
					path1[step + 1] = path1[step];
					path2[step + 1] = path2[step];
					Eigen::VectorXd sdZ= dZ.row(step);
					process_.evolveStep_dW(path1[step + 1], dt, sdZ);
					process_.evolveStep_dW(path2[step + 1], dt, -sdZ);

					prevT = t;
				}

				auto [pay1, t1] = payoff(path1, process_.initialSpots());
				auto [pay2, t2] = payoff(path1, process_.initialSpots());
				
				const double discountFactor1 = std::exp(-riskFreeRate * obsTimes[t1-1]);
				const double discountFactor2 = std::exp(-riskFreeRate * obsTimes[t2-1]);
				
				double discountedPayoff = 0.5 * (discountFactor1 * pay1 + discountFactor2 * pay2);
			
				lSumPayoffs += discountedPayoff;
				lSumSquaredPayoffs += discountedPayoff * discountedPayoff;
			}
		}
		return std::pair<double, double>{lSumPayoffs, lSumSquaredPayoffs};	
    };
	std::vector<std::future<std::pair<double, double>>> futures;
	futures.reserve(nproc);
	for(size_t i = 0; i < nproc; i++){
		size_t nps = numPathProc + (i < numPathRemn ? 1:0);
		futures.push_back(std::async(std::launch::async, run, seed_+i, nps));
	}
	for(auto &fut: futures){
		auto [lSum, lSumSquared] = fut.get();
		sumPayoffs += lSum;
		sumSquaredPayoffs += lSumSquared;
	}
    double mean = sumPayoffs / static_cast<double>(numPaths_);
    double variance = (sumSquaredPayoffs / static_cast<double>(numPaths_)) - (mean * mean);
    double stdError = std::sqrt(variance / static_cast<double>(numPaths_));

    return {mean, stdError};
}

} // namespace pricer
