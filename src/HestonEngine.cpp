#include "pricer/HestonEngine.hpp"
#include "pricer/MathUtils.hpp"
#include "pricer/RandomizedSobol.hpp"
#include <future>
#include <random>
#include <cmath>

namespace pricer {
	MultiAssetHeston::MultiAssetHeston(const MultiAssetHestonParams &params) : params_(params), numAssets_(params.spots.size()) {
		spotCholeskyL_ = MathUtils::computeCholesky(params_.corr);
		logSpots_ = Eigen::VectorXd(numAssets_);
		variances_ = Eigen::VectorXd(numAssets_);
		for(size_t j = 0; j < numAssets_; j++){
			logSpots_[j] = std::log(params.spots[j]);
			variances_[j] = params.heston[j].v0;
		}
	}
	double MultiAssetHeston::stepHestonVarianceQE(double vCurr, double dt, 
	const HestonParams& hp, const double zV, double psiCrit) const{
		const double v = std::max(vCurr, 0.0);
		const double expK = std::exp(-hp.kappa * dt);
		const double oneMinusExpK = 1.0 - expK;

		const double m = hp.theta + (v - hp.theta) * expK;
		const double s2 = (v * hp.xi * hp.xi * expK / hp.kappa) * oneMinusExpK +
                      (hp.theta * hp.xi * hp.xi / (2.0 * hp.kappa)) * oneMinusExpK * oneMinusExpK;

		if (m <= 1e-15) {
			return 0.0;
		}

		const double psi = s2 / (m * m);
		if (psi <= psiCrit) {
			const double invPsi = 1.0 / psi;
			const double b2 = 2.0 * invPsi - 1.0 + std::sqrt(2.0 * invPsi * (2.0 * invPsi - 1.0));
			const double b = std::sqrt(std::max(b2, 0.0));
			const double a = m / (1.0 + b2);
			const double term = b + zV;
			return a * term * term;
		}

		const double uV = 0.5 * std::erfc(-zV * std::sqrt(2.) / 2.);
		const double p = (psi - 1.0) / (psi + 1.0);
		if (uV <= p) {
			return 0.0;
		}
		const double beta = (1.0 - p) / m;
		return std::log((1.0 - p) / std::max(1.0 - uV, 1e-15)) / beta;
		
	}
	void MultiAssetHeston::evolveStep(Eigen::VectorXd& logSpots, Eigen::VectorXd &variances, 
									double dt, const Eigen::VectorXd& z, const double psiCrit) const{
		Eigen::VectorXd rawSpotZ(numAssets_);
		for (size_t j = 0; j < numAssets_; ++j) {
			rawSpotZ[j] = z[3 * j + 1];
		}
		Eigen::VectorXd corrSpotZ = spotCholeskyL_ * rawSpotZ;

		for (size_t j = 0; j < numAssets_; ++j) {
			const auto& hp = params_.heston[j];
			const double zV = z[3 * j + 0];
			const double zPerp = z[3 * j + 2];
			const double vNext = stepHestonVarianceQE(variances[j], dt, hp, zV, psiCrit);
			const double vBar = 0.5 * (std::max(variances[j], 0.0) + std::max(vNext, 0.0));
			const double oneMinusRho2 = std::max(1.0 - hp.rho * hp.rho, 0.0);

			// Correlate spot shock with own variance shock while preserving cross-asset corrSpotZ
			const double spotShock = hp.rho * zV + std::sqrt(oneMinusRho2) * (std::sqrt(0.5) * (corrSpotZ[j] + zPerp));

			const double drift = (params_.rates[j] - params_.dividends[j] - 0.5 * vBar) * dt;
			logSpots[j] += drift + std::sqrt(vBar * dt) * spotShock;
			variances[j] = vNext;
		}
	}

MCResult HestonMCEngine::price(const Payoff& payoff, 
									double maturity,
									double riskFreeRate, double psiCrit) const {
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
	const double dt = maturity / static_cast<double>(numObs);
    //double discountFactor = std::exp(-riskFreeRate * obsTimes.back());
	//double discountFactor = std::exp(-riskFreeRate * maturity);

    // Allocate storage for paths: path[0] = S_0, path[1] = S(t_1), etc.

    double sumPayoffs = 0.0;
    double sumSquaredPayoffs = 0.0;
    //size_t totalPathsSimulated = numPaths_ * 2; // 2x due to antithetic pairing
	size_t dim = 3*nAssets*numObs;

	auto run = [&](unsigned int seed, size_t npaths)->std::vector<double>{

		PathMatrix logSpots(numObs + 1);
		PathMatrix variances(numObs + 1);
		PathMatrix spotsOut(numObs + 1);

		Eigen::VectorXd Z(3 * nAssets);

		SobolEngine sobol(dim, seed);
		std::vector<double> normalPoint(dim, 0.0);
		
		const size_t nreps = 1u << 3;
		const size_t nri = npaths/nreps;
		const size_t nrr = npaths%nreps;
		std::vector<size_t> rpaths(nreps);
		for(size_t i = 0; i < nreps; i++){
			rpaths[i] = nri + (i < nrr ? 1 : 0);
		}
		std::vector<double> repPrice(nreps, 0.0);
		//std::normal_distribution<double> normDist(0.0, 1.0);
		for(size_t rp = 0; rp < nreps; ++rp){
			sobol.redraw();
			double sumP = 0.0;
			for (size_t p = 0; p < rpaths[rp]; ++p) {
				sobol.nextNormal(normalPoint);

				logSpots[0] = process_.initialLogSpots();
				variances[0] = process_.get_v0s();
				
				for (size_t step = 0; step < numObs; ++step) {
					// Generate standard normal increments
					const size_t base = 3 * nAssets * step;
					for (size_t i = 0; i < 3 * nAssets; ++i) {
						//Z[i] = normalPoint[step*nAssets+i];
						Z[i] = normalPoint[base + i];
					}
					logSpots[step+1] = logSpots[step];
					variances[step+1] = variances[step];
					//if(p < 5){
						//printf("%lf %lf %lf\n", Z[0], Z[1], Z[2]);
					//}
				
					process_.evolveStep(logSpots[step+1], variances[step+1], dt, Z);
				}
				for(size_t step = 0; step <= numObs; step++){
					spotsOut[step] = logSpots[step].array().exp();
				}
				
				auto [pay, tpay] = payoff(spotsOut, process_.initialSpots());
				double discountFactor = std::exp(-riskFreeRate * static_cast<double>(tpay) * dt);
				double discountedPayoff = discountFactor * pay;
				sumP += discountedPayoff;
			}
			const double invM = 1.0 / static_cast<double>(rpaths[rp]);
			repPrice[rp] = sumP * invM;
		}
		return repPrice;	
    };
	std::vector<std::future<std::vector<double>>> futures;
	futures.reserve(nproc);
	for(size_t i = 0; i < nproc; i++){
		size_t nps = numPathProc + (i < numPathRemn ? 1:0);
		futures.push_back(std::async(std::launch::async, run, seed_+i, nps));
	}
	std::vector<double> sumRepPrice;
	for(auto &fut: futures){
		std::vector<double> prc = fut.get();
		for(auto rp: prc)
			sumRepPrice.push_back(rp);
	}
    auto [mean, stdError] = MathUtils::summarizeScalar(sumRepPrice);
    return {mean, stdError};
}
}