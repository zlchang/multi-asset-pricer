#include "pricer/HestonEngine.hpp"
#include "pricer/MathUtils.hpp"
#include "pricer/RandomizedSobol.hpp"
#include "pricer/Parallel.hpp"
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
	double MultiAssetHeston::stepHestonSLVLogSpot(double logS, double vCurr, double vNext, double dt, double r, double q, const HestonParams& hp, 
		double leverageL, double zIndep) const{
	const double vBar = 0.5 * (std::max(vCurr, 0.0) + std::max(vNext, 0.0));
    const double l2 = leverageL * leverageL;
    const double oneMinusRho2 = std::max(1.0 - hp.rho * hp.rho, 0.0);

    const double drift = (r - q - 0.5 * l2 * vBar) * dt;
    const double rhoTerm =
        (hp.rho * leverageL / hp.xi) * (std::max(vNext, 0.0) - std::max(vCurr, 0.0) - hp.kappa * (hp.theta - vBar) * dt);
    const double diffTerm =
        leverageL * std::sqrt(oneMinusRho2 * vBar * dt) * zIndep;

    return logS + drift + rhoTerm + diffTerm;
}
	void MultiAssetHeston::evolveStep(Eigen::VectorXd& logSpots, Eigen::VectorXd &variances, double dt, 
	const std::vector<LeverageSlice> &leverages, const Eigen::VectorXd& z, const double psiCrit) const{
		Eigen::VectorXd rawSpotZ(numAssets_);
		for (size_t j = 0; j < numAssets_; ++j) {
			rawSpotZ[j] = z[2 * j + 1];
		}
		Eigen::VectorXd corrSpotZ = spotCholeskyL_ * rawSpotZ;

		for (size_t j = 0; j < numAssets_; ++j) {
			const auto& hp = params_.heston[j];
			const double zV = z[2 * j + 0];

			const double vNext = stepHestonVarianceQE(variances[j], dt, hp, zV, psiCrit);
			const double lev = leverages[j].evaluate(logSpots[j]);

			logSpots[j] = stepHestonSLVLogSpot(logSpots[j], variances[j], vNext, dt,
                        params_.rates[j], params_.dividends[j], hp, lev, corrSpotZ[j]);
			variances[j] = vNext;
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
			rawSpotZ[j] = z[2 * j + 1];
		}
		Eigen::VectorXd corrSpotZ = spotCholeskyL_ * rawSpotZ;

		for (size_t j = 0; j < numAssets_; ++j) {
			const auto& hp = params_.heston[j];
			const double zV = z[2 * j + 0];
			const double vNext = stepHestonVarianceQE(variances[j], dt, hp, zV, psiCrit);
			logSpots[j] = stepHestonSLVLogSpot(logSpots[j], variances[j], vNext, dt, params_.rates[j], params_.dividends[j], hp, 
		1.0, corrSpotZ[j]);
			variances[j] = vNext;
		}
	}

MCResult HestonMCEngine::price(const Payoff& payoff, 
									double maturity,
									double riskFreeRate, double psiCrit) const {
	auto reps = parallelReplications(numReps_, numPaths_, seed_, 
	[&](uint64_t sd, size_t n){
		return runRep(payoff, maturity, riskFreeRate, psiCrit, sd, n);
	}); 
    auto [mean, stdError] = MathUtils::summarizeScalar(reps);
    return {mean, stdError};
}
double HestonMCEngine::runRep(const Payoff& payoff, 
	double maturity, double riskFreeRate, double psiCrit, 
	uint64_t seed, size_t npaths) const {
    const size_t nAssets = process_.numAssets();
	const size_t numObs = numSteps_;
	const double dt = maturity / static_cast<double>(numObs);

	size_t dim = 2*nAssets*numObs;

	PathMatrix logSpots(numObs + 1);
	PathMatrix variances(numObs + 1);
	PathMatrix spotsOut(numObs + 1);

	Eigen::VectorXd Z(2 * nAssets);

	SobolEngine sobol(dim, seed);
	sobol.redraw();
	std::vector<double> normalPoint(dim, 0.0);

	double sumP = 0.0;
	for (size_t p = 0; p < npaths; ++p) {
		sobol.nextNormal(normalPoint);
		logSpots[0] = process_.initialLogSpots();
		variances[0] = process_.get_v0s();
				
		for (size_t step = 0; step < numObs; ++step) {
			// Generate standard normal increments
			const size_t base = 2 * nAssets * step;
			for (size_t i = 0; i < 2 * nAssets; ++i) {
				Z[i] = normalPoint[base + i];
			}
			logSpots[step+1] = logSpots[step];
			variances[step+1] = variances[step];
				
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
	const double invM = 1.0 / static_cast<double>(npaths);
	sumP = sumP * invM;
	return sumP;
}
}