#include "pricer/HestonSLVEngine.hpp"

namespace pricer{
	MultiAssetHestonSLV::MultiAssetHestonSLV(const MultiAssetHestonParams &params) : MultiAssetHeston(params) {
	}
	
double MultiAssetHestonSLV :: stepHestonSLVLogSpot(double logS, double vCurr, double vNext, double dt, double r, double q, const HestonParams& hp, 
		double leverageL, double zIndep) const{
	const double vBar = 0.5 * (std::max(vCurr, 0.0) + std::max(vNext, 0.0));
    const double l2 = leverageL * leverageL;
    const double oneMinusRho2 = std::max(1.0 - hp.rho * hp.rho, 0.0);

    const double drift = (r - q - 0.5 * l2 * vBar) * dt;
    const double rhoTerm =
        (hp.rho * leverageL / hp.xi) * (vNext - vCurr - hp.kappa * (hp.theta - vBar) * dt);
    const double diffTerm =
        leverageL * std::sqrt(oneMinusRho2 * vBar * dt) * zIndep;

    return logS + drift + rhoTerm + diffTerm;
}
void MultiAssetHestonSLV::evolveStep(Eigen::VectorXd& logSpots, Eigen::VectorXd &variances, double dt, 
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
MCResult HestonSLVMCEngine::price(const MultiAssetLeverageGrid& leverageGrid, const Payoff& payoff, 
	double maturity, double riskFreeRate, double psiCrit) const {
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
	size_t dim = 2*nAssets*numObs;

	auto run = [&](unsigned int seed, size_t npaths)->std::vector<double>{

		PathMatrix logSpots(numObs+1);
		PathMatrix variances(numObs+1);
		PathMatrix spotsOut(numObs+1);

		Eigen::VectorXd Z(2 * nAssets);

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
					const size_t base = 2 * nAssets * step;
					for (size_t i = 0; i < 2 * nAssets; ++i) {
						//Z[i] = normalPoint[step*nAssets+i];
						Z[i] = normalPoint[base + i];
					}
					logSpots[step+1] = logSpots[step];
					variances[step+1] = variances[step];
					process_.evolveStep(logSpots[step+1], variances[step+1], dt, leverageGrid[step], Z, psiCrit);
				}
				
				for (size_t step = 0; step <= numObs; ++step) {
					spotsOut[step] = logSpots[step].array().exp();
				}
				
				auto [pay, tpay] = payoff(spotsOut, process_.initialSpots());//, process_.initialSpots());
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