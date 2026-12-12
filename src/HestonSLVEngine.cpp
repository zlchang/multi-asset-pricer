#include "pricer/HestonSLVEngine.hpp"
#include "pricer/Parallel.hpp"

namespace pricer{
MCResult HestonSLVMCEngine::price(const MultiAssetLeverageGrid& leverageGrid, const Payoff& payoff, 
	double maturity, double riskFreeRate, double psiCrit) const {
	auto reps = parallelReplications(numReps_, numPaths_, seed_, 
	[&](uint64_t sd, size_t n){
		return runRep(leverageGrid, payoff, maturity, riskFreeRate, psiCrit, sd, n);
	});
    auto [mean, stdError] = MathUtils::summarizeScalar(reps);
    return {mean, stdError};
}
double HestonSLVMCEngine::runRep(const MultiAssetLeverageGrid& leverageGrid, const Payoff& payoff, 
	double maturity, double riskFreeRate, double psiCrit, uint64_t seed, size_t npaths) const {

    const size_t nAssets = process_.numAssets();
	const size_t numObs = numSteps_;
	const double dt = maturity / static_cast<double>(numObs);
 
	size_t dim = 2*nAssets*numObs;

	PathMatrix logSpots(numObs+1);
	PathMatrix variances(numObs+1);
	PathMatrix spotsOut(numObs+1);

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
	const double invM = 1.0 / static_cast<double>(npaths);
	sumP = sumP * invM;
		return sumP;	
}
}