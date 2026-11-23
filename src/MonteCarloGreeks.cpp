#include "pricer/MonteCarloGreeks.hpp"
#include "pricer/RandomizedSobol.hpp"
#include "pricer/BrownianBridge.hpp"
#include "pricer/MathUtils.hpp"
#include <future>
#include <random>
#include <cmath>
namespace pricer {
	using GreekPair = std::pair<std::vector<double>,
std::vector<std::vector<Eigen::VectorXd>>>;
// Computes Pathwise Greeks (price, delta, vega) across R Cranley-Patterson shifts
// for a single-step multi-asset GBM with independent/diagonal-vol log-normal transitions.
GreekEstimate EstimateGreeks::estimatePathwiseGreeksRQMC(
    const DifferentiablePayoff& payoff,
    double T,
    double discountRate) const
{
	size_t nproc = std::thread::hardware_concurrency();
	if(numPaths_ < nproc)
		nproc = numPaths_;
	if(nproc == 0) nproc = 2;
	
	const size_t numPathProc = numPaths_ / nproc;
	const size_t numPathRemn = numPaths_ % nproc;

    const size_t nAssets = process_.numAssets();
    const double discount = std::exp(-discountRate * T);
	double dt = T / static_cast<double>(numSteps_);
    const double sqrtDt = std::sqrt(dt);
	const size_t numObs = numSteps_;
	const size_t dim = numObs*nAssets;
	
	std::vector<double> obsTimes(numObs);
	for (size_t k = 0; k < numObs; ++k) {
        obsTimes[k] = (k+1)*dt;
    }
	auto run = [&](unsigned int seed, int npaths) -> GreekPair{
		BrownianBridge brwn(obsTimes);
		SobolEngine sampler(dim, seed);
		std::vector<double> zRaw(dim, 0.0);
	
		Eigen::VectorXd spots(nAssets);
		Eigen::VectorXd dSpot_dS0 = Eigen::VectorXd::Ones(nAssets);
		Eigen::VectorXd dSpot_dVol = Eigen::VectorXd::Zero(nAssets);
		Eigen::VectorXd gradS(nAssets);

		const size_t numReplications = 1u << 3;
		const size_t nri = npaths/numReplications;
		const size_t nrr = npaths%numReplications;
		std::vector<size_t> rpaths(numReplications);
		for(size_t i = 0; i < numReplications; i++){
			rpaths[i] = nri + (i < nrr ? 1 : 0);
		}
		Eigen::MatrixXd dZ(numObs, nAssets);
		
		std::vector<double> repPrice(numReplications, 0.0);
		std::vector<Eigen::VectorXd> repDelta(numReplications, Eigen::VectorXd::Zero(nAssets));
		std::vector<Eigen::VectorXd> repVega(numReplications, Eigen::VectorXd::Zero(nAssets));

		for (size_t rep = 0; rep < numReplications; ++rep) {
			sampler.redraw();

			double sumP = 0.0;
			Eigen::VectorXd sumD = Eigen::VectorXd::Zero(nAssets);
			Eigen::VectorXd sumV = Eigen::VectorXd::Zero(nAssets);

			size_t pathsPerRep = rpaths[rep];
			for (size_t m = 0; m < pathsPerRep; ++m) {
				sampler.nextNormal(zRaw);
				for (size_t i = 0; i < nAssets; ++i) {
					std::vector<double> increments;
					brwn.transformIncrements(&zRaw[i*numObs], increments);
					dZ.col(i) = Eigen::Map<const Eigen::VectorXd>(increments.data(), increments.size());
				}
			
				spots = process_.initialSpots();
				dSpot_dS0.setOnes();
				dSpot_dVol.setZero();
				for (size_t step = 0; step < numObs; ++step) {
					//for (Eigen::Index j = 0; j < nAssets; ++j) {
						//z[j] = zRaw[static_cast<size_t>(j)*numObs+step]*sqrtDt;
					//}
					Eigen::VectorXd z = dZ.row(step);
					process_.evolveGreeks_Pathwise(spots, dSpot_dS0, dSpot_dVol, dt, z);
				}
			
				const double discPayoff = discount * payoff(spots);
				sumP += discPayoff;

				payoff.spotGradient(spots, gradS);
				for (Eigen::Index j = 0; j < nAssets; ++j) {
					sumD[j] += discount * gradS[j] * dSpot_dS0[j];
					sumV[j] += discount * gradS[j] * dSpot_dVol[j];
				//if(j==0&&rep==0&&m==0) printf("dSdS0=%lf dSdV=%lf\n", dSpot_dS0[j], dSpot_dVol[j]);
				}
			}

			const double invM = 1.0 / static_cast<double>(pathsPerRep);
			repPrice[rep] = sumP * invM;
			repDelta[rep] = sumD * invM;
			repVega[rep] = sumV * invM;
		}
	return GreekPair{repPrice, {repDelta, repVega}};
	};

	std::vector<std::future<GreekPair>> futures;
	futures.reserve(nproc);
	for(size_t i = 0; i < nproc; i++){
		size_t nps = numPathProc + (i < numPathRemn ? 1:0);
		futures.push_back(std::async(std::launch::async, run, seed_+i, nps));
	}
	std::vector<double> sumRepPrice;
	std::vector<Eigen::VectorXd> sumRepDelta;
	std::vector<Eigen::VectorXd> sumRepVega;

	for(auto &fut: futures){
		auto [prc, greeks] = fut.get();
		for(auto rp: prc)
			sumRepPrice.push_back(rp);
		for(auto rda: greeks[0])
			sumRepDelta.push_back(rda);
		for(auto rva: greeks[1]){
			//printf("vega=%lf\n", rga[0]);
			sumRepVega.push_back(rva);
		}
	}
    GreekEstimate out;
    auto [pMean, pSe] = MathUtils::summarizeScalar(sumRepPrice);
    auto [dMean, dSe] = MathUtils::summarizeVector(nAssets, sumRepDelta);
    auto [vMean, vSe] = MathUtils::summarizeVector(nAssets, sumRepVega);

    out.price = pMean;
    out.priceStdErr = pSe;
    out.delta = std::move(dMean);
    out.deltaStdErr = std::move(dSe);
    out.vega = std::move(vMean);
    out.vegaStdErr = std::move(vSe);
    return out;
}

// Computes Likelihood Ratio Method (LRM) Delta and Vega for diagonal/independent
// vol parameterization across R Cranley-Patterson shifts.
// Uses log-density score weights on the marginal log-normal density of S_{T,j}
// (exact for uncorrelated assets; for correlated assets with Cholesky L, replace
// z[j] / (vols[j] * sqrtT) with (L^{-T} z)[j] / (vols[j] * sqrtT)).
GreekEstimate EstimateGreeks::estimateLRMGreeksRQMC(
    const DifferentiablePayoff& payoff,
    double T,
    double discountRate) const 
{		
	size_t nproc = std::thread::hardware_concurrency();
	if(numPaths_ < nproc)
		nproc = numPaths_;
	if(nproc == 0) nproc = 2;
	//nproc = 1;
	const size_t numPathProc = numPaths_ / nproc;
	const size_t numPathRemn = numPaths_ % nproc;
	
	const size_t nAssets = process_.numAssets();
    const double discount = std::exp(-discountRate * T);
	double dt = T / static_cast<double>(numSteps_);
    const double sqrtDt = std::sqrt(dt);
	const size_t numObs = numSteps_;
	const size_t dim = numObs*nAssets;
	std::vector<double> obsTimes(numObs);
	for (size_t k = 0; k < numObs; ++k) {
        obsTimes[k] = (k+1)*dt;
    }
	auto run = [&](unsigned int seed, int npaths) -> GreekPair{
		BrownianBridge brwn(obsTimes);

		SobolEngine sampler(dim, seed);
		std::vector<double> zRaw(dim, 0.0);

		Eigen::VectorXd spots(nAssets);
		Eigen::VectorXd wDelta = Eigen::VectorXd::Zero(nAssets);
		Eigen::VectorXd wVega = Eigen::VectorXd::Zero(nAssets);

		//const size_t npaths = numPaths_;
		const size_t numReplications = 1u << 3;
		const size_t nri = npaths/numReplications;
		const size_t nrr = npaths%numReplications;
		std::vector<size_t> rpaths(numReplications);
		for(size_t i = 0; i < numReplications; i++){
			rpaths[i] = nri + (i < nrr ? 1 : 0);
		}
		Eigen::MatrixXd dZ(numObs, nAssets);
		std::vector<double> repPrice(numReplications, 0.0);
		std::vector<Eigen::VectorXd> repDelta(numReplications, Eigen::VectorXd::Zero(nAssets));
		std::vector<Eigen::VectorXd> repVega(numReplications, Eigen::VectorXd::Zero(nAssets));

		for (size_t rep = 0; rep < numReplications; ++rep) {
			sampler.redraw();
			size_t pathsPerRep = rpaths[rep];
			double sumP = 0.0;
			Eigen::VectorXd sumD = Eigen::VectorXd::Zero(nAssets);
			Eigen::VectorXd sumV = Eigen::VectorXd::Zero(nAssets);
			
			for (size_t m = 0; m < pathsPerRep; ++m) {
				sampler.nextNormal(zRaw);
				for (size_t i = 0; i < nAssets; ++i) {
					std::vector<double> increments;
					brwn.transformIncrements(&zRaw[i*numObs], increments);
					dZ.col(i) = Eigen::Map<const Eigen::VectorXd>(increments.data(), increments.size());
				}
				spots = process_.initialSpots();
				wDelta.setZero();
				wVega.setZero();
				for (size_t step = 0; step < numObs; ++step) {
					//for (Eigen::Index j = 0; j < nAssets; ++j) {
					//z[j] = zRaw[static_cast<size_t>(j)*numObs+step]*sqrtDt;
					//}
					Eigen::VectorXd z = dZ.row(step);
					process_.evolveGreeks_LRM(spots, wDelta, wVega, dt, z, step);
					//if(m == 0 && step==0) printf("vega=%lf\n", wVega[0]);
				}

				const double discPayoff = discount * payoff(spots);
				sumP += discPayoff;
				
				for (Eigen::Index j = 0; j < nAssets; ++j) {
					sumD[j] += discPayoff * wDelta[j];
					sumV[j] += discPayoff * wVega[j];
				}
			}

			const double invM = 1.0 / static_cast<double>(pathsPerRep);
			repPrice[rep] = sumP * invM;
			repDelta[rep] = sumD * invM;
			repVega[rep] = sumV * invM;
		}
		return GreekPair{repPrice, {repDelta, repVega}};
	};
	
	std::vector<std::future<GreekPair>> futures;
	futures.reserve(nproc);
	for(size_t i = 0; i < nproc; i++){
		size_t nps = numPathProc + (i < numPathRemn ? 1:0);
		futures.push_back(std::async(std::launch::async, run, seed_+i, nps));
	}
	std::vector<double> sumRepPrice;
	std::vector<Eigen::VectorXd> sumRepDelta;
	std::vector<Eigen::VectorXd> sumRepVega;

	for(auto &fut: futures){
		auto [prc, greeks] = fut.get();
		for(auto rp: prc)
			sumRepPrice.push_back(rp);
		for(auto rda: greeks[0])
			sumRepDelta.push_back(rda);
		for(auto rva: greeks[1]){
			//printf("vega=%lf\n", rga[0]);
			sumRepVega.push_back(rva);
		}
	}

    GreekEstimate out;
    auto [pMean, pSe] = MathUtils::summarizeScalar(sumRepPrice);
    auto [dMean, dSe] = MathUtils::summarizeVector(nAssets, sumRepDelta);
    auto [vMean, vSe] = MathUtils::summarizeVector(nAssets, sumRepVega);

    out.price = pMean;
    out.priceStdErr = pSe;
    out.delta = std::move(dMean);
    out.deltaStdErr = std::move(dSe);
    out.vega = std::move(vMean);
    out.vegaStdErr = std::move(vSe);
    return out;
}
}