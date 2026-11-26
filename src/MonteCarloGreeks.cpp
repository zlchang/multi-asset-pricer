#include "pricer/MonteCarloGreeks.hpp"
#include "pricer/RandomizedSobol.hpp"
#include "pricer/BrownianBridge.hpp"
#include "pricer/MathUtils.hpp"
#include <future>
#include <random>
#include <cmath>
namespace pricer {
// Computes Likelihood Ratio Method (LRM) Delta and Vega for diagonal/independent
// vol parameterization across R Cranley-Patterson shifts.
// Uses log-density score weights on the marginal log-normal density of S_{T,j}
// (exact for uncorrelated assets; for correlated assets with Cholesky L, replace
// z[j] / (vols[j] * sqrtT) with (L^{-T} z)[j] / (vols[j] * sqrtT)).
GreekEstimate EstimateGreeks::estimateLRMGreeksRQMC(
    const Payoff& payoff,
    double T,
    double discountRate, size_t select) const 
{		
	size_t nproc = std::thread::hardware_concurrency();
	if(numPaths_ < nproc)
		nproc = numPaths_;
	if(nproc == 0) nproc = 2;
	//nproc = 1;
	const size_t numPathProc = numPaths_ / nproc;
	const size_t numPathRemn = numPaths_ % nproc;
	
	const size_t nAssets = process_.numAssets();
    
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

		PathMatrix spots(numObs+1, Eigen::VectorXd::Zero(nAssets));
		PathMatrix wDelta(numObs+1, Eigen::VectorXd::Zero(nAssets));
		PathMatrix wVega(numObs+1, Eigen::VectorXd::Zero(nAssets));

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
				spots[0] = process_.initialSpots();
				wDelta[0].setZero();
				wVega[0].setZero();
				double prev_T = 0;
				for (size_t step = 0; step < numObs; ++step) {
					//for (Eigen::Index j = 0; j < nAssets; ++j) {
					//z[j] = zRaw[static_cast<size_t>(j)*numObs+step]*sqrtDt;
					//}
					Eigen::VectorXd z = dZ.row(step);
					spots[step+1] = spots[step];
					wDelta[step+1] = wDelta[step];
					wVega[step+1] = wVega[step];
					double dT = obsTimes[step] - prev_T;
					prev_T = obsTimes[step];
					process_.evolveGreeks_LRM(spots[step+1], wDelta[step+1], wVega[step+1], dT, z, select*step);
					//if(m == 0 && step==0) printf("vega=%lf\n", wVega[0]);
				}

				auto [pay, tt] = payoff(spots, process_.initialSpots());
				
				const double discount = std::exp(-discountRate * obsTimes[tt-1]);
				
				double discPayoff = discount * pay;
				sumP += discPayoff;
				for (Eigen::Index j = 0; j < nAssets; ++j) {
					sumD[j] += discPayoff * wDelta[tt][j];
					sumV[j] += discPayoff * wVega[tt][j];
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
    const double sqrtT = std::sqrt(T);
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
GreekEstimate EstimateGreeks::estimateFDGreeksRQMC(
    const Payoff& payoff,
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
    double dt = T / static_cast<double>(numSteps_);
    const double sqrtDt = std::sqrt(dt);
	const size_t numObs = numSteps_;
	const size_t dim = numObs*nAssets;
	std::vector<double> obsTimes(numObs);
	for (size_t k = 0; k < numObs; ++k) {
        obsTimes[k] = (k+1)*dt;
    }
	const Eigen::VectorXd initialSpots = process_.initialSpots();
	const Eigen::VectorXd sigma = process_.get_vols();
	
	auto run = [&](unsigned int seed, int npaths) -> GreekPair{
		BrownianBridge brwn(obsTimes);

		SobolEngine sampler(dim, seed);
		std::vector<double> zRaw(dim, 0.0);

		PathMatrix spots(numObs+1, Eigen::VectorXd::Zero(nAssets));
		//PathMatrix wDelta(numObs+1, Eigen::VectorXd::Zero(nAssets));
		//PathMatrix wVega(numObs+1, Eigen::VectorXd::Zero(nAssets));

		
		PathMatrix spotsPlus(numObs+1, Eigen::VectorXd::Zero(nAssets));
		PathMatrix spotsMinus(numObs+1, Eigen::VectorXd::Zero(nAssets));
		PathMatrix spotsSigmaPlus(numObs+1, Eigen::VectorXd::Zero(nAssets));
		Eigen::VectorXd sigmaPlus(nAssets);
		PathMatrix spotsSigmaMinus(numObs+1, Eigen::VectorXd::Zero(nAssets));
		Eigen::VectorXd sigmaMinus(nAssets);
		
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
				spots[0] = initialSpots;
				double prev_T = 0;
				for (size_t step = 0; step < numObs; ++step) {
					double dT = obsTimes[step] - prev_T;
					prev_T = obsTimes[step];
					Eigen::VectorXd z = dZ.row(step);
					spots[step+1] = spots[step];
					process_.evolveStep_dW(spots[step+1], dT, z);
				}
				auto [pay, tt] = payoff(spots, initialSpots);
				const double discount = std::exp(-discountRate * obsTimes[tt-1]);
				const double discPayoff = discount * pay;
				sumP += discPayoff;
				const double frac = 0.01;
				spotsSigmaPlus[0] = initialSpots;
				spotsSigmaMinus[0] = initialSpots;
				for (Eigen::Index i = 0; i < nAssets; ++i) {
					spotsPlus[0] = initialSpots;
					spotsMinus[0] = initialSpots;
					sigmaPlus = sigma;
					sigmaMinus = sigma;
					
					spotsPlus[0][i] *= (1. + frac);
					spotsMinus[0][i] *= (1 - frac);
					sigmaPlus[i] *= (1 + frac);
					sigmaMinus[i] *= (1 - frac);
					prev_T = 0;
					for (size_t step = 0; step < numObs; ++step) {
						double dT = obsTimes[step] - prev_T;
						prev_T = obsTimes[step];
						//for (Eigen::Index j = 0; j < nAssets; ++j) {
						//z[j] = zRaw[static_cast<size_t>(j)*numObs+step]*sqrtDt;
						//}
						Eigen::VectorXd z = dZ.row(step);
						spotsPlus[step+1] = spotsPlus[step];
						process_.evolveStep_dW(spotsPlus[step+1], dT, z);
						spotsMinus[step+1] = spotsMinus[step];
						process_.evolveStep_dW(spotsMinus[step+1], dT, z);
						spotsSigmaPlus[step+1] = spotsSigmaPlus[step];						
						process_.evolveStep_dSigma(spotsSigmaPlus[step+1], sigmaPlus, dT, z);
						spotsSigmaMinus[step+1] = spotsSigmaMinus[step];
						process_.evolveStep_dSigma(spotsSigmaMinus[step+1], sigmaMinus, dT, z);
					//if(m == 0 && step==0) printf("vega=%lf\n", wVega[0]);
					}
					//Delta
					auto [payPlus, tPlus] = payoff(spotsPlus, initialSpots);
					payPlus *= std::exp(-discountRate * obsTimes[tPlus-1]);
					auto [payMinus, tMinus] = payoff(spotsMinus, initialSpots);
					payMinus *= std::exp(-discountRate * obsTimes[tMinus-1]);
					//Vega
					auto [paySigmaPlus, tSigmaPlus] = payoff(spotsSigmaPlus, initialSpots);
					paySigmaPlus *= std::exp(-discountRate * obsTimes[tSigmaPlus-1]);
					auto [paySigmaMinus, tSigmaMinus] = payoff(spotsSigmaMinus, initialSpots);
					paySigmaMinus *= std::exp(-discountRate * obsTimes[tSigmaMinus-1]);
					
					wDelta[i] = (payPlus - payMinus)/(frac*2*initialSpots[i]);
					wVega[i] = (paySigmaPlus - paySigmaMinus)/(sigmaPlus[i] - sigmaMinus[i]);
				}
				
				for (Eigen::Index j = 0; j < nAssets; ++j) {
					sumD[j] += wDelta[j];
					sumV[j] += wVega[j];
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