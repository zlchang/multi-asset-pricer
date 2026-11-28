#pragma once
#include "HestonEngine.hpp"
#include "MathUtils.hpp"
#include "RandomizedSobol.hpp"
#include <future>
#include <random>
#include <cmath>

namespace pricer{

// Piece-wise linear 1D leverage slice L(x, t_k) over log-spot x = ln(S)
struct LeverageSlice {
    double time = 0.0;
    std::vector<double> logSpots;
    std::vector<double> values;

    double evaluate(double logS) const noexcept {
        if (logSpots.empty()) {
            return 1.0;
        }
        if (logS <= logSpots.front()) {
            return values.front();
        }
        if (logS >= logSpots.back()) {
            return values.back();
        }
        const auto it = std::upper_bound(logSpots.begin(), logSpots.end(), logS);
        const size_t idx = static_cast<size_t>(std::distance(logSpots.begin(), it)) - 1;
        const double x0 = logSpots[idx];
        const double x1 = logSpots[idx + 1];
        const double w = (logS - x0) / std::max(x1 - x0, 1e-12);
        return (1.0 - w) * values[idx] + w * values[idx + 1];
    }
};
// Calibrates leverage slice L(x, t) at a single time slice from particle cloud (logS_m, v_m)
// using quantile-binned conditional expectation E[v | S = exp(x)] and Dupire local vol function.
template <typename DupireLocalVolFn>
inline LeverageSlice calibrateLeverageSliceFromParticles(
    double time,
    const std::vector<double>& particleLogS,
    const std::vector<double>& particleV,
    DupireLocalVolFn&& dupireVolFn,
    size_t numBins = 40) {
    const size_t n = particleLogS.size();
    if (n != particleV.size() || n < numBins * 4) {
        throw std::invalid_argument("Insufficient particles for leverage calibration.");
    }

    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return particleLogS[a] < particleLogS[b];
    });

    LeverageSlice slice;
    slice.time = time;
    slice.logSpots.reserve(numBins);
    slice.values.reserve(numBins);

    const size_t binSize = n / numBins;
    for (size_t b = 0; b < numBins; ++b) {
        const size_t start = b * binSize;
        const size_t end = (b + 1 == numBins) ? n : (b + 1) * binSize;
        const double invCount = 1.0 / static_cast<double>(end - start);

        double meanLogS = 0.0;
        double meanV = 0.0;
        for (size_t idx = start; idx < end; ++idx) {
            const size_t p = order[idx];
            meanLogS += particleLogS[p];
            meanV += std::max(particleV[p], 1e-10);
        }
        meanLogS *= invCount;
        meanV *= invCount;

        const double spot = std::exp(meanLogS);
        const double sigmaDup = dupireVolFn(spot, time);
        const double lev = std::clamp(sigmaDup / std::sqrt(meanV), 0.1, 5.0);

        slice.logSpots.push_back(meanLogS);
        slice.values.push_back(lev);
    }

    return slice;
}
class MultiAssetHestonSLV : public MultiAssetHeston {
	public:
		MultiAssetHestonSLV(const MultiAssetHestonParams &params);
		double stepHestonSLVLogSpot(double logS, double vCurr, double vNext, double dt, double r, double q, const HestonParams& hp, 
		double leverageL, double zIndep) const;
		void evolveStep(Eigen::VectorXd& logSpots, Eigen::VectorXd &variances, double dt, 
			const std::vector<LeverageSlice> &leverages, const Eigen::VectorXd& z, const double psiCrit = 1.5) const;
		template <typename LocalVolFn> void evolveStep(Eigen::VectorXd& logSpots, Eigen::VectorXd &variances, 
			double dt, double elapsed, LocalVolFn && localVolFn, const Eigen::VectorXd& z) const;
		
};
// Per-asset timeline of calibrated leverage slices: assetLeverage[j][k] is slice at step k
using MultiAssetLeverageGrid = std::vector<std::vector<LeverageSlice>>;

class HestonSLVMCEngine{
	const MultiAssetHestonSLV& process_;
	size_t numPaths_;
    size_t numSteps_;
    unsigned int seed_;
public:
    HestonSLVMCEngine(const MultiAssetHestonSLV& process, size_t numPaths, size_t numSteps, unsigned int seed = 42)
        : process_(process), numPaths_(numPaths), numSteps_(numSteps), seed_(seed){}
	template <typename DupireVolFnForAsset> MultiAssetLeverageGrid calibrate(double maturity, DupireVolFnForAsset&& dupireVolFn,
		size_t numCalParticles = 16384, size_t numBins = 32, double psiCrit = 1.5) const;
    MCResult price(const MultiAssetLeverageGrid& leverageGrid, const Payoff& payoff, 
		double maturity, double riskFreeRate, double psiCrit = 1.5) const;
	template <typename LocalVolFn> MCResult price_LV(LocalVolFn && localVolFn, const Payoff& payoff, 
	double maturity, double riskFreeRate) const;
};
template <typename LocalVolFn> void MultiAssetHestonSLV::evolveStep(Eigen::VectorXd& logSpots, Eigen::VectorXd &variances, 
	double dt, double elapsed, LocalVolFn && localVolFn, const Eigen::VectorXd& z) const{
		Eigen::VectorXd corrZ = spotCholeskyL_ * z;
		const double sqDt = std::sqrt(dt);
		for (size_t j = 0; j < numAssets_; ++j) {
			const double spot = std::exp(logSpots[j]);
			const double locVol = localVolFn(j, spot, elapsed);
			const double drift = (params_.rates[j] - params_.dividends[j] - 0.5 * locVol * locVol) * dt;
			logSpots[j] += drift + locVol * sqDt * corrZ[j];
			variances[j] = locVol;
		}
	}
template <typename DupireVolFnForAsset> MultiAssetLeverageGrid HestonSLVMCEngine::calibrate(double maturity, DupireVolFnForAsset&& dupireVolFn,
		size_t numCalParticles, size_t numBins, double psiCrit) const
{
	const size_t nAssets = process_.numAssets();
    //size_t numObs = obsTimes.size();
	const size_t numObs = numSteps_;
    //double discountFactor = std::exp(-riskFreeRate * obsTimes.back());
	//double discountFactor = std::exp(-riskFreeRate * maturity);

    // Allocate storage for paths: path[0] = S_0, path[1] = S(t_1), etc.

    double sumPayoffs = 0.0;
    double sumSquaredPayoffs = 0.0;
    //size_t totalPathsSimulated = numPaths_ * 2; // 2x due to antithetic pairing
	size_t dim = 2*nAssets*numObs;
// State per particle m and asset j: logS[j][m], v[j][m]
	
    PathMatrix logS(numCalParticles, Eigen::VectorXd(nAssets));
	PathMatrix vCurr(numCalParticles, Eigen::VectorXd(nAssets));

	Eigen::VectorXd Z(2 * nAssets);

	SobolEngine sobol(dim, seed_);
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
	
	Eigen::VectorXd rawSpotZ(nAssets);
    Eigen::VectorXd corrSpotZ(nAssets);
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
	
	if(0){
		size_t step = 0;
		auto [lmin, lmax] = std::minmax_element(leverageGrid[step][0].values.begin(), 
			leverageGrid[step][0].values.end());
		printf("L min=%lf max=%lf\n", *lmin, *lmax);
		auto [vmin, vmax] = std::minmax_element(leverageGrid[step][0].logSpots.begin(), 
			leverageGrid[step][0].logSpots.end());
		printf("LSpots min=%lf max=%lf\n", *vmin, *vmax);
	}
	return leverageGrid;	
}
template <typename LocalVolFn> MCResult HestonSLVMCEngine::price_LV(LocalVolFn && localVolFn, const Payoff& payoff, 
	double maturity, double riskFreeRate) const{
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

		auto run = [&](unsigned int seed, size_t npaths)->std::vector<double>{

			Eigen::VectorXd logSpots(nAssets);
			Eigen::VectorXd variances(nAssets);
			Eigen::VectorXd spotsOut(nAssets);

			Eigen::VectorXd Z(nAssets);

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
			
				//if(p == 0) printf("normalPoint=%lf seed=%ud\n", normalPoint[0], seed);
			
					double dt = maturity / static_cast<double>(numSteps_);
				//if(p == 0) printf("numSteps=%zu\n", numSteps_);
					logSpots = process_.initialLogSpots();
					variances.setZero();
					double elapsed = 0;
					for (size_t step = 0; step < numObs; ++step) {
						// Generate standard normal increments
						const size_t base = nAssets * step;
						for (size_t i = 0; i < nAssets; ++i) {
							//Z[i] = normalPoint[step*nAssets+i];
							Z[i] = normalPoint[base + i];
						}
						//if(p < 5){
						//printf("%lf %lf %lf\n", Z[0], Z[1], Z[2]);
						//}				
						process_.evolveStep(logSpots, variances, dt, elapsed, localVolFn, Z);
						elapsed += dt;
					}
					for (size_t j = 0; j < nAssets; ++j) {
						spotsOut[j] = std::exp(logSpots[j]);
					}
				
					double pay = payoff(spotsOut);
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