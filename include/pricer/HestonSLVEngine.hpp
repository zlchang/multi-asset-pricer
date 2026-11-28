#pragma once
#include "HestonEngine.hpp"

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
		size_t numCalParticles = 16384, size_t numBins = 40, double psiCrit = 1.5) const;
    MCResult price(const MultiAssetLeverageGrid& leverageGrid, const Payoff& payoff, 
		double maturity, double riskFreeRate, double psiCrit = 1.5) const;

};
}