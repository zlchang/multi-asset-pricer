#pragma once
#include "Payoff.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace pricer {

struct HestonParams {
    double v0 = 0.04;
    double kappa = 1.5;
    double theta = 0.04;
    double xi = 0.40;
    double rho = -0.70;
};
struct MultiAssetHestonParams {
	Eigen::VectorXd spots;
    Eigen::VectorXd rates;
    Eigen::VectorXd dividends;
    std::vector<HestonParams> heston; // size d
    Eigen::MatrixXd corr; 
};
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
class MultiAssetHeston {
private:
    MultiAssetHestonParams params_;
    Eigen::MatrixXd spotCholeskyL_;
	Eigen::VectorXd logSpots_;
	Eigen::VectorXd variances_;
    size_t numAssets_;
public:
	MultiAssetHeston(const MultiAssetHestonParams &params);
	size_t numAssets() const noexcept{ return numAssets_; }
	const Eigen::VectorXd& initialSpots() const noexcept{ return params_.spots; }
	const Eigen::VectorXd& initialLogSpots() const noexcept{ return logSpots_; }
	const Eigen::VectorXd& get_v0s() const noexcept{ return variances_; }
	void evolveStep(Eigen::VectorXd& logSpots, Eigen::VectorXd &variances, double dt, 
		const Eigen::VectorXd& z, const double psiCrit = 1.5) const;
	double stepHestonVarianceQE(double vCurr, double dt, const HestonParams& hp, const double zV, double psiCrit) const;
	double stepHestonSLVLogSpot(double logS, double vCurr, double vNext, double dt, double r, double q, const HestonParams& hp, 
		double leverageL, double zIndep) const;
	void evolveStep(Eigen::VectorXd& logSpots, Eigen::VectorXd &variances, double dt, 
	const std::vector<LeverageSlice> &leverages, const Eigen::VectorXd& z, const double psiCrit = 1.5) const;
	template <typename LocalVolFn> void evolveStep(Eigen::VectorXd& logSpots, 
			double dt, double elapsed, LocalVolFn && localVolFn, const Eigen::VectorXd& z) const;
};
template <typename LocalVolFn> void MultiAssetHeston::evolveStep(Eigen::VectorXd& logSpots, 
	double dt, double elapsed, LocalVolFn && localVolFn, const Eigen::VectorXd& z) const{
		Eigen::VectorXd corrZ = spotCholeskyL_ * z;
		const double sqDt = std::sqrt(dt);
		for (size_t j = 0; j < numAssets_; ++j) {
			const double spot = std::exp(logSpots[j]);
			const double locVol = localVolFn(j, spot, elapsed);
			const double drift = (params_.rates[j] - params_.dividends[j] - 0.5 * locVol * locVol) * dt;
			logSpots[j] += drift + locVol * sqDt * corrZ[j];
		}
}
class HestonMCEngine {

protected:
    const MultiAssetHeston& process_;
    size_t numPaths_;
    size_t numSteps_;
	size_t numReps_;
    unsigned int seed_;
	double runRep(const Payoff& payoff, double maturity, double riskFreeRate, double psiCrit, uint64_t, size_t) const;

public:
    HestonMCEngine(const MultiAssetHeston& process, size_t numPaths, size_t numSteps, size_t numReps, unsigned int seed = 42)
        : process_(process), numPaths_(numPaths), numSteps_(numSteps), numReps_(numReps), seed_(seed) {}

    MCResult price(const Payoff& payoff, double maturity, double riskFreeRate, double psiCrit = 1.5) const;
};
}