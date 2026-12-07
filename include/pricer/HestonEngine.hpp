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
class MultiAssetHeston {
//private:
protected:
    MultiAssetHestonParams params_;
    Eigen::MatrixXd spotCholeskyL_;
	Eigen::VectorXd logSpots_;
	Eigen::VectorXd variances_;
    size_t numAssets_;
public:
	MultiAssetHeston(const MultiAssetHestonParams &params);
	size_t numAssets() const { return numAssets_; }
	const Eigen::VectorXd& initialSpots() const { return params_.spots; }
	const Eigen::VectorXd& initialLogSpots() const { return logSpots_; }
	const Eigen::VectorXd& get_v0s() const { return variances_; }
	void evolveStep(Eigen::VectorXd& logSpots, Eigen::VectorXd &variances, double dt, 
		const Eigen::VectorXd& z, const double psiCrit = 1.5) const;
	double stepHestonVarianceQE(double vCurr, double dt, const HestonParams& hp, const double zV, double psiCrit) const;
};

class HestonMCEngine {
//private:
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