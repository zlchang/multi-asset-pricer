#pragma once
#include "pricer/RandomizedSobol.hpp"
#include "pricer/Process.hpp"
#include "pricer/Payoff.hpp"
#include "pricer/MonteCarloEngine.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace pricer {

struct GreekEstimate {
    double price = 0.0;
    double priceStdErr = 0.0;
    Eigen::VectorXd delta;
    Eigen::VectorXd deltaStdErr;
    Eigen::VectorXd vega;
    Eigen::VectorXd vegaStdErr;
};
using GreekPair = std::pair<double, std::vector<Eigen::VectorXd>>;
class EstimateGreeks: public MonteCarloEngine{
	public:
		EstimateGreeks(const MultivariateGBM& process, size_t numPaths, size_t numSteps, unsigned int seed = 42) 
						: MonteCarloEngine(process, numPaths, numSteps, seed){
		
		}
		using evovleGreeks = void (MultivariateGBM::*)(Eigen::VectorXd &spots, Eigen::VectorXd &dSpot_dS0, Eigen::VectorXd &dSpot_dVol,
	double dt, const Eigen::VectorXd& dW) const;

		GreekEstimate estimatePathwiseGreeksRQMC(const DifferentiablePayoff& payoff, 
			double maturity, double riskFreeRate) const;
		GreekEstimate estimateLRMGreeksRQMC(const Payoff& payoff,
			double maturity, double riskFreeRate, size_t select = 1) const;
		GreekEstimate estimateFDGreeksRQMC(const Payoff& payoff,
			double maturity, double riskFreeRate) const;
	protected:
		GreekEstimate get_estimate(const std::vector<GreekPair> &replicas) const;
		GreekPair runPathwise(const DifferentiablePayoff& payoff, 
			double maturity, double riskFreeRate, uint64_t, size_t) const;
		GreekPair runLRM(const Payoff& payoff,
			double maturity, double riskFreeRate, size_t select, uint64_t, size_t) const;
		GreekPair runFD(const Payoff& payoff,
			double maturity, double riskFreeRate, uint64_t, size_t) const;
};

} // namespace pricer