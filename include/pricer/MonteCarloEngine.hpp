// include/pricer/MonteCarloEngine.hpp
#pragma once
#include "Process.hpp"
#include "Payoff.hpp"
#include <cstddef>
#include <atomic>
#include <thread>

namespace pricer {

class MonteCarloEngine {
//private:
protected:
    const MultivariateGBM& process_;
    size_t numPaths_;
    size_t numSteps_;
	size_t numReps_;
    uint64_t seed_;
	double runRep(const Payoff& payoff, const std::vector<double>& obsTimes, 
		double riskFreeRate, bool flag_bbridge, bool flag_anti, uint64_t seed, size_t npaths) const;
public:
    MonteCarloEngine(const MultivariateGBM& process, size_t numPaths, size_t numSteps, size_t numReps = 32, unsigned int seed = 42)
        : process_(process), numPaths_(numPaths), numSteps_(numSteps), numReps_(numReps), seed_(seed) {}

    MCResult price(const Payoff& payoff, double maturity, double riskFreeRate, bool flag_anti = false) const;
	MCResult pricePathDependent(const Payoff& payoff, const std::vector<double>& obsTimes, double riskFreeRate, bool flag_bbridge = true, bool flag_anti = false) const;
	MCResult priceSobol(const Payoff& payoff, double maturity, double riskFreeRate, bool flag_bbridge = true, bool flag_anti = false) const;
};

} // namespace pricer
