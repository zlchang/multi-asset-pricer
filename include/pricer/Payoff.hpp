// include/pricer/Payoff.hpp
#pragma once
#include <Eigen/Dense>
#include <algorithm>

namespace pricer {

struct MCResult {
    double price;
    double stdError;
};
// Represents a path of asset prices across discrete observation times:
// dimensions: [numSteps + 1][numAssets] (or stored linearly for cache locality)
using PathMatrix = std::vector<Eigen::VectorXd>;

class Payoff {
public:
    virtual ~Payoff() = default;
    // Evaluates payoff given asset prices at maturity S_T
    virtual double operator()(const Eigen::VectorXd& terminalSpots) const{
		return operator()(PathMatrix{terminalSpots}, terminalSpots).first;
	}
	virtual std::pair<double, size_t> operator()(const PathMatrix& path, const Eigen::VectorXd& initialSpots) const = 0;
};
// Interface for payoffs that support pathwise partial derivatives w.r.t. terminal spots S_T
class DifferentiablePayoff : public Payoff {
public:
    virtual ~DifferentiablePayoff() = default;
    //virtual double value(const Eigen::VectorXd& spots) const = 0;
    // Fills gradSpots[j] = d(Payoff)/d(spots[j])
    virtual void spotGradient(const Eigen::VectorXd& spots, Eigen::VectorXd& gradSpots) const = 0;
};

// Exchange Option: max(S_1(T) - S_2(T), 0)
class MargrabeExchangePayoff : public Payoff {
public:
	using Payoff::operator();
	std::pair<double, size_t> operator()(const PathMatrix& path, const Eigen::VectorXd& initialSpots) const override { 
		const Eigen::VectorXd &terminalSpots = path.back();
		return {std::max(terminalSpots[0] - terminalSpots[1], 0.0), path.size()-1};
	}
};
class TerminalSpotPayoff : public pricer::Payoff {
    size_t i_;
public:
    explicit TerminalSpotPayoff(size_t i) : i_(i) {}
    using pricer::Payoff::operator();
    std::pair<double, size_t> operator()(const pricer::PathMatrix& path,
                                         const Eigen::VectorXd&) const override {
        return {path.back()[i_], path.size() - 1};
    }
};
class EuropeanCallPayoff : public Payoff {
private:
    double strike_;
public:
    explicit EuropeanCallPayoff(double strike) : strike_(strike) {}
    using Payoff::operator();
	std::pair<double, size_t> operator()(const PathMatrix& path, const Eigen::VectorXd& initialSpots) const override { 
		const Eigen::VectorXd &terminalSpots = path.back();
		return {std::max(terminalSpots[0] - strike_, 0.0), path.size()-1};
	}
};

class EuropeanPutPayoff : public Payoff {
private:
    double strike_;
public:
	using Payoff::operator();
    explicit EuropeanPutPayoff(double strike) : strike_(strike) {}
    
	std::pair<double, size_t> operator()(const PathMatrix& path, const Eigen::VectorXd& initialSpots) const override { 
		const Eigen::VectorXd &terminalSpots = path.back();
		return {std::max(strike_ - terminalSpots[0], 0.0), path.size()-1};
	}
};

class GeometricBasketCallPayoff : public DifferentiablePayoff {
private:
    double strike_;
    static double geometricMean(const Eigen::VectorXd& spots) {
        const Eigen::Index d = spots.size();
        double logSum = 0.0;
        for (Eigen::Index j = 0; j < d; ++j) {
            logSum += std::log(spots[j]);
        }
        return std::exp(logSum / static_cast<double>(d));
    }
public:
    explicit GeometricBasketCallPayoff(double strike) : strike_(strike) {}
	using Payoff::operator();
	std::pair<double, size_t> operator()(const PathMatrix& path, const Eigen::VectorXd& initialSpots) const override {
		const Eigen::VectorXd &terminalSpots = path.back();
		double geomMean = geometricMean(terminalSpots);
		return {std::max(geomMean - strike_, 0.0), path.size()-1};
	}
	void spotGradient(const Eigen::VectorXd& spots, Eigen::VectorXd& gradSpots) const override {
		const Eigen::Index d = spots.size();
        gradSpots.resize(d);
        gradSpots.setZero();

        const double g = geometricMean(spots);
        if (g > strike_ && g > 0.0) {
            const double coeff = g / (static_cast<double>(d));
            for (Eigen::Index j = 0; j < d; ++j) {
                gradSpots[j] = coeff / spots[j];
            }
        }
    }
};

class WorstOfAutocallablePayoff : public Payoff {
private:
    std::vector<double> observationTimes_; // e.g., {0.25, 0.5, 0.75, 1.0}
    double autocallBarrier_;                // e.g., 1.0 (100% of initial)
    double protectionBarrier_;             // e.g., 0.60 (60% of initial)
    double couponRatePerYear_;             // e.g., 0.08 (8% per annum)
    double nominal_;                       // e.g., 100.0

public:
    WorstOfAutocallablePayoff(const std::vector<double>& obsTimes,
                              double autocallBarrier,
                              double protectionBarrier,
                              double couponRate,
                              double nominal = 100.0)
        : observationTimes_(obsTimes),
          autocallBarrier_(autocallBarrier),
          protectionBarrier_(protectionBarrier),
          couponRatePerYear_(couponRate),
          nominal_(nominal) {}
	using Payoff::operator();
	std::pair<double, size_t> operator()(const PathMatrix& path, const Eigen::VectorXd& initialSpots) const override {
		return evaluate(path, initialSpots);
	}
	std::pair<double, size_t> evaluate(const PathMatrix& path, const Eigen::VectorXd& initialSpots) const {
        size_t numObs = observationTimes_.size();
        size_t nAssets = initialSpots.size();
		size_t step = 0;	
        // Check each observation date for an early autocall event
        for (step = 0; step < numObs; ++step) {
            const auto& spotsAtT = path[step + 1]; // path[0] is t=0
            double t = observationTimes_[step];

            // Find the worst-performing asset ratio: min_i (S_i(t) / S_i(0))
            double worstRatio = 1.0;
            for (size_t i = 0; i < nAssets; ++i) {
                double ratio = spotsAtT[i] / initialSpots[i];
                if (ratio < worstRatio) {
                    worstRatio = ratio;
                }
            }

            // If the worst asset is above the autocall barrier, product redeems early!
            if (worstRatio >= autocallBarrier_) {
                double coupon = nominal_ * (1.0 + couponRatePerYear_ * t);
                return {coupon, step+1};
            }
        }
     
        bool barrierBreached = false;

        // Check if protection barrier was breached across any monitoring date
        for (step = 0; step < numObs; ++step) {
            const auto& spotsAtT = path[step + 1];
            for (size_t i = 0; i < nAssets; ++i) {
                if ((spotsAtT[i] / initialSpots[i]) < protectionBarrier_) {
                    barrierBreached = true;
                }
            }
        }

        // Payoff at maturity
        if (!barrierBreached) {
            return {nominal_, numObs}; // Full principal protection
        } else {
			// If it never autocalled, observe final asset state at maturity
			const auto& finalSpots = path.back();
			double finalWorstRatio = 1.0;
			for (size_t i = 0; i < nAssets; ++i) {
				double ratio = finalSpots[i] / initialSpots[i];
				if (ratio < finalWorstRatio) {
					finalWorstRatio = ratio;
				}
			}
		return {nominal_ * finalWorstRatio, numObs}; // Participation in worst-asset drop
        }
    }
};

} // namespace pricer
