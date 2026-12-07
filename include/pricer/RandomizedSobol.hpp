#pragma once
#include <vector>
#include <random>
#include <boost/random/sobol.hpp>
#include <boost/random/splitmix64.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include "pricer/MathUtils.hpp"

namespace pricer {

class RandomEngine{
	public:
		explicit RandomEngine(size_t dim) : dim_(dim){}
		virtual void nextUniform(std::vector<double>& out) = 0;
		virtual void nextNormal(std::vector<double>& out) = 0;
		size_t dim_;
		virtual ~RandomEngine() = default;
};
class PseudoEngine : public RandomEngine{
	public:
		explicit PseudoEngine(size_t dim, uint64_t seed) : RandomEngine(dim), rng_(seed), scratchU_(dim, 0){}
		
		void nextUniform(std::vector<double>& out) {
			if (out.size() != dim_) {
				out.resize(dim_);
			}
			const double inv_denom = 1.0 / (static_cast<double>(rng_.max()) + 1.0);
			for (size_t j = 0; j < dim_; ++j) {
				uint64_t scrambled = rng_();
				double u = scrambled * inv_denom;
				//Keep strictly inside (0, 1)
				out[j] = std::clamp(u, 1e-12, 1.0 - 1e-12);
			}
		}
		void nextNormal(std::vector<double>& out) {
			nextUniform(scratchU_);
			if (out.size() != dim_) {
				out.resize(dim_);
			}
		
			for (size_t j = 0; j < dim_; ++j) {
				out[j] = MathUtils::inverseNormCDF(scratchU_[j]);
			}
		}	
	private:
		std::mt19937_64 rng_;
		std::vector<double> scratchU_;
};
//Boost.Random's sobol engine.
class SobolEngine : public RandomEngine{
public:
	explicit SobolEngine(size_t dim, uint64_t seed) : RandomEngine(dim), engine_(dim), rng_(seed), 
	shiftU_(dim, 0), scratchU_(dim, 0.){
    }
	size_t dimension() const noexcept { return dim_; }

    void reset() {
        engine_.seed();
    }
	void redraw(){
		for (size_t j = 0; j < dim_; ++j) {
			//shiftU_[j] = dist_(rng_);
			shiftU_[j] = rng_();
			//printf("shift=%lf\n", shiftU_[j]);
		}
		reset();
	}

    // Writes dim_ uniform values in [0, 1) into out
    void nextUniform(std::vector<double>& out) {
		if (out.size() != dim_) {
            out.resize(dim_);
        }
		// Random Digital Shift
		const double inv_denom = 1.0 / (static_cast<double>(engine_.max()) + 1.0);
        for (size_t j = 0; j < dim_; ++j) {
			uint64_t scrambled = engine_() ^ shiftU_[j];
			double u = scrambled * inv_denom;
            // Keep strictly inside (0, 1) so inverseNormCDF never hits +-inf
            out[j] = std::clamp(u, 1e-12, 1.0 - 1e-12);
        }
    }
	// Generates a Cranley-Patterson shifted Sobol point in [0, 1)^dim
    void nextUniformCP(std::vector<double>& out) {
		if (out.size() != dim_) {
            out.resize(dim_);
        }
		const double inv_denom = 1.0 / (static_cast<double>(engine_.max()) + 1.0);
        for (size_t j = 0; j < dim_; ++j) {
			double u = static_cast<double>(engine_()) * inv_denom 
				+ static_cast<double>(shiftU_[j])/(static_cast<double>(rng_.max())+1.0);
			if (u >= 1.0) {
				u -= 1.0;
			}
            // Keep strictly inside (0, 1) so inverseNormCDF never hits +-inf
            out[j] = std::clamp(u, 1e-12, 1.0 - 1e-12);
        }
    }
	void nextNormal(std::vector<double>& out) {
		nextUniform(scratchU_);
        if (out.size() != dim_) {
            out.resize(dim_);
        }
		
        for (size_t j = 0; j < dim_; ++j) {
            out[j] = MathUtils::inverseNormCDF(scratchU_[j]);
        }
	}

private:
	boost::random::sobol_engine<uint64_t, 64> engine_;
	boost::random::splitmix64 rng_;
	std::vector<uint64_t> shiftU_;
	std::vector<double> scratchU_;
};

} // namespace pricer