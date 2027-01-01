#pragma once
#define _USE_MATH_DEFINES
#include <cmath>
#include <boost/math/special_functions/erf.hpp>
#include <Eigen/Dense>
#include <stdexcept>
#include <concepts>
#include <numbers>

namespace pricer::MathUtils {
    // Computes lower-triangular Cholesky factor L such that R = L * L^T
    inline Eigen::MatrixXd computeCholesky(const Eigen::MatrixXd& corrMatrix) {
        if (corrMatrix.rows() != corrMatrix.cols()) {
            throw std::invalid_argument("Correlation matrix must be square.");
        }
        Eigen::LLT<Eigen::MatrixXd> llt(corrMatrix);
        if (llt.info() == Eigen::NumericalIssue) {
            throw std::runtime_error("Correlation matrix is not positive definite.");
        }
        return llt.matrixL();
    }
	template <std::floating_point T> [[nodiscard]] T normPDF(T x) noexcept {
		constexpr T inv_sqrt_2pi = T{0.5} * std::numbers::inv_sqrtpi_v<T> * std::numbers::sqrt2_v<T>;
		return inv_sqrt_2pi * std::exp(T{-0.5} * x * x);
	}
	// Standard normal cumulative distribution function
	template <std::floating_point T> [[nodiscard]] T normCDF(T x) noexcept {
		constexpr T inv_sqrt_2 = T{0.5} * std::numbers::sqrt2_v<T>;
		return T{0.5} * std::erfc(-x * inv_sqrt_2);
	}
	// Inverse normal CDF (PPF) for converting uniform Sobol points to standard normals
	template <std::floating_point T> [[nodiscard]] T inverseNormCDF(T x){
		constexpr T sqrt_2 = std::numbers::sqrt2_v<T>;
		return sqrt_2 * boost::math::erf_inv(T{2.0} * x - T{1.0});
	}
	
	inline double analyticalMargrabe(double S1, double S2, double q1, double q2,
                          double sigma1, double sigma2, double rho, double T) {
		double sigma = std::sqrt(sigma1 * sigma1 + sigma2 * sigma2 - 2.0 * rho * sigma1 * sigma2);
		double d1 = (std::log(S1 / S2) + (q2 - q1 + 0.5 * sigma * sigma) * T) / (sigma * std::sqrt(T));
		double d2 = d1 - sigma * std::sqrt(T);

		return S1 * std::exp(-q1 * T) * pricer::MathUtils::normCDF(d1)
         - S2 * std::exp(-q2 * T) * pricer::MathUtils::normCDF(d2);
	}

	inline double analyticalGeometricBasketCall(const Eigen::Vector3d& spots,
									const Eigen::Vector3d& dividends,
                                     const Eigen::Vector3d& vols,
                                     const Eigen::Matrix3d& corr,
                                     double r,
                                     double strike,
                                     double T) {
		const double g0 = std::cbrt(spots[0] * spots[1] * spots[2]);

		double muG = 0.0;
		for (int i = 0; i < 3; ++i) {
			muG += (r - dividends[i] - 0.5 * vols[i] * vols[i]);
		}
		muG /= 3.0;

		double varG = 0.0;
		for (int i = 0; i < 3; ++i) {
			for (int j = 0; j < 3; ++j) {
				varG += corr(i, j) * vols[i] * vols[j];
			}
		}
		varG /= 9.0;

		const double sigmaG = std::sqrt(varG);
		const double qG = r - muG - 0.5 * sigmaG * sigmaG;

		const double sqrtT = std::sqrt(T);
		const double d1 = (std::log(g0 / strike) + (r - qG + 0.5 * sigmaG * sigmaG) * T) / (sigmaG * sqrtT);
		const double d2 = d1 - sigmaG * sqrtT;

		return g0 * std::exp(-qG * T) * pricer::MathUtils::normCDF(d1)
			- strike * std::exp(-r * T) * pricer::MathUtils::normCDF(d2);
	}
   inline std::pair<double, double> summarizeScalar(const std::vector<double>& vals){
	   size_t num = vals.size();
        double mean = 0.0;
        for (double v : vals) mean += v;
        mean /= static_cast<double>(num);

        double sq = 0.0;
        for (double v : vals) {
            const double diff = v - mean;
            sq += diff * diff;
        }
        const double sd = std::sqrt(sq / static_cast<double>(num - 1));
        const double se = sd / std::sqrt(static_cast<double>(num));
        return {mean, se};
    };

    inline std::pair<Eigen::VectorXd, Eigen::VectorXd>  summarizeVector(size_t d, const std::vector<Eigen::VectorXd>& vecs){
		size_t num = vecs.size();
		Eigen::VectorXd mean = Eigen::VectorXd::Zero(d);
        for (const auto& v : vecs) mean += v;
        mean /= static_cast<double>(num);

        Eigen::VectorXd sq = Eigen::VectorXd::Zero(d);
        for (const auto& v : vecs) {
            const Eigen::VectorXd diff = v - mean;
            sq += diff.cwiseProduct(diff);
        }
        Eigen::VectorXd se(d);
        const double denom = static_cast<double>(num - 1) *
                             static_cast<double>(num);
        for (Eigen::Index j = 0; j < d; ++j) {
            se[j] = std::sqrt(sq[j] / denom);
        }
        return {mean, se};
    };

	// Simple linear regression slope on (x, y) vectors
	inline std::pair<double, double> linearSlope(const std::vector<double>& x, const std::vector<double>& y) {
		const size_t n = x.size();
		double meanX = 0.0, meanY = 0.0;
		for (size_t i = 0; i < n; ++i) {
			meanX += x[i];
			meanY += y[i];
		}
		meanX /= static_cast<double>(n);
		meanY /= static_cast<double>(n);

		double num = 0.0, den = 0.0;
		for (size_t i = 0; i < n; ++i) {
			double dx = x[i] - meanX;
			num += dx * (y[i] - meanY);
			den += dx * dx;
		}
		return {num / den, meanY - meanX * num / den};
	}
} // namespace pricer

