// src/Process.cpp
#include "pricer/Process.hpp"
#include "pricer/MathUtils.hpp"
#include <cmath>

namespace pricer {

MultivariateGBM::MultivariateGBM(const MarketParams& params)
    : params_(params), numAssets_(params.spots.size()) {
    choleskyL_ = MathUtils::computeCholesky(params_.corr);
}

void MultivariateGBM::evolveStep(Eigen::VectorXd& currentSpots, double dt, const Eigen::VectorXd& Z) const {
    Eigen::VectorXd correlatedZ = choleskyL_ * Z;
    double sqrtDt = std::sqrt(dt);

    for (size_t i = 0; i < numAssets_; ++i) {
        double r = params_.rates[i];
        double q = params_.dividends[i];
        double sigma = params_.vols[i];

        double drift = (r - q - 0.5 * sigma * sigma) * dt;
        double diffusion = sigma * sqrtDt * correlatedZ[i];
        currentSpots[i] *= std::exp(drift + diffusion);
    }
}
void MultivariateGBM::evolveStep_dW(Eigen::VectorXd& currentSpots, double dt, const Eigen::VectorXd& dW) const {
    Eigen::VectorXd correlated_dW = choleskyL_ * dW;

    for (size_t i = 0; i < numAssets_; ++i) {
        double r = params_.rates[i];
        double q = params_.dividends[i];
        double sigma = params_.vols[i];

        double drift = (r - q - 0.5 * sigma * sigma) * dt;
        double diffusion = sigma * correlated_dW[i];
        currentSpots[i] *= std::exp(drift + diffusion);
    }
}
void MultivariateGBM::evolveGreeks_Pathwise(Eigen::VectorXd &spots, Eigen::VectorXd &dSpot_dS0, Eigen::VectorXd &dSpot_dVol,
	double dt, const Eigen::VectorXd& dW) const{
	Eigen::VectorXd eta = choleskyL_ * dW;
	for (Eigen::Index i = 0; i < numAssets_; ++i) {
		double r = params_.rates[i];
        double q = params_.dividends[i];
        double sigma = params_.vols[i];
		const double drift = (r - q - 0.5 * sigma * sigma) * dt;
		double diffusion = sigma * eta[i];
		const double factor = std::exp(drift + diffusion);
		// d(spots[j])/d(s0[j]) = spots[j] / s0[j]
		//const double dSpot_dS0 = spots[j] / s0[j];
		// d(spots[j])/d(vols[j]) = spots[j] * (-vols[j] * T + sqrtT * eta[j])
		//const double dSpot_dVol = spots[j] * (-vols[j] * T + sqrtT * eta[j]);
		// Update d(S_k)/d(vol_j) before scaling spot to S_{k+1}
		dSpot_dVol[i] = factor * (dSpot_dVol[i] + spots[i] * (-sigma * dt + eta[i]));
		dSpot_dS0[i] = factor * dSpot_dS0[i];
		spots[i] *= factor;
	}
}
void MultivariateGBM::evolveGreeks_LRM(Eigen::VectorXd &spots, Eigen::VectorXd &dSpot_dS0, Eigen::VectorXd &dSpot_dVol,
	double dt, const Eigen::VectorXd& dW, size_t step) const{
	double sqrtDt = std::sqrt(dt);
	Eigen::VectorXd eta = choleskyL_ * dW;
	
	const Eigen::MatrixXd L_inv =
		choleskyL_.triangularView<Eigen::Lower>().solve(Eigen::MatrixXd::Identity(numAssets_, numAssets_));
	const Eigen::MatrixXd L_inv_T = L_inv.transpose();
	// LRM weights:
	// For independent shocks (eta == z), d/d(s0[j]) ln p = z[j] / (s0[j] * vols[j] * sqrtT)
	// and d/d(vols[j]) ln p = (z[j]*z[j] - 1.0) / vols[j] - sqrtT * z[j]
	// (since ln S_T,j ~ N(ln s0[j] + (r - q - 0.5*vol^2)*T, vol^2 * T)).
	const Eigen::VectorXd scoreZ = L_inv_T * dW;
	for (Eigen::Index i = 0; i < numAssets_; ++i) {
		double r = params_.rates[i];
        double q = params_.dividends[i];
        double sigma = params_.vols[i];
		const double drift = (r - q - 0.5 * sigma * sigma) * dt;
		double diffusion = sigma * eta[i];
		const double factor = std::exp(drift + diffusion);
		if(step == 0)
			dSpot_dS0[i] = scoreZ[i] / (spots[i] * sigma * dt);
		dSpot_dVol[i] += ((eta[i] * scoreZ[i])/dt - 1.0) / sigma - scoreZ[i];
		spots[i] *= factor;
	}
}
void MultivariateGBM::evolveStep_dSigma(Eigen::VectorXd& currentSpots, Eigen::VectorXd &Sigma, double dt, const Eigen::VectorXd& dW) const {
    Eigen::VectorXd correlated_dW = choleskyL_ * dW;

    for (size_t i = 0; i < numAssets_; ++i) {
        double r = params_.rates[i];
        double q = params_.dividends[i];
        double sigma = Sigma[i];

        double drift = (r - q - 0.5 * sigma * sigma) * dt;
        double diffusion = sigma * correlated_dW[i];
        currentSpots[i] *= std::exp(drift + diffusion);
    }
}
} // namespace pricer
