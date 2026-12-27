// src/Process.cpp
#include "pricer/Process.hpp"
#include "pricer/MathUtils.hpp"
#include <cmath>

namespace pricer {

MultivariateGBM::MultivariateGBM(const MarketParams& params)
    : params_(params), numAssets_(params.spots.size()) {
    choleskyL_ = MathUtils::computeCholesky(params_.corr);
	const Eigen::MatrixXd L_inv = 
		choleskyL_.triangularView<Eigen::Lower>().solve(Eigen::MatrixXd::Identity(numAssets_, numAssets_));
	choleskyL_inv_T_ = L_inv.transpose();
}

void MultivariateGBM::evolveStep(Eigen::VectorXd& currentSpots, double dt, const Eigen::VectorXd& Z) const {
    double sqrtDt = std::sqrt(dt);
	Eigen::VectorXd dW = sqrtDt * Z;
    evolveStep_dW(currentSpots, dt, dW);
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
	Eigen::VectorXd eta = choleskyL_ * dW;
	
	// LRM weights:
	// For independent shocks (eta == W), d/d(s0[j]) ln p = W[j] / (s0[j] * vols[j] * dt)
	// and d/d(vols[j]) ln p = (W[j]*W[j]/dt - 1.0) / vols[j] - W[j]
	// (since ln S_T,j ~ N(ln s0[j] + (r - q - 0.5*vol^2)*T, vol^2 * T)).
	// Uses log-density score weights on the marginal log-normal density of S_{T,j}
	// (exact for uncorrelated assets; for correlated assets with Cholesky L, replace
	// W[j] / (vols[j] * dt) with (L^{-T} W)[j] / (vols[j] * dt)).
	const Eigen::VectorXd scoreW = choleskyL_inv_T_ * dW;
	for (Eigen::Index i = 0; i < numAssets_; ++i) {
		double r = params_.rates[i];
        double q = params_.dividends[i];
        double sigma = params_.vols[i];
		const double drift = (r - q - 0.5 * sigma * sigma) * dt;
		double diffusion = sigma * eta[i];
		const double factor = std::exp(drift + diffusion);
		if(step == 0)
			dSpot_dS0[i] = scoreW[i] / (spots[i] * sigma * dt);
		dSpot_dVol[i] += ((eta[i] * scoreW[i])/dt - 1.0) / sigma - scoreW[i];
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
