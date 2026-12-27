#pragma once
#include <Eigen/Dense>
#include <vector>

namespace pricer {

struct MarketParams {
    Eigen::VectorXd spots;      // S_0 for each asset
    Eigen::VectorXd rates;      // Risk-free rate r (scalar or per asset)
    Eigen::VectorXd dividends;  // Dividend yields q_i
    Eigen::VectorXd vols;       // Volatilities sigma_i
    Eigen::MatrixXd corr;       // Correlation matrix rho
};

class MultivariateGBM {
private:
    MarketParams params_;
    Eigen::MatrixXd choleskyL_;
    size_t numAssets_;
	Eigen::MatrixXd  choleskyL_inv_T_;

public:
    explicit MultivariateGBM(const MarketParams& params);

    size_t numAssets() const noexcept{ return numAssets_; }
    const Eigen::VectorXd& initialSpots() const noexcept{ return params_.spots; }
	const Eigen::VectorXd& get_vols() const noexcept{ return params_.vols;}
	const Eigen::MatrixXd& get_corr() const noexcept{ return params_.corr;}
	const Eigen::MatrixXd& get_choleskyL() const noexcept{ return choleskyL_;}
    // Evolves state S_t to S_{t+dt} given independent standard normal vector Z
    void evolveStep(Eigen::VectorXd& currentSpots, double dt, const Eigen::VectorXd& Z) const;
	void evolveStep_dW(Eigen::VectorXd& currentSpots, double dt, const Eigen::VectorXd& dW) const;

	void evolveGreeks_Pathwise(Eigen::VectorXd &spots, Eigen::VectorXd &dSpot_dS0, Eigen::VectorXd &dSpot_dVol,
	double dt, const Eigen::VectorXd& dW) const;
	void evolveGreeks_LRM(Eigen::VectorXd &spots, Eigen::VectorXd &dSpot_dS0, Eigen::VectorXd &dSpot_dVol,
	double dt, const Eigen::VectorXd& dW, size_t step) const;
	void evolveStep_dSigma(Eigen::VectorXd& currentSpots, Eigen::VectorXd &dSigma, 
	double dt, const Eigen::VectorXd& dW) const;
};

} // namespace pricer
