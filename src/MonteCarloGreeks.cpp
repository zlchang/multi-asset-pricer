#include "pricer/MonteCarloGreeks.hpp"
#include "pricer/RandomizedSobol.hpp"
#include "pricer/BrownianBridge.hpp"
#include "pricer/MathUtils.hpp"
#include <future>
#include <random>
#include <cmath>
namespace pricer {
// Computes Pathwise Greeks (price, delta, vega) across R Cranley-Patterson shifts
// for a single-step multi-asset GBM with independent/diagonal-vol log-normal transitions.
GreekEstimate EstimateGreeks::estimatePathwiseGreeksRQMC(
    const DifferentiablePayoff& payoff,
    double T,
    double discountRate) const{

    const size_t nAssets = process_.numAssets();
    const double discount = std::exp(-discountRate * T);
    const double sqrtT = std::sqrt(T);

    SobolEngine sampler(nAssets, seed_);
    std::vector<double> zRaw(nAssets, 0.0);
	Eigen::MatrixXd choleskyL = process_.get_choleskyL();
	Eigen::VectorXd s0 = process_.initialSpots();
	Eigen::VectorXd vols = process_.get_vols();
    Eigen::VectorXd z(nAssets);
    Eigen::VectorXd eta(nAssets);
    Eigen::VectorXd spots(nAssets);
    Eigen::VectorXd gradS(nAssets);

	const size_t npaths = numPaths_;
	const size_t numReplications = 1u << 5;
	const size_t nri = npaths/numReplications;
	const size_t nrr = npaths%numReplications;
	std::vector<size_t> rpaths(numReplications);
	for(size_t i = 0; i < numReplications; i++){
		rpaths[i] = nri + (i < nrr ? 1 : 0);
	}

    std::vector<double> repPrice(numReplications, 0.0);
    std::vector<Eigen::VectorXd> repDelta(numReplications, Eigen::VectorXd::Zero(nAssets));
    std::vector<Eigen::VectorXd> repVega(numReplications, Eigen::VectorXd::Zero(nAssets));

    for (size_t rep = 0; rep < numReplications; ++rep) {
        sampler.redraw();

        double sumP = 0.0;
        Eigen::VectorXd sumD = Eigen::VectorXd::Zero(nAssets);
        Eigen::VectorXd sumV = Eigen::VectorXd::Zero(nAssets);

		size_t pathsPerRep = rpaths[rep];
        for (size_t m = 0; m < pathsPerRep; ++m) {
            sampler.nextNormal(zRaw);
            for (Eigen::Index j = 0; j < nAssets; ++j) {
                z[j] = zRaw[static_cast<size_t>(j)];
            }
			eta = choleskyL * z;
			spots = process_.initialSpots();
			
			process_.evolveStep(spots, T, z);
 
            const double discPayoff = discount * payoff(spots);
            sumP += discPayoff;

            payoff.spotGradient(spots, gradS);
            for (Eigen::Index j = 0; j < nAssets; ++j) {
                // d(spots[j])/d(s0[j]) = spots[j] / s0[j]
                const double dSpot_dS0 = spots[j] / s0[j];
                // d(spots[j])/d(vols[j]) = spots[j] * (-vols[j] * T + sqrtT * eta[j])
                const double dSpot_dVol = spots[j] * (-vols[j] * T + sqrtT * eta[j]);

                sumD[j] += discount * gradS[j] * dSpot_dS0;
                sumV[j] += discount * gradS[j] * dSpot_dVol;
            }
        }

        const double invM = 1.0 / static_cast<double>(pathsPerRep);
        repPrice[rep] = sumP * invM;
        repDelta[rep] = sumD * invM;
        repVega[rep] = sumV * invM;
    }


    GreekEstimate out;
    auto [pMean, pSe] = MathUtils::summarizeScalar(repPrice);
    auto [dMean, dSe] = MathUtils::summarizeVector(nAssets, repDelta);
    auto [vMean, vSe] = MathUtils::summarizeVector(nAssets, repVega);

    out.price = pMean;
    out.priceStdErr = pSe;
    out.delta = std::move(dMean);
    out.deltaStdErr = std::move(dSe);
    out.vega = std::move(vMean);
    out.vegaStdErr = std::move(vSe);
    return out;
}

// Computes Likelihood Ratio Method (LRM) Delta and Vega for diagonal/independent
// vol parameterization across R Cranley-Patterson shifts.
// Uses log-density score weights on the marginal log-normal density of S_{T,j}
// (exact for uncorrelated assets; for correlated assets with Cholesky L, replace
// z[j] / (vols[j] * sqrtT) with (L^{-T} z)[j] / (vols[j] * sqrtT)).
GreekEstimate EstimateGreeks::estimateLRMGreeksRQMC(
    const DifferentiablePayoff& payoff,
    double T,
    double discountRate) const {
	const size_t nAssets = process_.numAssets();
    const double discount = std::exp(-discountRate * T);
    const double sqrtT = std::sqrt(T);

    SobolEngine sampler(nAssets, seed_);
    std::vector<double> zRaw(nAssets, 0.0);

	Eigen::MatrixXd choleskyL = process_.get_choleskyL();
	Eigen::VectorXd s0 = process_.initialSpots();
	Eigen::VectorXd vols = process_.get_vols();
    Eigen::VectorXd z(nAssets);
    Eigen::VectorXd eta(nAssets);
    Eigen::VectorXd spots(nAssets);

	const size_t npaths = numPaths_;
	const size_t numReplications = 1u << 5;
	const size_t nri = npaths/numReplications;
	const size_t nrr = npaths%numReplications;
	std::vector<size_t> rpaths(numReplications);
	for(size_t i = 0; i < numReplications; i++){
		rpaths[i] = nri + (i < nrr ? 1 : 0);
	}
	
    std::vector<double> repPrice(numReplications, 0.0);
    std::vector<Eigen::VectorXd> repDelta(numReplications, Eigen::VectorXd::Zero(nAssets));
    std::vector<Eigen::VectorXd> repVega(numReplications, Eigen::VectorXd::Zero(nAssets));

	const Eigen::MatrixXd L_inv =
		choleskyL.triangularView<Eigen::Lower>().solve(Eigen::MatrixXd::Identity(nAssets, nAssets));
	const Eigen::MatrixXd L_inv_T = L_inv.transpose();

    for (size_t rep = 0; rep < numReplications; ++rep) {
        sampler.redraw();

        double sumP = 0.0;
        Eigen::VectorXd sumD = Eigen::VectorXd::Zero(nAssets);
        Eigen::VectorXd sumV = Eigen::VectorXd::Zero(nAssets);
		size_t pathsPerRep = rpaths[rep];
        for (size_t m = 0; m < pathsPerRep; ++m) {
            sampler.nextNormal(zRaw);
            for (Eigen::Index j = 0; j < nAssets; ++j) {
                z[j] = zRaw[static_cast<size_t>(j)];
            }
			
			spots = process_.initialSpots();
			
			process_.evolveStep(spots, T, z);
			eta = choleskyL * z;

            //for (Eigen::Index j = 0; j < d; ++j) {
                //const double drift = (rates[j] - dividends[j] - 0.5 * vols[j] * vols[j]) * T;
                //spots[j] = s0[j] * std::exp(drift + vols[j] * sqrtT * eta[j]);
            //}

            const double discPayoff = discount * payoff(spots);
            sumP += discPayoff;

            // LRM weights:
            // For independent shocks (eta == z), d/d(s0[j]) ln p = z[j] / (s0[j] * vols[j] * sqrtT)
            // and d/d(vols[j]) ln p = (z[j]*z[j] - 1.0) / vols[j] - sqrtT * z[j]
            // (since ln S_T,j ~ N(ln s0[j] + (r - q - 0.5*vol^2)*T, vol^2 * T)).
			const Eigen::VectorXd scoreZ = L_inv_T * z;
            for (Eigen::Index j = 0; j < nAssets; ++j) {
                const double wDelta = scoreZ[j] / (s0[j] * vols[j] * sqrtT);
                const double wVega = ((eta[j] * scoreZ[j] - 1.0) / vols[j]) - (sqrtT *scoreZ[j]);

                sumD[j] += discPayoff * wDelta;
                sumV[j] += discPayoff * wVega;
            }
        }

        const double invM = 1.0 / static_cast<double>(pathsPerRep);
        repPrice[rep] = sumP * invM;
        repDelta[rep] = sumD * invM;
        repVega[rep] = sumV * invM;
    }


    GreekEstimate out;
    auto [pMean, pSe] = MathUtils::summarizeScalar(repPrice);
    auto [dMean, dSe] = MathUtils::summarizeVector(nAssets, repDelta);
    auto [vMean, vSe] = MathUtils::summarizeVector(nAssets, repVega);

    out.price = pMean;
    out.priceStdErr = pSe;
    out.delta = std::move(dMean);
    out.deltaStdErr = std::move(dSe);
    out.vega = std::move(vMean);
    out.vegaStdErr = std::move(vSe);
    return out;
}
}