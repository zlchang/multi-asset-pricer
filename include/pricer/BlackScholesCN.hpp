#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace pricer {

struct PDEOptionResult {
    double price = 0.0;
    double delta = 0.0;
    double gamma = 0.0;
};

// Solves 1D Black-Scholes PDE backward in time-to-maturity using Crank-Nicolson
// on a uniform log-spot grid x in [xMin, xMax].
// Optional upper autocall/knock-out level (if autocallSpot > 0): when spot >= autocallSpot
// at a monitored step, sets V = autocallRedemption.
template <typename TerminalPayoffFn>
inline PDEOptionResult solveBlackScholesCrankNicolson(
    double s0,
    double rate,
    double dividend,
    double vol,
    double maturity,
    TerminalPayoffFn&& terminalPayoff,
    size_t numTimeSteps = 200,
    size_t numSpaceSteps = 400,
    double numStdDevs = 6.0,
    double autocallSpot = 0.0,
    double autocallRedemption = 0.0) {
    if (s0 <= 0.0 || vol <= 0.0 || maturity <= 0.0 ||
        numTimeSteps == 0 || numSpaceSteps < 4) {
        throw std::invalid_argument("Invalid parameters for Crank-Nicolson PDE solver.");
    }

    const double dt = maturity / static_cast<double>(numTimeSteps);
    const double drift = rate - dividend - 0.5 * vol * vol;
    const double halfVar = 0.5 * vol * vol;

    const double center = std::log(s0) + drift * maturity;
    const double halfWidth = numStdDevs * vol * std::sqrt(maturity);
    const double xMin = center - halfWidth;
    const double xMax = center + halfWidth;
    const double dx = (xMax - xMin) / static_cast<double>(numSpaceSteps);
    const double invDx = 1.0 / dx;
    const double invDx2 = 1.0 / (dx * dx);

    const size_t nGrid = numSpaceSteps + 1;
    std::vector<double> x(nGrid, 0.0);
    std::vector<double> v(nGrid, 0.0);
    std::vector<double> vNext(nGrid, 0.0);

    for (size_t i = 0; i < nGrid; ++i) {
        x[i] = xMin + static_cast<double>(i) * dx;
        v[i] = terminalPayoff(Eigen::Vector<double, 1>(std::exp(x[i])));
    }

    // Interior spatial operator coefficients for L(V) = a*V_{i-1} + b*V_i + c*V_{i+1}
    const double alpha = halfVar * invDx2 - 0.5 * drift * invDx;
    const double beta  = -2.0 * halfVar * invDx2 - rate;
    const double gamma = halfVar * invDx2 + 0.5 * drift * invDx;

    // Crank-Nicolson (theta = 0.5):
    // (I - 0.5*dt*L) v^{n} = (I + 0.5*dt*L) v^{n+1}
    const size_t mInt = numSpaceSteps - 1;
    std::vector<double> sub(mInt, 0.0);
    std::vector<double> diag(mInt, 0.0);
    std::vector<double> sup(mInt, 0.0);
    std::vector<double> rhs(mInt, 0.0);
    std::vector<double> cPrime(mInt, 0.0);
    std::vector<double> dPrime(mInt, 0.0);

    for (size_t k = 0; k < mInt; ++k) {
        if (k > 0) {
            sub[k] = -0.5 * dt * alpha;
        }
        diag[k] = 1.0 - 0.5 * dt * beta;
        if (k + 1 < mInt) {
            sup[k] = -0.5 * dt * gamma;
        }
    }


    for (size_t step = 0; step < numTimeSteps; ++step) {
        const double tauNew = static_cast<double>(step+1) * dt;
        const double discNew = std::exp(-rate * tauNew);
		const double growNew = std::exp((rate - dividend) * tauNew);
        // Explicit RHS: (I + 0.5*dt*L) v
        for (size_t i = 1; i < numSpaceSteps; ++i) {
            const double lv = alpha * v[i - 1] + beta * v[i] + gamma * v[i + 1];
            rhs[i - 1] = v[i] + 0.5 * dt * lv;
        }

        // Boundary conditions at xMin and xMax
		//far-field value from the discounted payoff at the forward spot; 
		//exact for payoffs linear in the tails
        const double vLeft = discNew * terminalPayoff(Eigen::Vector<double, 1>(std::exp(xMin) * growNew));
        const double vRight = discNew * terminalPayoff(Eigen::Vector<double, 1>(std::exp(xMax) * growNew));
        rhs.front() -= (-0.5 * dt * alpha) * vLeft;
        rhs.back()  -= (-0.5 * dt * gamma) * vRight;

        // Thomas algorithm for tridiagonal system
        cPrime[0] = (mInt > 1) ? (sup[0] / diag[0]) : 0.0;
        dPrime[0] = rhs[0] / diag[0];
        for (size_t k = 1; k < mInt; ++k) {
            const double denom = diag[k] - sub[k] * cPrime[k - 1];
            cPrime[k] = (k + 1 < mInt) ? (sup[k] / denom) : 0.0;
            dPrime[k] = (rhs[k] - sub[k] * dPrime[k - 1]) / denom;
        }

        vNext[0] = vLeft;
        vNext[numSpaceSteps] = vRight;
        vNext[numSpaceSteps - 1] = dPrime[mInt - 1];
        for (size_t k = mInt - 1; k-- > 0;) {
            vNext[k + 1] = dPrime[k] - cPrime[k] * vNext[k + 2];
        }

        // Optional upper autocall trigger check on active grid nodes
        if (autocallSpot > 0.0) {
            for (size_t i = 1; i < numSpaceSteps; ++i) {
                if (std::exp(x[i]) >= autocallSpot) {
                    vNext[i] = autocallRedemption;
                }
            }
        }

        v.swap(vNext);
    }


    // Interpolate value, Delta, and Gamma at s0
    const double x0 = std::log(s0);
    const double pos = (x0 - xMin) / dx;
    const size_t idx = std::min<size_t>(
        numSpaceSteps - 2,
        std::max<size_t>(1, static_cast<size_t>(std::floor(pos))));
    const double frac = pos - static_cast<double>(idx);

    const double vAtS0 = (1.0 - frac) * v[idx] + frac * v[idx + 1];
    auto deltaAt = [&](size_t i) {
		return ((v[i + 1] - v[i - 1]) / (2.0 * dx)) / std::exp(x[i]);
	};
	auto gammaAt = [&](size_t i) {
		const double vx  = (v[i + 1] - v[i - 1]) / (2.0 * dx);
		const double vxx = (v[i + 1] - 2.0 * v[i] + v[i - 1]) * invDx2;
		const double si  = std::exp(x[i]);
		return (vxx - vx) / (si * si);
	};

    PDEOptionResult out;
    out.price = vAtS0;
    out.delta = (1.0 - frac) * deltaAt(idx) + frac * deltaAt(idx + 1);
	out.gamma = (1.0 - frac) * gammaAt(idx) + frac * gammaAt(idx + 1);
    return out;
}

} // namespace pricer