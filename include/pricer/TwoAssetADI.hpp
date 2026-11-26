#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace pricer {

struct TwoAssetPDEResult {
    double price = 0.0;
    double delta1 = 0.0;
    double delta2 = 0.0;
    double gamma1 = 0.0;
    double gamma2 = 0.0;
    double crossGamma = 0.0; // d^2V / (dS1 dS2)
};

namespace detail {

// Solves A * u = rhs in O(n) for tridiagonal A with sub, diag, sup of length n.
inline void solveTridiagonal(
    const std::vector<double>& sub,
    const std::vector<double>& diag,
    const std::vector<double>& sup,
    const std::vector<double>& rhs,
    std::vector<double>& out,
    std::vector<double>& cPrime,
    std::vector<double>& dPrime) {
    const size_t n = rhs.size();
    if (n == 0) {
        return;
    }
    cPrime.resize(n);
    dPrime.resize(n);
    out.resize(n);

    cPrime[0] = (n > 1) ? (sup[0] / diag[0]) : 0.0;
    dPrime[0] = rhs[0] / diag[0];

    for (size_t k = 1; k < n; ++k) {
        const double denom = diag[k] - sub[k] * cPrime[k - 1];
        cPrime[k] = (k + 1 < n) ? (sup[k] / denom) : 0.0;
        dPrime[k] = (rhs[k] - sub[k] * dPrime[k - 1]) / denom;
    }

    out[n - 1] = dPrime[n - 1];
    for (size_t k = n - 1; k-- > 0;) {
        out[k] = dPrime[k] - cPrime[k] * out[k + 1];
    }
}

} // namespace detail

// Solves 2D correlated Black-Scholes PDE via Douglas-Rachford ADI on a uniform
// (ln S1, ln S2) grid. terminalPayoff(s1, s2) takes spot levels at maturity.
template <typename TerminalPayoffFn>
inline TwoAssetPDEResult solveTwoAssetADI(
    double s1_0,
    double s2_0,
    double r1,
    double r2,
    double q1,
    double q2,
    double vol1,
    double vol2,
    double rho,
    double discountRate,
    double maturity,
    TerminalPayoffFn&& terminalPayoff,
    size_t numTimeSteps = 120,
    size_t nx = 120,
    size_t ny = 120,
    double numStdDevs = 5.5) {
    if (s1_0 <= 0.0 || s2_0 <= 0.0 || vol1 <= 0.0 || vol2 <= 0.0 ||
        maturity <= 0.0 || numTimeSteps == 0 || nx < 4 || ny < 4) {
        throw std::invalid_argument("Invalid parameters for solveTwoAssetADI.");
    }
    if (std::abs(rho) >= 1.0) {
        throw std::invalid_argument("Correlation rho must lie strictly in (-1, 1).");
    }

    const double dt = maturity / static_cast<double>(numTimeSteps);

    const double mu1 = r1 - q1 - 0.5 * vol1 * vol1;
    const double mu2 = r2 - q2 - 0.5 * vol2 * vol2;
    const double var1 = 0.5 * vol1 * vol1;
    const double var2 = 0.5 * vol2 * vol2;
    const double cov12 = rho * vol1 * vol2;

    const double xMin = std::log(s1_0) + mu1 * maturity - numStdDevs * vol1 * std::sqrt(maturity);
    const double xMax = std::log(s1_0) + mu1 * maturity + numStdDevs * vol1 * std::sqrt(maturity);
    const double yMin = std::log(s2_0) + mu2 * maturity - numStdDevs * vol2 * std::sqrt(maturity);
    const double yMax = std::log(s2_0) + mu2 * maturity + numStdDevs * vol2 * std::sqrt(maturity);

    const double dx = (xMax - xMin) / static_cast<double>(nx);
    const double dy = (yMax - yMin) / static_cast<double>(ny);
    const double invDx = 1.0 / dx;
    const double invDy = 1.0 / dy;
    const double invDx2 = invDx * invDx;
    const double invDy2 = invDy * invDy;
    const double inv4DxDy = 0.25 * invDx * invDy;

    const size_t gx = nx + 1;
    const size_t gy = ny + 1;
    auto idx = [gy](size_t i, size_t j) noexcept -> size_t {
        return i * gy + j;
    };

    std::vector<double> xGrid(gx, 0.0);
    std::vector<double> yGrid(gy, 0.0);
    std::vector<double> s1Grid(gx, 0.0);
    std::vector<double> s2Grid(gy, 0.0);

    for (size_t i = 0; i < gx; ++i) {
        xGrid[i] = xMin + static_cast<double>(i) * dx;
        s1Grid[i] = std::exp(xGrid[i]);
    }
    for (size_t j = 0; j < gy; ++j) {
        yGrid[j] = yMin + static_cast<double>(j) * dy;
        s2Grid[j] = std::exp(yGrid[j]);
    }

    std::vector<double> v(gx * gy, 0.0);
    std::vector<double> vStar(gx * gy, 0.0);
    std::vector<double> vNext(gx * gy, 0.0);

    for (size_t i = 0; i < gx; ++i) {
        for (size_t j = 0; j < gy; ++j) {
            v[idx(i, j)] = terminalPayoff(Eigen::Vector2d(s1Grid[i], s2Grid[j]));
        }
    }

    // 1D operator coefficients along x: L1(u)_{i} = axL*u_{i-1} + axC*u_{i} + axR*u_{i+1}
    const double axL = var1 * invDx2 - 0.5 * mu1 * invDx;
    const double axC = -2.0 * var1 * invDx2;
    const double axR = var1 * invDx2 + 0.5 * mu1 * invDx;

    // 1D operator coefficients along y: L2(u)_{j} = ayD*u_{j-1} + ayC*u_{j} + ayU*u_{j+1}
    const double ayD = var2 * invDy2 - 0.5 * mu2 * invDy;
    const double ayC = -2.0 * var2 * invDy2;
    const double ayU = var2 * invDy2 + 0.5 * mu2 * invDy;

    // Implicit tridiagonal matrices for (I - dt * axL1) and (I - dt * ayL2)
    const size_t mx = nx - 1;
    std::vector<double> subX(mx, -dt * axL);
    std::vector<double> diagX(mx, 1.0 - dt * axC);
    std::vector<double> supX(mx, -dt * axR);
    subX[0] = 0.0;
    supX[mx - 1] = 0.0;

    const size_t my = ny - 1;
    std::vector<double> subY(my, -dt * ayD);
    std::vector<double> diagY(my, 1.0 - dt * ayC);
    std::vector<double> supY(my, -dt * ayU);
    subY[0] = 0.0;
    supY[my - 1] = 0.0;

    std::vector<double> rhsX(mx, 0.0);
    std::vector<double> solX(mx, 0.0);
    std::vector<double> rhsY(my, 0.0);
    std::vector<double> solY(my, 0.0);
    std::vector<double> cPrime, dPrime;

    auto applyBoundaryConditions = [&](std::vector<double>& grid, double tau) {
        const double disc = std::exp(-discountRate * tau);
        const double g1 = std::exp((r1 - q1) * tau);
        const double g2 = std::exp((r2 - q2) * tau);

        for (size_t j = 0; j < gy; ++j) {
            grid[idx(0, j)] = disc * terminalPayoff(Eigen::Vector2d(s1Grid[0] * g1, s2Grid[j] * g2));
            grid[idx(nx, j)] = disc * terminalPayoff(Eigen::Vector2d(s1Grid[nx] * g1, s2Grid[j] * g2));
        }
        for (size_t i = 0; i < gx; ++i) {
            grid[idx(i, 0)] = disc * terminalPayoff(Eigen::Vector2d(s1Grid[i] * g1, s2Grid[0] * g2));
            grid[idx(i, ny)] = disc * terminalPayoff(Eigen::Vector2d(s1Grid[i] * g1, s2Grid[ny] * g2));
        }
    };

    auto evalL1 = [&](const std::vector<double>& g, size_t i, size_t j) noexcept -> double {
        return axL * g[idx(i - 1, j)] + axC * g[idx(i, j)] + axR * g[idx(i + 1, j)];
    };

    auto evalL2 = [&](const std::vector<double>& g, size_t i, size_t j) noexcept -> double {
        return ayD * g[idx(i, j - 1)] + ayC * g[idx(i, j)] + ayU * g[idx(i, j + 1)];
    };

    auto evalL12 = [&](const std::vector<double>& g, size_t i, size_t j) noexcept -> double {
        const double vxy =
            (g[idx(i + 1, j + 1)] - g[idx(i + 1, j - 1)] -
             g[idx(i - 1, j + 1)] + g[idx(i - 1, j - 1)]) * inv4DxDy;
        return cov12 * vxy;
    };

    for (size_t step = 0; step < numTimeSteps; ++step) {
        const double tauNext = (static_cast<double>(step) + 1.0) * dt;
        applyBoundaryConditions(v, tauNext - dt);
        applyBoundaryConditions(vStar, tauNext);
        applyBoundaryConditions(vNext, tauNext);

        // Stage 1 (Douglas-Rachford x-sweep):
        // (I - dt*L1) v* = v + dt * (L2(v) + L12(v) - r*v)
        for (size_t j = 1; j < ny; ++j) {
            for (size_t i = 1; i < nx; ++i) {
                const double explicitTerm =
                    evalL2(v, i, j) + evalL12(v, i, j) - discountRate * v[idx(i, j)];
                double rVal = v[idx(i, j)] + dt * explicitTerm;
                if (i == 1) {
                    rVal -= (-dt * axL) * vStar[idx(0, j)];
                }
                if (i == nx - 1) {
                    rVal -= (-dt * axR) * vStar[idx(nx, j)];
                }
                rhsX[i - 1] = rVal;
            }
            detail::solveTridiagonal(subX, diagX, supX, rhsX, solX, cPrime, dPrime);
            for (size_t i = 1; i < nx; ++i) {
                vStar[idx(i, j)] = solX[i - 1];
            }
        }

        // Stage 2 (Douglas-Rachford y-sweep):
        // (I - dt*L2) v^{n+1} = v* - dt * L2(v)
        for (size_t i = 1; i < nx; ++i) {
            for (size_t j = 1; j < ny; ++j) {
                double rVal = vStar[idx(i, j)] - dt * evalL2(v, i, j);
                if (j == 1) {
                    rVal -= (-dt * ayD) * vNext[idx(i, 0)];
                }
                if (j == ny - 1) {
                    rVal -= (-dt * ayU) * vNext[idx(i, ny)];
                }
                rhsY[j - 1] = rVal;
            }
            detail::solveTridiagonal(subY, diagY, supY, rhsY, solY, cPrime, dPrime);
            for (size_t j = 1; j < ny; ++j) {
                vNext[idx(i, j)] = solY[j - 1];
            }
        }

        v.swap(vNext);
    }

    applyBoundaryConditions(v, maturity);

    // Bilinear interpolation + finite-difference Greeks in (x, y) around (ln s1_0, ln s2_0)
    const double x0 = std::log(s1_0);
    const double y0 = std::log(s2_0);

    const double posX = std::clamp((x0 - xMin) * invDx, 1.0, static_cast<double>(nx - 2));
    const double posY = std::clamp((y0 - yMin) * invDy, 1.0, static_cast<double>(ny - 2));

    const size_t ix = static_cast<size_t>(std::floor(posX));
    const size_t iy = static_cast<size_t>(std::floor(posY));
    const double tx = posX - static_cast<double>(ix);
    const double ty = posY - static_cast<double>(iy);

    const double p00 = v[idx(ix, iy)];
    const double p10 = v[idx(ix + 1, iy)];
    const double p01 = v[idx(ix, iy + 1)];
    const double p11 = v[idx(ix + 1, iy + 1)];

    const double price = (1.0 - tx) * (1.0 - ty) * p00 +
                         tx * (1.0 - ty) * p10 +
                         (1.0 - tx) * ty * p01 +
                         tx * ty * p11;

    const double vx = 0.5 * invDx * (
        (1.0 - ty) * (v[idx(ix + 1, iy)] - v[idx(ix - 1, iy)]) +
        ty * (v[idx(ix + 1, iy + 1)] - v[idx(ix - 1, iy + 1)]));

    const double vy = 0.5 * invDy * (
        (1.0 - tx) * (v[idx(ix, iy + 1)] - v[idx(ix, iy - 1)]) +
        tx * (v[idx(ix + 1, iy + 1)] - v[idx(ix + 1, iy - 1)]));

    const double vxx = invDx2 * (
        (1.0 - ty) * (v[idx(ix + 1, iy)] - 2.0 * v[idx(ix, iy)] + v[idx(ix - 1, iy)]) +
        ty * (v[idx(ix + 1, iy + 1)] - 2.0 * v[idx(ix, iy + 1)] + v[idx(ix - 1, iy + 1)]));

    const double vyy = invDy2 * (
        (1.0 - tx) * (v[idx(ix, iy + 1)] - 2.0 * v[idx(ix, iy)] + v[idx(ix, iy - 1)]) +
        tx * (v[idx(ix + 1, iy + 1)] - 2.0 * v[idx(ix + 1, iy)] + v[idx(ix + 1, iy - 1)]));

    const double vxy = (p11 - p10 - p01 + p00) * invDx * invDy;

    const double s1At = s1Grid[ix];
    const double s2At = s2Grid[iy];

    TwoAssetPDEResult out;
    out.price = price;
    out.delta1 = vx / s1At;
    out.delta2 = vy / s2At;
    out.gamma1 = (vxx - vx) / (s1At * s1At);
    out.gamma2 = (vyy - vy) / (s2At * s2At);
    out.crossGamma = vxy / (s1At * s2At);
    return out;
}

} // namespace pricer