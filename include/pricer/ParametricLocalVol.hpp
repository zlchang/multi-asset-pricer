#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace pricer {

// 1. Simple parametric local-vol surface (ATM vol + log-moneyness skew & smile curvature)
// useful for deterministic SLV calibration tests.
struct ParametricSkewLocalVol {
    double s0 = 100.0;
    double atmVol = 0.22;
    double skew = -0.35;      // d(vol)/d(ln(S/s0))
    double smile = 0.15;     // 0.5 * d^2(vol)/d(ln(S/s0))^2
    double minVol = 0.03;
    double maxVol = 2.00;

    double operator()(double spot, double /*time*/) const noexcept {
        const double x = std::log(std::max(spot, 1e-8) / std::max(s0, 1e-8));
        const double vol = atmVol + skew * x + smile * x * x;
        return std::clamp(vol, minVol, maxVol);
    }
};
struct MultiAssetParametricSkew {
    std::vector<ParametricSkewLocalVol> surfaces;

    double operator()(size_t assetIdx, double spot, double time) const {
        return surfaces.at(assetIdx)(spot, time);
    }
};
} // namespace pricer