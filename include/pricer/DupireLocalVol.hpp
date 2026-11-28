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
// 2. Bilinearly interpolated 2D local-volatility surface sigma_loc(S, t)
// over sorted spots[0..ns-1] and sorted times[0..nt-1].
// values layout: values[tIdx * ns + sIdx].
class LocalVolSurface2D {
public:
    LocalVolSurface2D(
        std::vector<double> spots,
        std::vector<double> times,
        std::vector<double> values,
        double minVol = 0.02,
        double maxVol = 2.50)
        : spots_(std::move(spots)),
          times_(std::move(times)),
          values_(std::move(values)),
          minVol_(minVol),
          maxVol_(maxVol) {
        if (spots_.size() < 2 || times_.size() < 2 ||
            values_.size() != spots_.size() * times_.size()) {
            throw std::invalid_argument("Invalid dimensions for LocalVolSurface2D.");
        }
    }

    double evaluate(double spot, double time) const noexcept {
        const size_t ns = spots_.size();
        const size_t nt = times_.size();

        const double sClamped = std::clamp(spot, spots_.front(), spots_.back());
        const double tClamped = std::clamp(time, times_.front(), times_.back());

        const auto itS = std::upper_bound(spots_.begin(), spots_.end(), sClamped);
        const size_t i0 = (itS == spots_.begin())
            ? 0
            : std::min<size_t>(ns - 2, static_cast<size_t>(std::distance(spots_.begin(), itS)) - 1);
        const size_t i1 = i0 + 1;

        const auto itT = std::upper_bound(times_.begin(), times_.end(), tClamped);
        const size_t j0 = (itT == times_.begin())
            ? 0
            : std::min<size_t>(nt - 2, static_cast<size_t>(std::distance(times_.begin(), itT)) - 1);
        const size_t j1 = j0 + 1;

        const double ws = (sClamped - spots_[i0]) / std::max(spots_[i1] - spots_[i0], 1e-12);
        const double wt = (tClamped - times_[j0]) / std::max(times_[j1] - times_[j0], 1e-12);

        const double v00 = values_[j0 * ns + i0];
        const double v10 = values_[j0 * ns + i1];
        const double v01 = values_[j1 * ns + i0];
        const double v11 = values_[j1 * ns + i1];

        const double interp = (1.0 - ws) * (1.0 - wt) * v00 +
                              ws * (1.0 - wt) * v10 +
                              (1.0 - ws) * wt * v01 +
                              ws * wt * v11;
        return std::clamp(interp, minVol_, maxVol_);
    }

private:
    std::vector<double> spots_;
    std::vector<double> times_;
    std::vector<double> values_;
    double minVol_;
    double maxVol_;
};

// 3. Multi-asset adapter matching calibrateMultiAssetLeverageSlices:
// (size_t assetIdx, double spot, double time) -> double
struct MultiAssetLocalVolSurface2D {
    std::vector<LocalVolSurface2D> surfaces;

    double operator()(size_t assetIdx, double spot, double time) const {
        if (assetIdx >= surfaces.size()) {
            throw std::out_of_range("assetIdx out of range in MultiAssetDupireAdapter.");
        }
        return surfaces[assetIdx].evaluate(spot, time);
    }
};

} // namespace pricer