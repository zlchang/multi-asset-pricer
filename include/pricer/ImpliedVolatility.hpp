#pragma once
#include <algorithm>
#include <cmath>
#include <concepts>
#include <numbers>
#include <optional>
#include <utility>
#include "MathUtils.hpp"

namespace pricer{
	

template <std::floating_point T = double>
struct PriceAndVega {
    T price{};
    T vega{};
};
// Dimensionless Black call price and vega: F = 1, K = exp(-x), std_dev = sigma * sqrt(T)
template <std::floating_point T>
[[nodiscard]] PriceAndVega<T> normalized_black_call(T log_moneyness, T std_dev) noexcept {
    const T half_var = T{0.5} * std_dev * std_dev;
    const T d1 = (log_moneyness + half_var) / std_dev;
    const T d2 = d1 - std_dev;
    const T strike_norm = std::exp(-log_moneyness);

    return {
        .price = pricer::MathUtils::normCDF(d1) - strike_norm * pricer::MathUtils::normCDF(d2),
        .vega  = pricer::MathUtils::normPDF(d1)
    };
}

template <std::floating_point T = double>
[[nodiscard]] T analyticalBlackScholesCall(
    T spot, T strike, T r, T q, T sigma, T expiry) noexcept
{
    // Handle expiration (T == 0) or zero volatility edge cases cleanly
    if (expiry <= T{0} || sigma <= T{0}) {
        const T df = std::exp(-r * std::max(expiry, T{0}));
        const T fwd = spot * std::exp((r - q) * std::max(expiry, T{0}));
        return df * std::max(fwd - strike, T{0});
    }

    const T forward = spot * std::exp((r - q) * expiry);
    const T discount_factor = std::exp(-r * expiry);
    const T log_moneyness = std::log(forward / strike);
    const T std_dev = sigma * std::sqrt(expiry);

    const auto [norm_price, norm_vega] = normalized_black_call(log_moneyness, std_dev);

    // Scale dimensionless price back to currency units: df * F = S * exp(-q * T)
    return discount_factor * forward * norm_price;
}

template <std::floating_point T = double>
[[nodiscard]] std::optional<T> implied_vol_call(
    T target_price, T forward, T strike, T discount_factor, T expiry,
    T tol = T{1e-12}, int max_iters = 100) noexcept 
{
    if (expiry <= T{0} || forward <= T{0} || strike <= T{0} || discount_factor <= T{0}) {
        return std::nullopt;
    }

    const T intrinsic = discount_factor * std::max(forward - strike, T{0});
    const T upper = discount_factor * forward;
    if (target_price <= intrinsic || target_price >= upper) {
        return std::nullopt;
    }

    const T norm_target = target_price / (discount_factor * forward);
    const T log_moneyness = std::log(forward / strike);
    const T sqrt_T = std::sqrt(expiry);

    T low = T{1e-6} * sqrt_T;
    T high = T{5.0} * sqrt_T;

    // Brenner-Subrahmanyam initial guess in total std_dev space
    T std_dev = std::sqrt(T{2.0} * std::numbers::pi_v<T>) * norm_target;
    std_dev = std::clamp(std_dev, low, high);

    for (int i = 0; i < max_iters; ++i) {
        const auto [price, vega] = normalized_black_call(log_moneyness, std_dev);
        const T diff = price - norm_target;

        if (std::abs(diff) <= tol) {
            return std_dev / sqrt_T;
        }

        if (diff < T{0}) {
            low = std_dev;
        } else {
            high = std_dev;
        }

        if (vega > T{1e-14}) {
            const T next_std_dev = std_dev - diff / vega;
            if (next_std_dev > low && next_std_dev < high) {
                std_dev = next_std_dev;
                continue;
            }
        }
        std_dev = T{0.5} * (low + high);
    }

    return std_dev / sqrt_T;
}
// Spot Black-Scholes wrapper taking (spot, r, q)
template <std::floating_point T = double> [[nodiscard]] std::optional<T> impliedVolCall(
    T target_price, T spot, T strike, T r, T q, T expiry,
    T tol = T{1e-12}, int max_iters = 100) noexcept
{
    if (spot <= T{0} || expiry <= T{0}) {
        return std::nullopt;
    }

    const T discount_factor = std::exp(-r * expiry);
    const T forward = spot * std::exp((r - q) * expiry);

    return implied_vol_call(
        target_price, forward, strike, discount_factor, expiry, tol, max_iters);
}

}
