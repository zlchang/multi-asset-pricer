#pragma once
#include <iostream>
#include <vector>
#include <complex>
#include <cmath>
#include "HestonEngine.hpp"

namespace pricer{
using Complex = std::complex<double>;
const double PI = std::acos(-1.0);

inline Complex heston_cf(Complex u, double S, double T, const HestonParams& p) {
    Complex i(0.0, 1.0);
    double x = std::log(S);

    Complex a = p.kappa * p.theta;
    Complex b = p.kappa - p.rho * p.xi * u * i;
    Complex d = std::sqrt(b * b + p.xi * p.xi * (u * i + u * u));
    Complex g = (b - d) / (b + d);

    Complex exp_dT = std::exp(-d * T);
    Complex C =  (a / (p.xi * p.xi)) * ((b - d) * T - 2.0 * std::log((1.0 - g * exp_dT) / (1.0 - g)));
    Complex D = ((b - d) / (p.xi * p.xi)) * ((1.0 - exp_dT) / (1.0 - g * exp_dT));

    return std::exp(C + D * p.v0);
}

class CachedHestonPricer {
private:
    double S_, r_, q_, T_;
    std::vector<double> u_grid_;
    std::vector<Complex> cached_weights_; // Stores: weight * (h/3) * phi(u - 0.5i) / (u^2 + 0.25)

public:
    // Constructor precomputes the grid and characteristic function for a given maturity T
    CachedHestonPricer(double S, double r, double q, double T, const HestonParams& p, 
                       double u_max = 100.0, int n_steps = 1000)
        : S_(S), r_(r), q_(q), T_(T) 
    {
        if (n_steps % 2 != 0) n_steps++; // Ensure even number of intervals
        double h = u_max / n_steps;

        u_grid_.resize(n_steps + 1);
        cached_weights_.resize(n_steps + 1);

        for (int j = 0; j <= n_steps; ++j) {
            double u = j * h;
            u_grid_[j] = u;

            // Simpson's rule weights: 1 at endpoints, 4 on odd indices, 2 on even indices
            double simpson_w = (j == 0 || j == n_steps) ? 1.0 : ((j % 2 == 0) ? 2.0 : 4.0);
            double quad_factor = simpson_w * (h / 3.0);

            // Evaluate expensive Heston CF once per grid point
            Complex z(u, -0.5);
            Complex phi = heston_cf(z, S_, T_, p);
            double denom = u * u + 0.25;

            // Bake quadrature weight and denominator directly into the cached complex value
            cached_weights_[j] = quad_factor * (phi / denom);
        }
    }

    // Fast pricing for any strike K using only precomputed values
    double price_call(double K) const {
        double k = std::log(S_ / K) + (r_ - q_) * T_;
        double integral = 0.0;

        // Fast inner loop: no std::log, no std::sqrt, no Heston CF calls
        // Using Euler's formula: Re(e^(-i * u * log_K) * W) = cos(u * log_K)*Re(W) + sin(u * log_K)*Im(W)
        for (size_t j = 0; j < u_grid_.size(); ++j) {
            double angle = u_grid_[j] * k;
            double re_w = cached_weights_[j].real();
            double im_w = cached_weights_[j].imag();

            integral += std::cos(angle) * re_w - std::sin(angle) * im_w;
        }

        return S_ * std::exp(-q_ * T_) - (std::sqrt(S_ * K) * std::exp(-(r_ + q_) * T_ / 2.0) / PI) * integral;
    }

    // Batch price an entire vector of strikes
    std::vector<double> price_chain(const std::vector<double>& strikes) const {
        std::vector<double> prices;
        prices.reserve(strikes.size());
        for (double K : strikes) {
            prices.push_back(price_call(K));
        }
        return prices;
    }
};

}


