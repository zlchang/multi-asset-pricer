#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <stdexcept>
#include <memory>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>
#include <nanobind/eigen/dense.h>      // Automatic conversion between NumPy arrays and Eigen::VectorXd
#include <nanobind/stl/pair.h>         // Automatic conversion for std::pair<double, size_t>
#include <nanobind/trampoline.h>       // Allows subclassing C++ Payoff in Python if desired

#include "pricer/RandomizedSobol.hpp"
#include "pricer/Process.hpp"
#include "pricer/Payoff.hpp"
#include "pricer/MonteCarloEngine.hpp"
#include "pricer/BrownianBridge.hpp"



namespace nb = nanobind;
using namespace nb::literals;

using namespace pricer;

using DoubleArray1D = nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

static nb::ndarray<nb::numpy, double, nb::ndim<1>> toNumpy1D(std::vector<double>* vec) {
    nb::capsule owner(vec, [](void* p) noexcept {
        delete static_cast<std::vector<double>*>(p);
    });
    size_t shape[1] = { vec->size() };
    return nb::ndarray<nb::numpy, double, nb::ndim<1>>(vec->data(), 1, shape, owner);
}

static nb::ndarray<nb::numpy, double, nb::ndim<2>> toNumpy2D(
    std::vector<double>* vec, size_t rows, size_t cols) {
    nb::capsule owner(vec, [](void* p) noexcept {
        delete static_cast<std::vector<double>*>(p);
    });
    size_t shape[2] = { rows, cols };
    return nb::ndarray<nb::numpy, double, nb::ndim<2>>(vec->data(), 2, shape, owner);
}

namespace nb = nanobind;
using namespace nb::literals;
using namespace pricer;

// Trampoline classes enable Python classes to inherit from Payoff / DifferentiablePayoff
struct PyPayoff : Payoff {
    NB_TRAMPOLINE(Payoff);

    double operator()(const Eigen::VectorXd& terminalSpots) const override {
        NB_OVERRIDE_PURE_NAME("__call__", operator(), terminalSpots);
    }

    std::pair<double, size_t> operator()(const PathMatrix& path, const Eigen::VectorXd& initialSpots) const override {
        NB_OVERRIDE_PURE_NAME("__call__", operator(), path, initialSpots);
    }
};

struct PyDifferentiablePayoff : DifferentiablePayoff {
    NB_TRAMPOLINE(DifferentiablePayoff);

    double operator()(const Eigen::VectorXd& terminalSpots) const override {
        NB_OVERRIDE_PURE_NAME("__call__", operator(), terminalSpots);
    }

    std::pair<double, size_t> operator()(const PathMatrix& path, const Eigen::VectorXd& initialSpots) const override {
        NB_OVERRIDE_PURE_NAME("__call__", operator(), path, initialSpots);
    }

    void spotGradient(const Eigen::VectorXd& spots, Eigen::VectorXd& gradSpots) const override {
        NB_OVERRIDE_PURE(spotGradient, spots, gradSpots);
    }
};

NB_MODULE(pricer_ext, m) {
    m.doc() = "Nanobind bindings for BrownianBridge, MathUtils, Monte Carlo Payoff, multivariate GBM pricer, PseudoEngine, and SobolEngine";

  nb::class_<pricer::BrownianBridge>(m, "BrownianBridge")
        .def(nb::init<const std::vector<double>&>(), "times"_a)
        .def_prop_ro("num_steps", &pricer::BrownianBridge::numSteps)
        .def("transform_increments", [](const pricer::BrownianBridge& self, DoubleArray1D z_slice) {
            if (z_slice.shape(0) != self.numSteps()) {
                throw std::invalid_argument(
                    "z_slice length (" + std::to_string(z_slice.shape(0)) +
                    ") must match num_steps (" + std::to_string(self.numSteps()) + ")."
                );
            }

            // Use unique_ptr for exception safety before handing off to the capsule
            auto increments = std::make_unique<std::vector<double>>();

            {
                nb::gil_scoped_release release;
                self.transformIncrements(z_slice.data(), *increments);
            }

            return toNumpy1D(increments.release());
        }, "z_slice"_a, "Transform standard normal draws into Brownian bridge increments.");

	nb::class_<MonteCarloEngine>(m, "MonteCarloEngine")
    // keep_alive<1, 2> ensures 'process' (arg 2) stays alive as long as 'self' (arg 1) exists
    .def(nb::init<const MultivariateGBM&, size_t, size_t, size_t, unsigned int>(),
         "process"_a, "num_paths"_a, "num_steps"_a, "num_reps"_a = 32, "seed"_a = 42,
         nb::keep_alive<1, 2>())

    // Release the GIL during heavy C++ Monte Carlo simulations
    .def("price", &MonteCarloEngine::price,
         "payoff"_a, "maturity"_a, "risk_free_rate"_a, "flag_anti"_a = false,
		nb::call_guard<nb::gil_scoped_release>())

    .def("price_path_dependent", &MonteCarloEngine::pricePathDependent,
         "payoff"_a, "obs_times"_a, "risk_free_rate"_a, "flag_bbridge"_a = true, "flag_anti"_a = false,
         nb::call_guard<nb::gil_scoped_release>())

    .def("price_sobol", &MonteCarloEngine::priceSobol,
         "payoff"_a, "maturity"_a, "risk_free_rate"_a, "flag_bbridge"_a = true, "flag_anti"_a = false,
         nb::call_guard<nb::gil_scoped_release>());

	//MathUtils
	nb::class_<MathUtils>(m, "MathUtils")
    .def_static("compute_cholesky", &MathUtils::computeCholesky, "corr_matrix"_a)
    .def_static("norm_cdf", &MathUtils::normCDF, "x"_a)
    .def_static("inverse_norm_cdf", &MathUtils::inverseNormCDF, "p"_a)
    .def_static("analytical_margrabe", &MathUtils::analyticalMargrabe,
                "s1"_a, "s2"_a, "q1"_a, "q2"_a,
                "sigma1"_a, "sigma2"_a, "rho"_a, "T"_a)
    .def_static("analytical_geometric_basket_call", &MathUtils::analyticalGeometricBasketCall,
                "spots"_a, "dividends"_a, "vols"_a, "corr"_a,
                "r"_a, "strike"_a, "T"_a)
    .def_static("summarize_scalar", &MathUtils::summarizeScalar, "vals"_a)
    .def_static("summarize_vector", &MathUtils::summarizeVector, "d"_a, "vecs"_a)
    .def_static("linear_slope", &MathUtils::linearSlope, "x"_a, "y"_a);

	    // 1. MCResult struct
    nb::class_<MCResult>(m, "MCResult")
        .def(nb::init<>())
        .def(nb::init<double, double>(), "price"_a, "std_error"_a)
        .def_rw("price", &MCResult::price)
        .def_rw("std_error", &MCResult::stdError)
        .def("__repr__", [](const MCResult& r) {
            return "<MCResult price=" + std::to_string(r.price) +
                   ", std_error=" + std::to_string(r.stdError) + ">";
        });

    // 2. Base Payoff class (with overloaded __call__ disambiguation)
    nb::class_<Payoff, PyPayoff>(m, "Payoff")
        .def(nb::init<>())
        .def("__call__",
             nb::overload_cast<const Eigen::VectorXd&>(&Payoff::operator(), nb::const_),
             "terminal_spots"_a)
        .def("__call__",
             nb::overload_cast<const PathMatrix&, const Eigen::VectorXd&>(&Payoff::operator(), nb::const_),
             "path"_a, "initial_spots"_a);

    // 3. DifferentiablePayoff class
    // Note: Because Eigen::VectorXd passed by non-const reference in spotGradient is copied
    // when crossing the NumPy/Eigen boundary, we wrap it to return the gradient vector cleanly in Python.
    nb::class_<DifferentiablePayoff, Payoff, PyDifferentiablePayoff>(m, "DifferentiablePayoff")
        .def(nb::init<>())
        .def("spot_gradient", [](const DifferentiablePayoff& self, const Eigen::VectorXd& spots) {
            Eigen::VectorXd grad;
            self.spotGradient(spots, grad);
            return grad;
        }, "spots"_a, "Returns the pathwise gradient d(Payoff)/d(spots) as a 1D NumPy array");

    // 4. Concrete Payoffs
    nb::class_<MargrabeExchangePayoff, Payoff>(m, "MargrabeExchangePayoff")
        .def(nb::init<>());

    nb::class_<EuropeanCallPayoff, Payoff>(m, "EuropeanCallPayoff")
        .def(nb::init<double>(), "strike"_a);

    nb::class_<EuropeanPutPayoff, Payoff>(m, "EuropeanPutPayoff")
        .def(nb::init<double>(), "strike"_a);

    nb::class_<GeometricBasketCallPayoff, DifferentiablePayoff>(m, "GeometricBasketCallPayoff")
        .def(nb::init<double>(), "strike"_a);

    nb::class_<WorstOfAutocallablePayoff, Payoff>(m, "WorstOfAutocallablePayoff")
        .def(nb::init<const std::vector<double>&, double, double, double, double>(),
             "obs_times"_a,
             "autocall_barrier"_a,
             "protection_barrier"_a,
             "coupon_rate"_a,
             "nominal"_a = 100.0)
        .def("evaluate", &WorstOfAutocallablePayoff::evaluate, "path"_a, "initial_spots"_a);
		
	nb::class_<MarketParams>(m, "MarketParams")
		.def(nb::init<>())
        .def(nb::init<const Eigen::VectorXd&,
                      const Eigen::VectorXd&,
                      const Eigen::VectorXd&,
                      const Eigen::VectorXd&,
                      const Eigen::MatrixXd&>(),
             "spots"_a, "rates"_a, "dividends"_a, "vols"_a, "corr"_a)
        .def_rw("spots", &MarketParams::spots)
        .def_rw("rates", &MarketParams::rates)
        .def_rw("dividends", &MarketParams::dividends)
        .def_rw("vols", &MarketParams::vols)
        .def_rw("corr", &MarketParams::corr);

    nb::class_<MultivariateGBM>(m, "MultivariateGBM")
        .def(nb::init<const MarketParams&>(), "params"_a)
        .def("num_assets", &MultivariateGBM::numAssets)
        .def("numAssets", &MultivariateGBM::numAssets)
        .def("initial_spots", &MultivariateGBM::initialSpots,
             nb::rv_policy::reference_internal)
        .def("initialSpots", &MultivariateGBM::initialSpots,
             nb::rv_policy::reference_internal)
        .def("get_vols", &MultivariateGBM::get_vols,
             nb::rv_policy::reference_internal)
        .def("get_corr", &MultivariateGBM::get_corr,
             nb::rv_policy::reference_internal);

    // Base class: pricer::RandomEngine
    nb::class_<RandomEngine>(m, "RandomEngine")
        .def_ro("dim", &RandomEngine::dim_)
        .def("next_uniform", [](RandomEngine& self) {
            auto* out = new std::vector<double>(self.dim_);
            self.nextUniform(*out);
            return toNumpy1D(out);
        })
        .def("next_normal", [](RandomEngine& self) {
            auto* out = new std::vector<double>(self.dim_);
            self.nextNormal(*out);
            return toNumpy1D(out);
        })
        .def("sample_uniform", [](RandomEngine& self, size_t n) {
            auto* out = new std::vector<double>(n * self.dim_);
            std::vector<double> row(self.dim_);
            for (size_t i = 0; i < n; ++i) {
                self.nextUniform(row);
                std::copy(row.begin(), row.end(), out->begin() + i * self.dim_);
            }
            return toNumpy2D(out, n, self.dim_);
        }, "n"_a)
        .def("sample_normal", [](RandomEngine& self, size_t n) {
            auto* out = new std::vector<double>(n * self.dim_);
            std::vector<double> row(self.dim_);
            for (size_t i = 0; i < n; ++i) {
                self.nextNormal(row);
                std::copy(row.begin(), row.end(), out->begin() + i * self.dim_);
            }
            return toNumpy2D(out, n, self.dim_);
        }, "n"_a);

    // Derived class: pricer::PseudoEngine
    nb::class_<PseudoEngine, RandomEngine>(m, "PseudoEngine")
        .def(nb::init<size_t, uint64_t>(), "dim"_a, "seed"_a = 42);

    // Derived class: pricer::SobolEngine
    nb::class_<SobolEngine, RandomEngine>(m, "SobolEngine")
        .def(nb::init<size_t, uint64_t>(), "dim"_a, "seed"_a = 42)
        .def("dimension", &SobolEngine::dimension)
        .def("reset", &SobolEngine::reset)
        .def("redraw", &SobolEngine::redraw)
        .def("next_uniform_cp", [](SobolEngine& self) {
            auto* out = new std::vector<double>(self.dimension());
            self.nextUniformCP(*out);
            return toNumpy1D(out);
        })
		.def("sample_uniform_cp", [](SobolEngine& self, size_t n) {
            auto* out = new std::vector<double>(n * self.dimension());
            std::vector<double> row(self.dim_);
            for (size_t i = 0; i < n; ++i) {
                self.nextUniformCP(row);
                std::copy(row.begin(), row.end(), out->begin() + i * self.dim_);
            }
            return toNumpy2D(out, n, self.dim_);
        }, "n"_a);
}
