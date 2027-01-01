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
#include <nanobind/stl/complex.h>

#include "pricer/RandomizedSobol.hpp"
#include "pricer/Process.hpp"
#include "pricer/Payoff.hpp"
#include "pricer/MonteCarloEngine.hpp"
#include "pricer/BrownianBridge.hpp"
#include "pricer/HestonEngine.hpp"
#include "pricer/HestonAnalytic.hpp"
#include "pricer/ParametricLocalVol.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace pricer;
// Input aliases (accepts NumPy, PyTorch, JAX, etc.)
using DoubleArray1D = nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using DoubleArray2D = nb::ndarray<double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
// Output aliases (converts automatically to numpy.ndarray in Python)
using NumpyDoubleArray1D = nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using NumpyDoubleArray2D = nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

static NumpyDoubleArray1D toNumpy1D(std::vector<double>* vec) {
    nb::capsule owner(vec, [](void* p) noexcept {
        delete static_cast<std::vector<double>*>(p);
    });
    size_t shape[1] = { vec->size() };
    return NumpyDoubleArray1D(vec->data(), 1, shape, owner);
}

static NumpyDoubleArray2D toNumpy2D(
    std::vector<double>* vec, size_t rows, size_t cols) {
    nb::capsule owner(vec, [](void* p) noexcept {
        delete static_cast<std::vector<double>*>(p);
    });
    size_t shape[2] = { rows, cols };
    return NumpyDoubleArray2D(vec->data(), 2, shape, owner);
}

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
    m.doc() = "Nanobind bindings for LocalVol surface, HestonEngine, HestonAnalytic, BrownianBridge, MathUtils, Monte Carlo Payoff, multivariate GBM pricer, PseudoEngine, and SobolEngine";

	nb::class_<ParametricSkewLocalVol>(m, "ParametricSkewLocalVol")
        // Default constructor + keyword-argument constructor matching struct fields
        .def(nb::init<>())
        .def("__init__", [](ParametricSkewLocalVol *self,
                            double s0, double atmVol, double skew,
                            double smile, double minVol, double maxVol) {
            new (self) ParametricSkewLocalVol{s0, atmVol, skew, smile, minVol, maxVol};
        },
        "s0"_a = 100.0,
        "atm_vol"_a = 0.22,
        "skew"_a = -0.35,
        "smile"_a = 0.15,
        "min_vol"_a = 0.03,
        "max_vol"_a = 2.00)
		// Read-write properties (using PEP 8 snake_case in Python)
        .def_rw("s0", &ParametricSkewLocalVol::s0)
        .def_rw("atm_vol", &ParametricSkewLocalVol::atmVol)
        .def_rw("skew", &ParametricSkewLocalVol::skew)
        .def_rw("smile", &ParametricSkewLocalVol::smile)
        .def_rw("min_vol", &ParametricSkewLocalVol::minVol)
        .def_rw("max_vol", &ParametricSkewLocalVol::maxVol)
        // Callable interface
        .def("__call__", &ParametricSkewLocalVol::operator(),
             "spot"_a, "time"_a = 0.0);

    // 1. Bind the free function heston_cf
    m.def("heston_cf", &heston_cf,
          "u"_a, "S"_a, "T"_a, "p"_a,
          "Evaluate the Heston characteristic function");

    // 2. Bind CachedHestonPricer
    nb::class_<CachedHestonPricer>(m, "CachedHestonPricer")
        .def(nb::init<double, double, double, double, const HestonParams&, double, int>(),
             "S"_a, "r"_a, "q"_a, "T"_a, "p"_a, "u_max"_a = 100.0, "n_steps"_a = 1000)
        .def("price_call", &CachedHestonPricer::price_call,
             "K"_a,
             "Price a European call option for strike K using cached quadrature weights")
        .def("price_chain", [](const CachedHestonPricer& self, DoubleArray1D strikes) {
			size_t n = strikes.shape(0);
			// 1. Copy input view into a vector (or pass spans/pointers if preferred)
			std::vector<double> strike_vec(strikes.data(), strikes.data() + n);

			// Allocate output buffer on the C++ heap and transfer ownership to NumPy
			auto out_vec = std::make_unique<std::vector<double>>(n);
			{
				nb::gil_scoped_release release;
				out_vec = std::make_unique<std::vector<double>>(self.price_chain(strike_vec));
			}
			return toNumpy1D(out_vec.release());
		}, "strikes"_a, "Batch price a list of strikes");
	// 1. Bind HestonParams
    nb::class_<HestonParams>(m, "HestonParams")
        .def(nb::init<>())
        .def(nb::init<double, double, double, double, double>(),
             "v0"_a = 0.04, "kappa"_a = 1.5, "theta"_a = 0.04, "xi"_a = 0.40, "rho"_a = -0.70)
        .def_rw("v0", &HestonParams::v0)
        .def_rw("kappa", &HestonParams::kappa)
        .def_rw("theta", &HestonParams::theta)
        .def_rw("xi", &HestonParams::xi)
        .def_rw("rho", &HestonParams::rho);
	// 2. Bind MultiAssetHestonParams
    nb::class_<MultiAssetHestonParams>(m, "MultiAssetHestonParams")
        .def(nb::init<>())
        .def_rw("spots", &MultiAssetHestonParams::spots)
        .def_rw("rates", &MultiAssetHestonParams::rates)
        .def_rw("dividends", &MultiAssetHestonParams::dividends)
        .def_rw("heston", &MultiAssetHestonParams::heston)
        .def_rw("corr", &MultiAssetHestonParams::corr);
	// 3. Bind MultiAssetHeston
    nb::class_<MultiAssetHeston>(m, "MultiAssetHeston")
        .def(nb::init<const MultiAssetHestonParams&>(), "params"_a)
        .def_prop_ro("num_assets", &MultiAssetHeston::numAssets)
        .def("initial_spots", &MultiAssetHeston::initialSpots, nb::rv_policy::reference_internal)
        .def("initial_log_spots", &MultiAssetHeston::initialLogSpots, nb::rv_policy::reference_internal)
        .def("get_v0s", &MultiAssetHeston::get_v0s, nb::rv_policy::reference_internal);
    // 4. Bind HestonMCEngine
    nb::class_<HestonMCEngine>(m, "HestonMCEngine")
        .def(nb::init<const MultiAssetHeston&, size_t, size_t, size_t, unsigned int>(),
             "process"_a, "num_paths"_a, "num_steps"_a, "num_reps"_a, "seed"_a = 42,
             // Keep arg 2 (process) alive at least as long as arg 1 (self)
             nb::keep_alive<1, 2>())
        .def("price", &HestonMCEngine::price,
             "payoff"_a, "maturity"_a, "risk_free_rate"_a, "psi_crit"_a = 1.5);
			 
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
	nb::module_ math_mod = m.def_submodule("MathUtils", "Mathematical and statistical utilities")
		.def("compute_cholesky", &pricer::MathUtils::computeCholesky, "corr_matrix"_a)
		.def("norm_pdf", &pricer::MathUtils::normPDF<double>, "x"_a)
		.def("norm_cdf", &pricer::MathUtils::normCDF<double>, "x"_a)
		.def("inverse_norm_cdf", &pricer::MathUtils::inverseNormCDF<double>, "p"_a)
		.def("analytical_margrabe", &pricer::MathUtils::analyticalMargrabe,
					"s1"_a, "s2"_a, "q1"_a, "q2"_a,
					"sigma1"_a, "sigma2"_a, "rho"_a, "T"_a)
		.def("analytical_geometric_basket_call", &pricer::MathUtils::analyticalGeometricBasketCall,
                "spots"_a, "dividends"_a, "vols"_a, "corr"_a,
                "r"_a, "strike"_a, "T"_a)
		.def("summarize_scalar", &pricer::MathUtils::summarizeScalar, "vals"_a)
		.def("summarize_vector", &pricer::MathUtils::summarizeVector, "d"_a, "vecs"_a)
		.def("linear_slope", &pricer::MathUtils::linearSlope, "x"_a, "y"_a);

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
