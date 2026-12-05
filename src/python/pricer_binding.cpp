#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

#include "pricer/RandomizedSobol.hpp"

namespace nb = nanobind;
using namespace nb::literals;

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

NB_MODULE(pricer_ext, m) {
    m.doc() = "Nanobind bindings for PseudoEngine and SobolEngine";

    // Base class: pricer::RandomEngine
    nb::class_<pricer::RandomEngine>(m, "RandomEngine")
        .def_ro("dim", &pricer::RandomEngine::dim_)
        .def("next_uniform", [](pricer::RandomEngine& self) {
            auto* out = new std::vector<double>(self.dim_);
            self.nextUniform(*out);
            return toNumpy1D(out);
        })
        .def("next_normal", [](pricer::RandomEngine& self) {
            auto* out = new std::vector<double>(self.dim_);
            self.nextNormal(*out);
            return toNumpy1D(out);
        })
        .def("sample_uniform", [](pricer::RandomEngine& self, size_t n) {
            auto* out = new std::vector<double>(n * self.dim_);
            std::vector<double> row(self.dim_);
            for (size_t i = 0; i < n; ++i) {
                self.nextUniform(row);
                std::copy(row.begin(), row.end(), out->begin() + i * self.dim_);
            }
            return toNumpy2D(out, n, self.dim_);
        }, "n"_a)
        .def("sample_normal", [](pricer::RandomEngine& self, size_t n) {
            auto* out = new std::vector<double>(n * self.dim_);
            std::vector<double> row(self.dim_);
            for (size_t i = 0; i < n; ++i) {
                self.nextNormal(row);
                std::copy(row.begin(), row.end(), out->begin() + i * self.dim_);
            }
            return toNumpy2D(out, n, self.dim_);
        }, "n"_a);

    // Derived class: pricer::PseudoEngine
    nb::class_<pricer::PseudoEngine, pricer::RandomEngine>(m, "PseudoEngine")
        .def(nb::init<size_t, uint64_t>(), "dim"_a, "seed"_a = 42);

    // Derived class: pricer::SobolEngine
    nb::class_<pricer::SobolEngine, pricer::RandomEngine>(m, "SobolEngine")
        .def(nb::init<size_t, uint64_t>(), "dim"_a, "seed"_a = 42)
        .def("dimension", &pricer::SobolEngine::dimension)
        .def("reset", &pricer::SobolEngine::reset)
        .def("redraw", &pricer::SobolEngine::redraw)
        .def("next_uniform_cp", [](pricer::SobolEngine& self) {
            auto* out = new std::vector<double>(self.dimension());
            self.nextUniformCP(*out);
            return toNumpy1D(out);
        })
		.def("sample_uniform_cp", [](pricer::SobolEngine& self, size_t n) {
            auto* out = new std::vector<double>(n * self.dimension());
            std::vector<double> row(self.dim_);
            for (size_t i = 0; i < n; ++i) {
                self.nextUniformCP(row);
                std::copy(row.begin(), row.end(), out->begin() + i * self.dim_);
            }
            return toNumpy2D(out, n, self.dim_);
        }, "n"_a);
}
