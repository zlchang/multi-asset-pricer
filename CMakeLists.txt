cmake_minimum_required(VERSION 3.24)
project(MultiAssetPricer VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Enable aggressive compiler optimizations for Release builds
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")

include(FetchContent)

# 1. Eigen (Linear Algebra)
FetchContent_Declare(
  Eigen3
  GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
  GIT_TAG 5.0.1
  FIND_PACKAGE_ARGS NAMES Eigen3
)
FetchContent_MakeAvailable(Eigen3)
#Find the Eigen3 package installed via Homebrew
#find_package(Eigen3 REQUIRED)

# 2. GoogleTest (Unit Testing)
FetchContent_Declare(
  GTest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.18.0
  FIND_PACKAGE_ARGS NAMES GTest
)
FetchContent_MakeAvailable(GTest)
# Find the locally installed Google Test package from Homebrew
#find_package(GTest REQUIRED)
set(BOOST_INCLUDE_LIBRARIES math random)
set(BOOST_ENABLE_CMAKE ON)
set(BOOST_ENABLE_COMPATIBILITY_TARGETS ON)
include(FetchContent)
FetchContent_Declare(
    Boost
	URL https://github.com/boostorg/boost/releases/download/boost-1.92.0/boost-1.92.0-cmake.tar.xz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
	FIND_PACKAGE_ARGS NAMES Boost
)
FetchContent_MakeAvailable(Boost)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT
)
find_package(nanobind CONFIG REQUIRED)

# Core Library
add_library(pricer_core
    src/Process.cpp
    src/MonteCarloEngine.cpp
	src/MonteCarloGreeks.cpp
	src/HestonEngine.cpp
	src/HestonSLVEngine.cpp
)
target_include_directories(pricer_core PUBLIC include)
target_link_libraries(pricer_core PUBLIC Eigen3::Eigen Boost::headers)
# nanobind Sobol module target
nanobind_add_module(
    pricer_ext
    src/python/pricer_binding.cpp
)
target_link_libraries(pricer_ext PRIVATE pricer_core)

# Unit Tests
enable_testing()
add_executable(run_tests tests/test_margrabe.cpp
	tests/test_autocall.cpp
	tests/test_geometric_basket.cpp
	tests/test_sobol_slope.cpp
	tests/test_bridge_autocall.cpp
	tests/test_pathwise_lrm.cpp
	tests/test_lrm_fd_autocall.cpp
	tests/test_pde_rqmc_1d.cpp
	tests/test_two_asset_adi.cpp
	tests/test_heston_forward.cpp
	tests/test_heston_slv.cpp
	tests/test_heston_autocall.cpp
	tests/test_heston_analytic.cpp
	tests/test_impliedVol.cpp
)

target_link_libraries(run_tests PRIVATE pricer_core GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(run_tests)
