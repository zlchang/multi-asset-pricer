// include/pricer/Parallel.hpp
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <future>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

namespace pricer {

// fn(rep, seed, nPaths) -> Result. Result is one replication's estimate.
template <class Fn>
auto parallelReplications(size_t numReps, size_t numPaths, uint64_t masterSeed, Fn&& fn)
    -> std::vector<std::invoke_result_t<Fn&, uint64_t, size_t>>
{
    using Result = std::invoke_result_t<Fn&, uint64_t, size_t>;
    if (numReps == 0 || numPaths < numReps)
        throw std::invalid_argument("need numPaths >= numReps > 0");

    std::vector<Result> out(numReps);
    //const size_t base = numPaths / numReps, rem = numPaths % numReps;
    const size_t nThreads = std::min<size_t>(
        std::max(1u, std::thread::hardware_concurrency()), numReps);

    std::atomic<size_t> counter{0};
    auto work = [&] {
        for (size_t r; (r = counter.fetch_add(1)) < numReps; )
            //out[r] = fn(masterSeed + r, base + (r < rem ? 1 : 0));
			out[r] = fn(masterSeed + r, numPaths);
    };

    std::vector<std::future<void>> fs;
    for (size_t t = 0; t < nThreads; ++t)
        fs.push_back(std::async(std::launch::async, work));
    for (auto& f : fs) f.get();   // rethrows worker exceptions
    return out;
}

} // namespace pricer