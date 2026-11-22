#pragma once
#include <vector>
#include <cmath>
#include <stdexcept>
#include <cstddef>

namespace pricer {

class BrownianBridge {
public:
    // times: strictly increasing observation times {t_1, t_2, ..., t_M}, t_0 = 0 implied
    explicit BrownianBridge(const std::vector<double>& times)
        : times_(times), nSteps_(times.size()) {
        if (nSteps_ == 0) {
            throw std::invalid_argument("BrownianBridge requires at least one time step.");
        }
        buildSchedule();
    }

    size_t numSteps() const { return nSteps_; }

    // Input: zSlice of length nSteps_ (standard normals for ONE asset).
    // Output: increments of length nSteps_ where increments[k] = W(t_{k+1}) - W(t_k) (with t_0 = 0).
    void transformIncrements(const double* zSlice, std::vector<double>& increments) const {
        increments.resize(nSteps_);
        std::vector<double> path(nSteps_ + 1, 0.0); // path[0] = W(0) = 0

        for (size_t i = 0; i < nSteps_; ++i) {
            const auto& node = schedule_[i];
            double leftVal = (node.leftIdx == 0) ? 0.0 : path[node.leftIdx];
            double rightVal = (node.rightIdx == 0) ? 0.0 : path[node.rightIdx];

            path[node.targetIdx] =
                leftVal + node.alpha * (rightVal - leftVal) + node.beta * zSlice[i];
        }

        for (size_t k = 0; k < nSteps_; ++k) {
            increments[k] = path[k + 1] - path[k];
        }
    }

private:
    struct BridgeNode {
        size_t targetIdx; // index in [1..nSteps_]
        size_t leftIdx;   // index in [0..nSteps_] (0 means t=0)
        size_t rightIdx;  // index in [0..nSteps_] (0 means beyond final step)
        double alpha;
        double beta;
    };

    std::vector<double> times_;
    size_t nSteps_;
    std::vector<BridgeNode> schedule_;

    double timeAt(size_t idx) const {
        return (idx == 0) ? 0.0 : times_[idx - 1];
    }

    void buildSchedule() {
        schedule_.clear();
        schedule_.reserve(nSteps_);

        // Track which path indices [1..nSteps_] have been populated
        std::vector<bool> populated(nSteps_ + 1, false);
        populated[0] = true;

        // Step 0: sample final point nSteps_ from t=0
        {
            double tRight = times_.back();
            schedule_.push_back({nSteps_, 0, 0, 0.0, std::sqrt(tRight)});
            populated[nSteps_] = true;
        }

        // Fill remaining points by repeatedly bisecting the largest unpopulated gap
        for (size_t step = 1; step < nSteps_; ++step) {
            size_t bestLeft = 0;
            size_t bestRight = 0;
            size_t bestMid = 0;
            size_t maxSpan = 0;

            size_t left = 0;
            while (left < nSteps_) {
                if (!populated[left]) {
                    ++left;
                    continue;
                }
                size_t right = left + 1;
                while (right <= nSteps_ && !populated[right]) {
                    ++right;
                }
                size_t span = right - left;
                if (span > maxSpan && span >= 2) {
                    maxSpan = span;
                    bestLeft = left;
                    bestRight = right;
                    bestMid = left + span / 2;
                }
                left = right;
            }

            double tL = timeAt(bestLeft);
            double tR = timeAt(bestRight);
            double tM = timeAt(bestMid);

            double alpha = (tM - tL) / (tR - tL);
            double beta = std::sqrt(((tM - tL) * (tR - tM)) / (tR - tL));

            schedule_.push_back({bestMid, bestLeft, bestRight, alpha, beta});
            populated[bestMid] = true;
        }
    }
};

} // namespace pricer