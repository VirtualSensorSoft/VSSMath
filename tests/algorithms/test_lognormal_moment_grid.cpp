#include "Test.hpp"

#include <cmath>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/DistributionMoments.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};
constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 100U};

void lognormalMoments() {
  for (const Scalar location : {-2.0, 0.0, 2.0}) {
    for (const Scalar scale : {0.25, 1.0, 2.0}) {
      const auto law = lognormal(location, scale);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      const auto center = mean(law.value(), policy, limits);
      const auto spread = variance(law.value(), policy, limits);
      VSS_CHECK(center && spread);
      if (!center || !spread) {
        continue;
      }
      // E[exp(Z)] and centered Var(exp(Z)) for Z ~ N(location,scale^2).
      const Scalar squared = scale * scale;
      const Scalar expectedMean = std::exp(location + (squared / 2.0));
      const Scalar expectedVariance =
          std::exp((2.0 * location) + squared) * std::expm1(squared);
      VSS_CHECK(std::abs(center.value() - expectedMean) <=
                2.0e-13 * expectedMean);
      VSS_CHECK(std::abs(spread.value() - expectedVariance) <=
                2.0e-13 * expectedVariance);
    }
  }
}
} // namespace

int main() {
  try {
    lognormalMoments();
  } catch (...) {
    return 1;
  }
}
