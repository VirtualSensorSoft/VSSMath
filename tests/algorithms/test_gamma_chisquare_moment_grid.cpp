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

void checkMoments(const Distribution& law, Scalar expectedMean,
                  Scalar expectedVariance) {
  const auto center = mean(law, policy, limits);
  const auto spread = variance(law, policy, limits);
  VSS_CHECK(center && spread);
  if (center && spread) {
    VSS_CHECK(std::abs(center.value() - expectedMean) <=
              2.0e-13 * expectedMean);
    VSS_CHECK(std::abs(spread.value() - expectedVariance) <=
              2.0e-13 * expectedVariance);
  }
}

void gammaAndChiSquareMoments() {
  for (const Scalar shape : {0.25, 1.0, 2.0, 16.0, 64.0}) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      const auto law = probability::gamma(shape, scale);
      VSS_CHECK(law);
      if (law) {
        // Gamma uses shape and scale.
        checkMoments(law.value(), shape * scale, (shape * scale) * scale);
      }
    }
  }
  for (const Scalar degrees : {0.5, 2.0, 4.0, 32.0, 128.0}) {
    const auto law = chiSquare(degrees);
    VSS_CHECK(law);
    if (law) {
      // Chi-square is Gamma(degrees/2, scale=2).
      checkMoments(law.value(), degrees, 2.0 * degrees);
    }
  }
}
} // namespace

int main() {
  try {
    gammaAndChiSquareMoments();
  } catch (...) {
    return 1;
  }
}
