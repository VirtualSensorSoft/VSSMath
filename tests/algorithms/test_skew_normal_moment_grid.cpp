#include "Test.hpp"

#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/DistributionMoments.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1e-13,
                                                 .rel = 1e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2e-9};
constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 100U};

void skewNormalMoments() {
  for (const Scalar shape : {-8.0, -1.0, 0.0, 1.0, 8.0}) {
    for (const Scalar scale : {0.5, 1.0, 2.0}) {
      for (const Scalar location : {-3.0, 0.0, 4.0}) {
        const auto law = skewNormal(location, scale, shape);
        const auto reflected = skewNormal(-location, scale, -shape);
        VSS_CHECK(law && reflected);
        if (!law || !reflected) {
          continue;
        }
        const Scalar delta = shape / std::sqrt(1.0 + (shape * shape));
        const Scalar expectedMean =
            location + (scale * delta * std::sqrt(2.0 / std::numbers::pi));
        const Scalar expectedVariance =
            scale * scale * (1.0 - 2.0 * delta * delta / std::numbers::pi);
        const auto m = mean(law.value(), policy, limits);
        const auto v = variance(law.value(), policy, limits);
        const auto rm = mean(reflected.value(), policy, limits);
        const auto rv = variance(reflected.value(), policy, limits);
        VSS_CHECK(m && v && rm && rv);
        if (m && v && rm && rv) {
          VSS_CHECK(std::abs(m.value() - expectedMean) <=
                    2e-13 * (1.0 + std::abs(expectedMean)));
          VSS_CHECK(std::abs(v.value() - expectedVariance) <=
                    2e-13 * expectedVariance);
          VSS_CHECK(std::abs(m.value() + rm.value()) <= 2e-13);
          VSS_CHECK(std::abs(v.value() - rv.value()) <=
                    2e-13 * expectedVariance);
        }
      }
    }
  }
  VSS_CHECK(skewNormal(0.0, 0.0, 1.0).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(skewNormal(0.0, 1.0, std::numeric_limits<Scalar>::infinity())
                .status()
                .code() == ErrorCode::NonFiniteInput);
  const auto huge = skewNormal(0.0, 1e200, 1.0);
  VSS_CHECK(huge);
  if (huge) {
    VSS_CHECK(variance(huge.value(), policy, limits).status().code() ==
              ErrorCode::NonFiniteResult);
  }
}
} // namespace

int main() {
  try {
    skewNormalMoments();
  } catch (...) {
    return 1;
  }
}
