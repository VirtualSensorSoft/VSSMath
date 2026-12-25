#include "Test.hpp"

#include <array>
#include <cmath>
#include <limits>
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
// High-precision Gamma(1+1/k) and Gamma(1+2/k)-Gamma(1+1/k)^2.
struct Reference {
  Scalar shape;
  Scalar mean;
  Scalar variance;
};
constexpr std::array<Reference, 4> references{{
    {.shape = 0.25, .mean = 24.0, .variance = 39744.0},
    {.shape = 1.0, .mean = 1.0, .variance = 1.0},
    {.shape = 2.0,
     .mean = 0.886226925452758013649084,
     .variance = 0.214601836602551690384339},
    {.shape = 8.0,
     .mean = 0.941742699849701488087404,
     .variance = 0.0195231643352721307891828},
}};

void weibullMoments() {
  for (const auto& reference : references) {
    for (const Scalar scale : {0.25, 1.0, 2.0, 4.0}) {
      const auto law = weibull(reference.shape, scale);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      const auto center = mean(law.value(), policy, limits);
      const auto spread = variance(law.value(), policy, limits);
      VSS_CHECK(center && spread);
      if (center && spread) {
        const Scalar expectedMean = scale * reference.mean;
        const Scalar expectedVariance = scale * scale * reference.variance;
        VSS_CHECK(std::abs(center.value() - expectedMean) <=
                  2e-13 * expectedMean);
        VSS_CHECK(std::abs(spread.value() - expectedVariance) <=
                  2e-13 * expectedVariance);
      }
    }
  }
  VSS_CHECK(weibull(0.0, 1.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(
      weibull(1.0, std::numeric_limits<Scalar>::infinity()).status().code() ==
      ErrorCode::NonFiniteInput);
  const auto huge = weibull(1.0, 1e200);
  VSS_CHECK(huge);
  if (huge) {
    VSS_CHECK(variance(huge.value(), policy, limits).status().code() ==
              ErrorCode::NonFiniteResult);
  }
}
} // namespace

int main() {
  try {
    weibullMoments();
  } catch (...) {
    return 1;
  }
}
