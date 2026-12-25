#include "Test.hpp"

#include <array>
#include <cmath>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/Result.hpp>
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
constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 1000U};

struct Fixture final {
  Result<Distribution> law;
  Scalar mean{};
  Scalar variance{};
};

void scalarMomentAnchors() {
  // Independent closed forms for the specified location, scale and shape.
  const std::array<Fixture, 6> fixtures{{
      {.law = normal(2.0, 3.0), .mean = 2.0, .variance = 9.0},
      {.law = studentT(3.0, 2.0, 2.0), .mean = 2.0, .variance = 12.0},
      {.law = laplace(2.0, 1.0), .mean = 2.0, .variance = 2.0},
      {.law = logistic(2.0, 1.0),
       .mean = 2.0,
       .variance = std::numbers::pi * std::numbers::pi / 3.0},
      {.law = probability::gamma(2.0, 3.0), .mean = 6.0, .variance = 18.0},
      {.law = beta(2.0, 3.0), .mean = 2.0 / 5.0, .variance = 1.0 / 25.0},
  }};
  for (const auto& fixture : fixtures) {
    VSS_CHECK(fixture.law);
    if (!fixture.law) {
      continue;
    }
    const auto center = mean(fixture.law.value(), policy, limits);
    const auto spread = variance(fixture.law.value(), policy, limits);
    VSS_CHECK(center && spread);
    if (center && spread) {
      VSS_CHECK(std::abs(center.value() - fixture.mean) <=
                2.0e-13 * std::abs(fixture.mean));
      VSS_CHECK(std::abs(spread.value() - fixture.variance) <=
                2.0e-13 * std::abs(fixture.variance));
    }
  }
}
void locationScaleMomentGrids() {
  for (const Scalar location : {-2.0, 0.0, 3.0}) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      const auto laplaceLaw = laplace(location, scale);
      const auto logisticLaw = logistic(location, scale);
      VSS_CHECK(laplaceLaw && logisticLaw);
      if (!laplaceLaw || !logisticLaw) {
        continue;
      }
      const auto laplaceMean = mean(laplaceLaw.value(), policy, limits);
      const auto laplaceVariance = variance(laplaceLaw.value(), policy, limits);
      const auto logisticMean = mean(logisticLaw.value(), policy, limits);
      const auto logisticVariance =
          variance(logisticLaw.value(), policy, limits);
      VSS_CHECK(laplaceMean && laplaceVariance && logisticMean &&
                logisticVariance);
      if (!laplaceMean || !laplaceVariance || !logisticMean ||
          !logisticVariance) {
        continue;
      }
      const Scalar expectedLaplace = 2.0 * scale * scale;
      const Scalar expectedLogistic =
          std::numbers::pi * std::numbers::pi * scale * scale / 3.0;
      VSS_CHECK(std::abs(laplaceMean.value() - location) <= 1.0e-13);
      VSS_CHECK(std::abs(logisticMean.value() - location) <= 1.0e-13);
      VSS_CHECK(std::abs(laplaceVariance.value() - expectedLaplace) <=
                2.0e-13 * expectedLaplace);
      VSS_CHECK(std::abs(logisticVariance.value() - expectedLogistic) <=
                2.0e-13 * expectedLogistic);
    }
  }
}

void scalarMomentPolicyBoundaries() {
  const auto gaussian = normal(0.0, 1.0);
  VSS_CHECK(gaussian);
  if (!gaussian) {
    return;
  }
  auto invalid = policy;
  invalid.iteration.abs = 0.0;
  const auto center = mean(gaussian.value(), invalid, limits);
  const auto spread = variance(gaussian.value(), invalid, limits);
  VSS_CHECK(!center && center.status().code() == ErrorCode::InvalidTolerance);
  VSS_CHECK(!spread && spread.status().code() == ErrorCode::InvalidTolerance);

  const auto narrow = truncatedNormal(0.0, 1.0, 8.0, 8.001);
  VSS_CHECK(narrow);
  if (!narrow) {
    return;
  }
  auto exhausted = policy;
  exhausted.iteration.max_evaluations = 0U;
  const auto narrowVariance = variance(narrow.value(), exhausted, limits);
  VSS_CHECK(!narrowVariance &&
            narrowVariance.status().code() == ErrorCode::ResourceLimit);
}

} // namespace

int main() {
  scalarMomentAnchors();
  locationScaleMomentGrids();
  scalarMomentPolicyBoundaries();
}
