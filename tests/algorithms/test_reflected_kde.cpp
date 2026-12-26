#include "Test.hpp"

#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/SampleView.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/covariance/PropagationResult.hpp>
#include <vss/math/statistics/Empirical.hpp>
#include <vss/math/statistics/Weighted.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::statistics;

Scalar gaussian(Scalar x) {
  return std::exp(-0.5 * x * x) / std::sqrt(2.0 * std::numbers::pi);
}

// Images beyond |k|=12 have distance at least 23.5 on this interval.
// Their total is bounded by the first omitted pair times a geometric tail.
Scalar reference(Scalar x) {
  Scalar sum = 0.0;
  for (int k = -12; k <= 12; ++k) {
    const Scalar shift = 2.0 * k;
    sum += gaussian(x - 0.375 - shift) + gaussian(x + 0.375 - shift);
  }
  return sum;
}

// Integrate each reflected Gaussian analytically over the bounded interval.
// This reference does not use the product KDE or its quadrature grid.
Scalar referenceIntegral() {
  const Scalar scale = std::numbers::sqrt2;
  Scalar sum = 0.0;
  for (int k = -12; k <= 12; ++k) {
    for (const Scalar center : {0.375 + (2.0 * k), -0.375 + (2.0 * k)}) {
      sum +=
          0.5 * (std::erf((1.0 - center) / scale) - std::erf(-center / scale));
    }
  }
  return sum;
}

void reflectedReference() {
  const Matrix observations(1U, 1U, 0.375);
  Matrix evaluation(101U, 1U, 0.0);
  for (Extent i = 0U; i < 101U; ++i) {
    evaluation.at(i, 0U) = static_cast<Scalar>(i) / 100.0;
  }
  Matrix bounds(1U, 2U, 0.0);
  bounds.at(0U, 1U) = 1.0;
  const Vector bandwidth(1U, 1.0);
  const SampleView x{
      .rows = observations.view(), .observation_shape = {}, .valid = {}};
  const SampleView points{
      .rows = evaluation.view(), .observation_shape = {}, .valid = {}};
  const WeightSpec weights{.rule = WeightRule::unweighted,
                           .rowWeights = std::nullopt,
                           .componentWeights = std::nullopt,
                           .frequencyCounts = {}};
  const KernelSpec kernel{.kernel = KernelKind::gaussian,
                          .bandwidth = bandwidth.view(),
                          .reflection_bounds = bounds.view()};
  const ProbabilityPolicy policy{.iteration = {.abs = 1e-12,
                                               .rel = 1e-12,
                                               .max_iterations = 4096U,
                                               .max_evaluations = 4096U,
                                               .bracket = std::nullopt},
                                 .max_draws = 1U,
                                 .abs_log_error = 1e-12};
  const Limits limits{
      .elements = 4096U, .bytes = 1048576U, .evaluations = 100000U};
  const auto density =
      kernelDensityEstimate(x, weights, points, kernel, policy, limits);
  VSS_CHECK(density.hasValue());
  if (!density) {
    return;
  }
  VSS_CHECK(density.value().size() == points.rows.rows());
  const Scalar tailBound =
      4.0 * gaussian(23.5) / (1.0 - std::exp(-((2.0 * 23.5) + 2.0)));
  VSS_CHECK(tailBound < 1e-12);
  for (Extent i = 0U; i < 101U; ++i) {
    const Scalar expected = reference(evaluation.at(i, 0U));
    VSS_CHECK(std::abs(density.value().at(i) - expected) <=
              1e-12 + (1e-12 * std::abs(expected)) + tailBound);
  }
  Scalar integral = 0.0;
  for (Extent i = 1U; i < 100U; ++i) {
    integral += density.value().at(i);
  }
  integral =
      (integral + 0.5 * (density.value().at(0U) + density.value().at(100U))) /
      100.0;
  const Scalar expectedIntegral = referenceIntegral();
  VSS_CHECK(std::abs(expectedIntegral - 1.0) <= tailBound + 1e-14);
  VSS_CHECK(std::abs(integral - expectedIntegral) <=
            policy.iteration.abs +
                (policy.iteration.rel * std::abs(expectedIntegral)) +
                tailBound);
  // A work cap is independent of the bandwidth. Even the narrow kernel
  // needs more than one reflected image evaluation for this fixture.
  const Vector narrowBandwidth(1U, 0.05);
  KernelSpec narrow = kernel;
  narrow.bandwidth = narrowBandwidth.view();
  Limits insufficient = limits;
  insufficient.evaluations = 1U;
  const auto exhausted =
      kernelDensityEstimate(x, weights, points, narrow, policy, insufficient);
  VSS_CHECK(!exhausted.hasValue() &&
            exhausted.status().code() == ErrorCode::NoConvergence);
  // One observation and one evaluation require six Gaussian image terms
  // under the certified symmetric truncation. Five must not publish a value.
  const SampleView onePoint{
      .rows = observations.view(), .observation_shape = {}, .valid = {}};
  Limits imageBudget = limits;
  imageBudget.evaluations = 6U;
  const auto enough =
      kernelDensityEstimate(x, weights, onePoint, narrow, policy, imageBudget);
  VSS_CHECK(enough && enough.value().size() == 1U &&
            std::isfinite(enough.value().at(0U)));
  imageBudget.evaluations = 5U;
  const auto imageExhausted =
      kernelDensityEstimate(x, weights, onePoint, narrow, policy, imageBudget);
  VSS_CHECK(!imageExhausted &&
            imageExhausted.status().code() == ErrorCode::NoConvergence);
  ProbabilityPolicy shortSearch = policy;
  shortSearch.iteration.max_iterations = 1U;
  const auto tailUnbounded =
      kernelDensityEstimate(x, weights, onePoint, kernel, shortSearch, limits);
  VSS_CHECK(!tailUnbounded &&
            tailUnbounded.status().code() == ErrorCode::NoConvergence);
  Limits exhaustedBudget = limits;
  exhaustedBudget.evaluations = 1U;
  for (const Scalar invalid : {-1.0, std::numeric_limits<Scalar>::infinity(),
                               std::numeric_limits<Scalar>::quiet_NaN()}) {
    ProbabilityPolicy bad = policy;
    bad.iteration.abs = invalid;
    const auto rejected =
        kernelDensityEstimate(x, weights, points, kernel, bad, exhaustedBudget);
    VSS_CHECK(!rejected.hasValue() &&
              rejected.status().code() == ErrorCode::InvalidTolerance);
    bad = policy;
    bad.iteration.rel = invalid;
    const auto relative =
        kernelDensityEstimate(x, weights, points, kernel, bad, exhaustedBudget);
    VSS_CHECK(!relative.hasValue() &&
              relative.status().code() == ErrorCode::InvalidTolerance);
    bad = policy;
    bad.abs_log_error = invalid;
    const auto logarithmic =
        kernelDensityEstimate(x, weights, points, kernel, bad, exhaustedBudget);
    VSS_CHECK(!logarithmic.hasValue() &&
              logarithmic.status().code() == ErrorCode::InvalidTolerance);
  }
}
} // namespace

int main() { reflectedReference(); }
