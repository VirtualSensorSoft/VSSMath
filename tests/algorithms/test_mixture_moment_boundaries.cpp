#include "Test.hpp"

#include <array>
#include <cstdlib>
#include <optional>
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

void zeroMassDoesNotChangeExistence() {
  const auto normalLaw = normal(2.0, 3.0);
  const auto cauchyLaw = studentT(1.0, 0.0, 1.0);
  const auto infiniteVariance = studentT(2.0, 0.0, 1.0);
  VSS_CHECK(normalLaw && cauchyLaw && infiniteVariance);
  if (!normalLaw || !cauchyLaw || !infiniteVariance) {
    return;
  }
  for (const auto& other : {cauchyLaw.value(), infiniteVariance.value()}) {
    const std::array<WeightedLaw, 2> terms{
        {{.law = other, .weight = 0.0},
         {.law = normalLaw.value(), .weight = 1.0}}};
    const auto law = mixture(terms, policy);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    const auto center = mean(law.value(), policy, limits);
    const auto spread = variance(law.value(), policy, limits);
    VSS_CHECK(center && spread);
    if (center && spread) {
      VSS_CHECK(center.value() == 2.0);
      VSS_CHECK(spread.value() == 9.0);
    }
    const std::array<WeightedLaw, 2> positive{
        {{.law = other, .weight = 0.25},
         {.law = normalLaw.value(), .weight = 0.75}}};
    const auto active = mixture(positive, policy);
    VSS_CHECK(active);
    if (!active) {
      continue;
    }
    const auto activeVariance = variance(active.value(), policy, limits);
    VSS_CHECK(!activeVariance &&
              activeVariance.status().code() == ErrorCode::InvalidDomain);
  }
}

void finiteVarianceOverflow() {
  const auto left = normal(0.0, 1e200);
  const auto right = normal(1.0, 1e200);
  VSS_CHECK(left && right);
  if (!left || !right) {
    return;
  }
  const std::array<WeightedLaw, 2> terms{
      {{.law = left.value(), .weight = 1.0},
       {.law = right.value(), .weight = 1.0}}};
  const auto law = mixture(terms, policy);
  VSS_CHECK(law);
  if (law) {
    const auto spread = variance(law.value(), policy, limits);
    VSS_CHECK(!spread && spread.status().code() == ErrorCode::NonFiniteResult);
  }
}
} // namespace

int main() {
  try {
    zeroMassDoesNotChangeExistence();
    finiteVarianceOverflow();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
