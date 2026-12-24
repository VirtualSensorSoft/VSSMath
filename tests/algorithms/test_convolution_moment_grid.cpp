#include "Test.hpp"
#include "vss/math/Limits.hpp"

#include <array>
#include <cmath>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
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

void convolutionMomentGrid() {
  for (const Scalar location : {-2.0, 0.0, 3.0}) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      for (const Scalar p : {0.0, 0.25, 0.5, 1.0}) {
        const auto first = normal(location, scale);
        const auto second = bernoulli(p);
        VSS_CHECK(first && second);
        if (!first || !second) {
          continue;
        }
        const std::array<Distribution, 2> terms{first.value(), second.value()};
        const auto sum = finiteConvolution(terms, policy);
        VSS_CHECK(sum);
        if (!sum) {
          continue;
        }
        const auto center = mean(sum.value(), policy, limits);
        const auto spread = variance(sum.value(), policy, limits);
        VSS_CHECK(center && spread);
        if (center && spread) {
          const Scalar expectedMean = location + p;
          const Scalar expectedVariance = (scale * scale) + (p * (1.0 - p));
          VSS_CHECK(std::abs(center.value() - expectedMean) <= 1.0e-12);
          VSS_CHECK(std::abs(spread.value() - expectedVariance) <=
                    1.0e-12 * expectedVariance);
        }
      }
    }
  }
  // Independent uniform sums retain their individual centered variances.
  for (const Scalar width : {0.25, 1.0, 4.0}) {
    const auto left = uniform(-width, width);
    const auto right = uniform(0.0, width);
    VSS_CHECK(left && right);
    if (!left || !right) {
      continue;
    }
    const std::array<Distribution, 2> terms{left.value(), right.value()};
    const auto sum = finiteConvolution(terms, policy);
    VSS_CHECK(sum);
    if (!sum) {
      continue;
    }
    const auto center = mean(sum.value(), policy, limits);
    const auto spread = variance(sum.value(), policy, limits);
    VSS_CHECK(center && spread);
    if (center && spread) {
      const Scalar expectedVariance = (5.0 * width * width) / 12.0;
      VSS_CHECK(std::abs(center.value() - (width / 2.0)) <= 1.0e-12);
      VSS_CHECK(std::abs(spread.value() - expectedVariance) <=
                1.0e-12 * expectedVariance);
    }
  }
  for (const Scalar p : {0.0, 0.25, 0.5, 1.0}) {
    const auto a = bernoulli(p);
    const auto b = bernoulli(0.75);
    VSS_CHECK(a && b);
    if (!a || !b) {
      continue;
    }
    const std::array<Distribution, 2> terms{a.value(), b.value()};
    const auto sum = finiteConvolution(terms, policy);
    VSS_CHECK(sum);
    if (!sum) {
      continue;
    }
    const auto m = mean(sum.value(), policy, limits);
    const auto v = variance(sum.value(), policy, limits);
    VSS_CHECK(m && v);
    if (m && v) {
      VSS_CHECK(std::abs(m.value() - (p + 0.75)) < 1e-12);
      VSS_CHECK(std::abs(v.value() - (p * (1.0 - p) + 0.1875)) < 1e-12);
    }
  }
}
void convolutionRangeChecks() {
  const auto shifted = normal(1.0e12, 0.25);
  const auto coin = bernoulli(0.5);
  VSS_CHECK(shifted && coin);
  if (shifted && coin) {
    const std::array<Distribution, 2> terms{shifted.value(), coin.value()};
    const auto sum = finiteConvolution(terms, policy);
    VSS_CHECK(sum);
    if (sum) {
      const auto center = mean(sum.value(), policy, limits);
      const auto spread = variance(sum.value(), policy, limits);
      VSS_CHECK(center && center.value() == 1.0e12 + 0.5);
      VSS_CHECK(spread && std::abs(spread.value() - 0.3125) <= 1.0e-12);
    }
  }
  const auto left = normal(0.0, 1.0e154);
  const auto right = normal(0.0, 1.0e154);
  VSS_CHECK(left && right);
  if (!left || !right) {
    return;
  }
  const std::array<Distribution, 2> terms{left.value(), right.value()};
  const auto sum = finiteConvolution(terms, policy);
  VSS_CHECK(sum);
  if (!sum) {
    return;
  }
  const auto center = mean(sum.value(), policy, limits);
  VSS_CHECK(center && center.value() == 0.0);
  const auto spread = variance(sum.value(), policy, limits);
  VSS_CHECK(!spread && spread.status().code() == ErrorCode::NonFiniteResult);
}
} // namespace

int main() {
  try {
    convolutionMomentGrid();
    convolutionRangeChecks();
  } catch (...) {
    return 1;
  }
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.finite-convolution.mean
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.finite-convolution.variance
