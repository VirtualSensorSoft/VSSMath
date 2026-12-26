#include "Test.hpp"

#include <cmath>
#include <optional>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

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

void triangularEndpointModes() {
  const auto left = triangular(0.0, 0.0, 2.0);
  const auto right = triangular(0.0, 2.0, 2.0);
  VSS_CHECK(left && right);
  if (!left || !right) {
    return;
  }
  const auto leftMid = evaluate(left.value(), 1.0, policy);
  const auto rightMid = evaluate(right.value(), 1.0, policy);
  VSS_CHECK(leftMid && rightMid);
  if (leftMid && rightMid) {
    VSS_CHECK(std::abs(leftMid.value().cdf - 0.75) < 1e-13);
    VSS_CHECK(std::abs(rightMid.value().cdf - 0.25) < 1e-13);
    VSS_CHECK(std::abs(leftMid.value().survival - 0.25) < 1e-13);
    VSS_CHECK(std::abs(rightMid.value().survival - 0.75) < 1e-13);
    VSS_CHECK(std::abs(leftMid.value().density_or_mass - 0.5) < 1e-13);
    VSS_CHECK(std::abs(rightMid.value().density_or_mass - 0.5) < 1e-13);
  }
}

void scalarMedianAnchors() {
  const auto cauchy = studentT(1.0, 0.0, 1.0);
  const auto coin = bernoulli(0.25);
  VSS_CHECK(cauchy && coin);
  if (!cauchy || !coin) {
    return;
  }
  const auto continuous = quantile(cauchy.value(), 0.5, policy);
  const auto discrete = quantile(coin.value(), 0.5, policy);
  VSS_CHECK(continuous && discrete);
  if (continuous && discrete) {
    VSS_CHECK(std::abs(continuous.value()) < 1e-12);
    VSS_CHECK(discrete.value() == 0.0);
  }
}
} // namespace

int main() {
  try {
    triangularEndpointModes();
    scalarMedianAnchors();
  } catch (...) {
    return 1;
  }
}
