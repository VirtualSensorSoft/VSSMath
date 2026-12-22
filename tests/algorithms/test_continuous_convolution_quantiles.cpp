#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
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
constexpr std::array<Scalar, 9> probabilities{
    0.0, 0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12, 1.0};

Scalar normalCdf(Scalar x) { return 0.5 * std::erfc(-x / std::numbers::sqrt2); }
Scalar normalSurvival(Scalar x) {
  return 0.5 * std::erfc(x / std::numbers::sqrt2);
}

// Independent integral of the convolution of Uniform(0,a) and Uniform(0,b).
Scalar uniformSumCdf(Scalar x, Scalar a, Scalar b) {
  if (x <= 0.0) {
    return 0.0;
  }
  if (x >= a + b) {
    return 1.0;
  }
  const auto square = [](Scalar v) {
    return std::max(0.0, v) * std::max(0.0, v);
  };
  return (square(x) - square(x - a) - square(x - b) + square(x - a - b)) /
         (2.0 * a * b);
}

void boundedContinuous() {
  for (const Scalar a : {0.25, 1.0, 4.0}) {
    for (const Scalar b : {0.25, 1.0, 4.0}) {
      const auto left = uniform(-a, 0.0);
      const auto right = uniform(0.0, b);
      VSS_CHECK(left && right);
      if (!left || !right) {
        continue;
      }
      const std::array<Distribution, 2> terms{left.value(), right.value()};
      const auto law = finiteConvolution(terms, policy);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      for (const Scalar p : probabilities) {
        const auto q = quantile(law.value(), p, policy);
        VSS_CHECK(q);
        if (!q) {
          continue;
        }
        if (p == 0.0 || p == 1.0) {
          VSS_CHECK(q.value() == (p == 0.0 ? -a : b));
          continue;
        }
        const Scalar cdf = uniformSumCdf(q.value() + a, a, b);
        VSS_CHECK(std::abs(cdf - p) <= 2e-12);
        const Scalar epsilon = 1e-7 * std::max(a, b);
        VSS_CHECK(uniformSumCdf(q.value() + a - epsilon, a, b) <= p);
        VSS_CHECK(uniformSumCdf(q.value() + a + epsilon, a, b) >= p);
      }
    }
  }
}

void shiftedNormal() {
  for (const Scalar weight : {0.25, 0.5, 0.75}) {
    const auto left = normal(0.0, 1.0);
    const auto right = bernoulli(weight);
    VSS_CHECK(left && right);
    if (!left || !right) {
      continue;
    }
    const std::array<Distribution, 2> terms{left.value(), right.value()};
    const auto law = finiteConvolution(terms, policy);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    for (const Scalar p : probabilities) {
      const auto q = quantile(law.value(), p, policy);
      VSS_CHECK(q);
      if (!q) {
        continue;
      }
      if (p == 0.0 || p == 1.0) {
        VSS_CHECK(std::isinf(q.value()) &&
                  std::signbit(q.value()) == (p == 0.0));
        continue;
      }
      const auto tail = [&](Scalar x) {
        const auto f = p <= 0.5 ? normalCdf : normalSurvival;
        return ((1.0 - weight) * f(x)) + (weight * f(x - 1.0));
      };
      VSS_CHECK(std::abs(tail(q.value()) - std::min(p, 1.0 - p)) <= 2e-12);
      VSS_CHECK((p <= 0.5 ? tail(q.value() - 1e-7) <= p
                          : tail(q.value() - 1e-7) >= 1.0 - p));
      VSS_CHECK((p <= 0.5 ? tail(q.value() + 1e-7) >= p
                          : tail(q.value() + 1e-7) <= 1.0 - p));
    }
    auto limited = policy;
    limited.iteration.max_iterations = 1U;
    limited.iteration.max_evaluations = 1U;
    const auto exhausted = quantile(law.value(), 0.01, limited);
    VSS_CHECK(!exhausted &&
              exhausted.status().code() == ErrorCode::NoConvergence);
  }
}
} // namespace

int main() {
  boundedContinuous();
  shiftedNormal();
}
