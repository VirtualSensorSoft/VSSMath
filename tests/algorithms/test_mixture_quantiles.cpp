#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <numeric>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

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
constexpr std::array<Scalar, 9> probabilities{
    0.0, 0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12, 1.0};

Scalar normalCdf(Scalar x) { return 0.5 * std::erfc(-x / std::numbers::sqrt2); }
Scalar normalSurvival(Scalar x) {
  return 0.5 * std::erfc(x / std::numbers::sqrt2);
}

void continuousMixtureQuantiles() {
  for (const Scalar scale : {0.25, 1.0, 4.0}) {
    for (const Scalar location : {-2.0, 0.0, 3.0}) {
      const auto left = normal(location - (3.0 * scale), scale);
      const auto right = normal(location + (3.0 * scale), scale);
      VSS_CHECK(left && right);
      if (!left || !right) {
        continue;
      }
      for (const Scalar weight : {0.25, 0.5, 0.75}) {
        const std::array<WeightedLaw, 2> terms{
            {{.law = left.value(), .weight = weight},
             {.law = right.value(), .weight = 1.0 - weight}}};
        const auto law = mixture(terms, policy);
        VSS_CHECK(law);
        if (!law) {
          continue;
        }
        const auto cdf = [&](Scalar x) {
          const Scalar z = (x - location) / scale;
          return (weight * normalCdf(z + 3.0)) +
                 ((1.0 - weight) * normalCdf(z - 3.0));
        };
        const auto survival = [&](Scalar x) {
          const Scalar z = (x - location) / scale;
          return (weight * normalSurvival(z + 3.0)) +
                 ((1.0 - weight) * normalSurvival(z - 3.0));
        };
        for (const Scalar p : probabilities) {
          const auto q = quantile(law.value(), p, policy);
          VSS_CHECK(q);
          if (!q) {
            continue;
          }
          if (p == 0.0 || p == 1.0) {
            VSS_CHECK(std::isinf(q.value()));
            VSS_CHECK(std::signbit(q.value()) == (p == 0.0));
            continue;
          }
          Scalar lo = location - (12.0 * scale);
          Scalar hi = location + (12.0 * scale);
          for (Index i = 0U; i < 160U; ++i) {
            const Scalar mid = std::midpoint(lo, hi);
            if (cdf(mid) < p) {
              lo = mid;
            } else {
              hi = mid;
            }
          }
          const Scalar reference = std::midpoint(lo, hi);
          const Scalar tail = p <= 0.5 ? cdf(q.value()) : survival(q.value());
          const Scalar target = std::min(p, 1.0 - p);
          VSS_CHECK(std::abs(tail - target) <= 2.0e-12);
          VSS_CHECK(std::abs(q.value() - reference) <= 1.0e-7 * scale);
        }
      }
    }
  }
}

void discreteMixtureQuantiles() {
  const auto left = bernoulli(0.25);
  const auto right = bernoulli(0.75);
  VSS_CHECK(left && right);
  if (!left || !right) {
    return;
  }
  for (const Scalar weight : {0.0, 0.25, 0.5, 0.75, 1.0}) {
    const std::array<WeightedLaw, 2> terms{
        {{.law = left.value(), .weight = weight},
         {.law = right.value(), .weight = 1.0 - weight}}};
    const auto law = mixture(terms, policy);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    const Scalar atZero = (weight * 0.75) + ((1.0 - weight) * 0.25);
    for (const Scalar p :
         {0.0, 0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12, 1.0, atZero,
          std::nextafter(atZero, 1.0)}) {
      const auto q = quantile(law.value(), p, policy);
      VSS_CHECK(q);
      if (q) {
        VSS_CHECK(q.value() == (p <= atZero ? 0.0 : 1.0));
      }
    }
  }
}
} // namespace

int main() {
  continuousMixtureQuantiles();
  discreteMixtureQuantiles();
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.mixture.quantile
