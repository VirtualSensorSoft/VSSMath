#include "Test.hpp"

#include <array>
#include <cmath>
#include <optional>
#include <vss/math/Core.hpp>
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

void crossingGrid() {
  constexpr std::array<Scalar, 5> parameters{0.0, 0.25, 0.5, 0.75, 1.0};
  for (const Scalar a : parameters) {
    for (const Scalar b : parameters) {
      for (const Scalar weight : parameters) {
        const auto left = bernoulli(a);
        const auto right = bernoulli(b);
        VSS_CHECK(left && right);
        if (!left || !right) {
          continue;
        }
        const std::array<WeightedLaw, 2> terms{
            {{.law = left.value(), .weight = weight},
             {.law = right.value(), .weight = 1.0 - weight}}};
        const auto law = mixture(terms, policy);
        VSS_CHECK(law);
        if (!law) {
          continue;
        }
        const Scalar atZero =
            (weight * (1.0 - a)) + ((1.0 - weight) * (1.0 - b));
        for (const Scalar p :
             {0.0, 0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12, 1.0,
              atZero, std::nextafter(atZero, 0.0),
              std::nextafter(atZero, 1.0)}) {
          const auto q = quantile(law.value(), p, policy);
          VSS_CHECK(q);
          if (!q) {
            continue;
          }
          Scalar expected = 0.0;
          if (atZero == 0.0 || (atZero != 1.0 && p > atZero)) {
            expected = 1.0;
          }
          VSS_CHECK(q.value() == expected);
        }
      }
    }
  }
}
} // namespace

int main() { crossingGrid(); }
