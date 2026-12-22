#include "Test.hpp"

#include <array>
#include <cmath>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/VectorView.hpp>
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

void constructionGrid() {
  const auto gaussian = normal(0.0, 1.0);
  const auto coin = bernoulli(0.25);
  VSS_CHECK(gaussian && coin);
  if (!gaussian || !coin) {
    return;
  }
  for (const Scalar weight : {0.0, 0.25, 1.0, 4.0}) {
    const std::array<WeightedLaw, 2> terms{
        {{.law = gaussian.value(), .weight = 1.0},
         {.law = gaussian.value(), .weight = weight}}};
    const auto law = mixture(terms, policy);
    VSS_CHECK(law);
    if (law) {
      const auto atZero = evaluate(law.value(), 0.0, policy);
      VSS_CHECK(atZero);
      if (atZero) {
        VSS_CHECK(std::abs(atZero.value().cdf - 0.5) <= 1.0e-14);
        VSS_CHECK(std::abs(atZero.value().survival - 0.5) <= 1.0e-14);
      }
    }
  }
  const std::array<WeightedLaw, 2> incompatible{
      {{.law = gaussian.value(), .weight = 1.0},
       {.law = coin.value(), .weight = 1.0}}};
  const auto invalid = mixture(incompatible, policy);
  VSS_CHECK(!invalid && invalid.status().code() == ErrorCode::InvalidDomain);
  const std::array<WeightedLaw, 2> noMass{
      {{.law = gaussian.value(), .weight = 0.0},
       {.law = coin.value(), .weight = 0.0}}};
  const auto zero = mixture(noMass, policy);
  VSS_CHECK(!zero && zero.status().code() == ErrorCode::InvalidDomain);
  const std::array<Distribution, 2> independent{gaussian.value(), coin.value()};
  const auto sum = finiteConvolution(independent, policy);
  VSS_CHECK(sum);
  if (sum) {
    const auto atZero = evaluate(sum.value(), 0.0, policy);
    VSS_CHECK(atZero);
    if (atZero) {
      VSS_CHECK(atZero.value().cdf > 0.3 && atZero.value().cdf < 0.5);
    }
  }

  constexpr std::array<Scalar, 3> values{-1.0, -1.0, 2.0};
  constexpr std::array<Scalar, 3> weights{1.0, 2.0, 3.0};
  const auto observations = ConstVectorView::create(values, values.size());
  const auto masses = ConstVectorView::create(weights, weights.size());
  VSS_CHECK(observations && masses);
  if (observations && masses) {
    const auto law =
        empirical(observations.value(), masses.value(),
                  {.elements = 16U, .bytes = 1024U, .evaluations = 100U});
    VSS_CHECK(law);
    if (law) {
      const auto atom = evaluate(law.value(), -1.0, policy);
      VSS_CHECK(atom);
      if (atom) {
        VSS_CHECK(atom.value().density_or_mass == 0.5);
      }
    }
    const auto restricted =
        empirical(observations.value(), masses.value(),
                  {.elements = 1U, .bytes = 1024U, .evaluations = 100U});
    VSS_CHECK(!restricted &&
              restricted.status().code() == ErrorCode::ResourceLimit);
  }
}
} // namespace

int main() {
  try {
    constructionGrid();
  } catch (...) {
    return 1;
  }
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.mixture.construct
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.finite-convolution.construct
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.construct
