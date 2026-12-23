#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/VectorView.hpp>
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

// These fixed seeds and prefixes are representative deterministic fixtures.
// Reference uniforms use SplitMix64/xoshiro256** and the midpoint conversion.
// The prefixes follow the elementary inverse CDFs or independent uniform sum.
void checkStream(const Result<Distribution>& law, std::uint64_t seed,
                 const std::array<Scalar, 4>& prefix, std::uint64_t next) {
  VSS_CHECK(law);
  Rng first(seed);
  Rng replay(seed);
  for (const Scalar reference : prefix) {
    const auto a = sample(law.value(), first, policy);
    const auto b = sample(law.value(), replay, policy);
    VSS_CHECK(a && b);
    VSS_CHECK(a.value() == b.value());
    VSS_CHECK(std::abs(a.value() - reference) <=
              2e-9 * (1.0 + std::abs(reference)));
  }
  VSS_CHECK(first.next() == next && replay.next() == next);
}

void checkComposites() {
  const auto left = uniform(0.0, 1.0);
  const auto right = uniform(0.0, 2.0);
  const auto coinA = bernoulli(0.25);
  const auto coinB = bernoulli(0.75);
  VSS_CHECK(left && right && coinA && coinB);
  const std::array<WeightedLaw, 2> continuousMix{
      {{.law = left.value(), .weight = 0.5},
       {.law = right.value(), .weight = 0.5}}};
  // F(x)=3x/4 on [0,1] and 1/2+x/4 on [1,2].
  checkStream(mixture(continuousMix, policy), 42U,
              {0.1118172947465097, 0.5053070008835582, 0.9067245480375191,
               1.6987717813015508},
              0xFDE6DC7FE2EC5E64ULL);
  const std::array<WeightedLaw, 2> discreteMix{
      {{.law = coinA.value(), .weight = 0.25},
       {.law = coinB.value(), .weight = 0.75}}};
  // The mixture has mass 3/8 at zero and 5/8 at one.
  checkStream(mixture(discreteMix, policy), 43U, {1, 1, 1, 0},
              0x29B1CEB55529F038ULL);
  const std::array<Distribution, 2> continuousSum{left.value(), right.value()};
  // Each continuous summand consumes one uniform word.
  checkStream(finiteConvolution(continuousSum, policy), 44U,
              {2.184085913948292, 1.5028787983511194, 1.4774966065548685,
               1.647491325094479},
              0x366FD33C76B65631ULL);
  const std::array<Distribution, 2> discreteSum{coinA.value(), coinB.value()};
  // The coalesced sum has masses 3/16, 10/16, 3/16.
  checkStream(finiteConvolution(discreteSum, policy), 45U, {0, 0, 1, 1},
              0x61A70F7A42A30A01ULL);
  const std::array<Scalar, 4> atoms{-2, -2, 1, 5};
  const std::array<Scalar, 4> weights{1, 2, 3, 4};
  const auto values = ConstVectorView::create(atoms, atoms.size());
  const auto masses = ConstVectorView::create(weights, weights.size());
  VSS_CHECK(values && masses);
  // Duplicate atoms coalesce to masses 3/10, 3/10, 4/10.
  checkStream(empirical(values.value(), masses.value(),
                        {.elements = 16U, .bytes = 1024U, .evaluations = 100U}),
              46U, {5, 5, -2, 5}, 0xA60B3CDC00A33A41ULL);
}
} // namespace

int main() {
  try {
    checkComposites();
  } catch (...) {
    VSS_CHECK(false);
  }
}
