#include "Test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>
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
constexpr Index draws = 4096U;
// DKW with alpha=0.001/65536, allocated before drawing.
const Scalar delta = std::sqrt(std::log(2.0 * 65536.0 / 0.001) /
                               (2.0 * static_cast<Scalar>(draws)));

Scalar normalCdf(Scalar x) { return 0.5 * std::erfc(-x / std::numbers::sqrt2); }

void continuousScreen(const Distribution& law, std::uint64_t seed,
                      bool convolution) {
  Rng rng(seed);
  Rng replay(seed);
  Rng expected(seed);
  std::array<Scalar, draws> samples{};
  for (Scalar& x : samples) {
    const auto a = sample(law, rng, policy);
    const auto b = sample(law, replay, policy);
    VSS_CHECK(a && b);
    if (!a || !b) {
      return;
    }
    VSS_CHECK(std::bit_cast<std::uint64_t>(a.value()) ==
              std::bit_cast<std::uint64_t>(b.value()));
    x = a.value();
    VSS_CHECK(std::isfinite(x));
    if (!std::isfinite(x)) {
      return;
    }
    static_cast<void>(expected.next());
    if (convolution) {
      static_cast<void>(expected.next());
    }
  }
  std::ranges::sort(samples);
  for (Index i = 0U; i < samples.size(); ++i) {
    const Scalar x = samples.at(i);
    const Scalar reference =
        convolution
            ? (0.65 * normalCdf(x)) + (0.35 * normalCdf(x - 1.0))
            : (0.3 * normalCdf((x + 3.0) / 0.5)) + (0.7 * normalCdf(x - 3.0));
    const Scalar lower = static_cast<Scalar>(i) / static_cast<Scalar>(draws);
    const Scalar upper =
        static_cast<Scalar>(i + 1U) / static_cast<Scalar>(draws);
    VSS_CHECK(reference >= upper - delta && reference <= lower + delta);
  }
  const auto next = expected.next();
  VSS_CHECK(rng.next() == next && replay.next() == next);
}

void compositeScreens() {
  const auto left = normal(-3.0, 0.5);
  const auto right = normal(3.0, 1.0);
  VSS_CHECK(left && right);
  if (left && right) {
    const std::array<WeightedLaw, 2> terms{
        {{.law = left.value(), .weight = 0.3},
         {.law = right.value(), .weight = 0.7}}};
    const auto law = mixture(terms, policy);
    VSS_CHECK(law);
    if (law) {
      continuousScreen(law.value(), 0x9BCF374F29EF0653ULL, false);
    }
  }
  const auto gaussian = normal(0.0, 1.0);
  const auto coin = bernoulli(0.35);
  VSS_CHECK(gaussian && coin);
  if (gaussian && coin) {
    const std::array<Distribution, 2> terms{gaussian.value(), coin.value()};
    const auto law = finiteConvolution(terms, policy);
    VSS_CHECK(law);
    if (law) {
      continuousScreen(law.value(), 0x504FF8B9D386A3CEULL, true);
    }
  }
}
} // namespace

int main() {
  try {
    compositeScreens();
  } catch (...) {
    return 1;
  }
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.mixture.sample
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.finite-convolution.sample
