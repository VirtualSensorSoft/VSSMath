#include "Test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vss/math/Core.hpp>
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

void empiricalSamplingGrid() {
  constexpr std::array<Scalar, 4> atoms{-2.0, -2.0, 1.0, 5.0};
  constexpr std::array<Scalar, 4> weights{1.0, 2.0, 3.0, 4.0};
  const auto values = ConstVectorView::create(atoms, atoms.size());
  const auto masses = ConstVectorView::create(weights, weights.size());
  VSS_CHECK(values && masses);
  if (!values || !masses) {
    return;
  }
  const auto law =
      empirical(values.value(), masses.value(),
                {.elements = 16U, .bytes = 1024U, .evaluations = 100U});
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  // SHA-256 P07-v1 empirical, canonical little-endian inputs, sample.
  constexpr std::uint64_t seed = 0xD4178EBB2B55957BULL;
  constexpr Index draws = 4096U;
  const Scalar delta = std::sqrt(std::log(2.0 * 65536.0 / 0.001) /
                                 (2.0 * static_cast<Scalar>(draws)));
  constexpr std::array<Scalar, 3> support{-2.0, 1.0, 5.0};
  constexpr std::array<Scalar, 3> probabilities{0.3, 0.3, 0.4};
  std::array<Index, 3> counts{};
  Rng rng(seed);
  Rng replay(seed);
  Rng expected(seed);
  for (Index i = 0U; i < draws; ++i) {
    const auto a = sample(law.value(), rng, policy);
    const auto b = sample(law.value(), replay, policy);
    VSS_CHECK(a && b);
    if (!a || !b) {
      return;
    }
    VSS_CHECK(std::bit_cast<std::uint64_t>(a.value()) ==
              std::bit_cast<std::uint64_t>(b.value()));
    const auto* const found = std::ranges::find(support, a.value());
    VSS_CHECK(found != support.end());
    if (found != support.end()) {
      ++counts.at(static_cast<Index>(found - support.begin()));
    }
    static_cast<void>(expected.next());
  }
  Scalar observed = 0.0;
  Scalar reference = 0.0;
  for (Index i = 0U; i < counts.size(); ++i) {
    observed += static_cast<Scalar>(counts.at(i)) / static_cast<Scalar>(draws);
    reference += probabilities.at(i);
    VSS_CHECK(std::abs(observed - reference) <= delta);
  }
  const auto next = expected.next();
  VSS_CHECK(rng.next() == next && replay.next() == next);
}
} // namespace

int main() {
  try {
    empiricalSamplingGrid();
  } catch (...) {
    return 1;
  }
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.sample
