#include "SamplingQualification.hpp"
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

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1e-13,
                                                 .rel = 1e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2e-9};
constexpr std::uint64_t rootSeed = 0x735B2D18C409A6EFULL;
constexpr Scalar delta = 0.008444020861;
constexpr Scalar referenceError = 1e-8;
constexpr Index bins = 16U;

Scalar gaussianCdf(Scalar x) {
  return 0.5 * std::erfc(-x / std::numbers::sqrt2);
}

Scalar referenceCdf(Scalar x, Index cell) {
  if (cell == 400U) {
    return (0.3 * gaussianCdf((x + 3.0) / 0.5)) + (0.7 * gaussianCdf(x - 3.0));
  }
  if (cell == 401U) {
    return (0.65 * gaussianCdf(x)) + (0.35 * gaussianCdf(x - 1.0));
  }
  // Sum of independent Uniform(0,1) and Uniform(0,2).
  auto squarePositive = [](Scalar v) {
    const Scalar positive = std::max(0.0, v);
    return positive * positive;
  };
  return (squarePositive(x) - squarePositive(x - 1.0) -
          squarePositive(x - 2.0) + squarePositive(x - 3.0)) /
         4.0;
}

struct CompositeStreamReference {
  std::uint64_t seed;
  std::array<Scalar, 4> prefix;
  std::uint64_t next;
};
#include "ContinuousCompositeStreamReferences.inc"

void qualifyCanonicalStream(Index cell, const Distribution& law,
                            const std::array<Scalar, 15>& boundaries) {
  const auto& reference = compositeStreams.at(cell - 400U);
  Rng rng(reference.seed);
  Rng replay(reference.seed);
  std::array<Index, bins> counts{};
  const Index draws = sampling_qualification::full() ? 4096U : 64U;
  for (Index i = 0U; i < draws; ++i) {
    const auto value = sample(law, rng, policy);
    const auto repeated = sample(law, replay, policy);
    VSS_CHECK(value && repeated);
    if (!value || !repeated) {
      return;
    }
    const Scalar x = value.value();
    VSS_CHECK(std::isfinite(x) &&
              std::bit_cast<std::uint64_t>(x) ==
                  std::bit_cast<std::uint64_t>(repeated.value()));
    if (!std::isfinite(x)) {
      return;
    }
    if (i < reference.prefix.size()) {
      VSS_CHECK(std::abs(x - reference.prefix.at(i)) <=
                2e-9 * (1.0 + std::abs(reference.prefix.at(i))));
    }
    Index bin = 0U;
    while (bin < boundaries.size() && boundaries.at(bin) < x) {
      ++bin;
    }
    ++counts.at(bin);
  }
  const auto next = rng.next();
  VSS_CHECK(replay.next() == next);
  if (sampling_qualification::full()) {
    VSS_CHECK(next == reference.next);
    // DKW union bound across at most 256 cells, familywise alpha 0.001.
    const Scalar tolerance =
        std::sqrt(std::log(512.0 / 0.001) / (2.0 * static_cast<Scalar>(draws)));
    Index cumulative = 0U;
    for (Index i = 0U; i < boundaries.size(); ++i) {
      cumulative += counts.at(i);
      const Scalar observed =
          static_cast<Scalar>(cumulative) / static_cast<Scalar>(draws);
      const Scalar expected = static_cast<Scalar>(i + 1U) / 16.0;
      VSS_CHECK(std::abs(observed - expected) <= tolerance + referenceError);
    }
  }
}

void qualify(Index cell) {
  const auto left = [cell]() {
    if (cell == 400U) {
      return normal(-3.0, 0.5);
    }
    if (cell == 401U) {
      return normal(0.0, 1.0);
    }
    return uniform(0.0, 1.0);
  }();
  const auto right = [cell]() {
    if (cell == 400U) {
      return normal(3.0, 1.0);
    }
    if (cell == 401U) {
      return bernoulli(0.35);
    }
    return uniform(0.0, 2.0);
  }();
  VSS_CHECK(left && right);
  if (!left || !right) {
    return;
  }
  const std::array<WeightedLaw, 2> mixtureTerms{
      {{.law = left.value(), .weight = 0.3},
       {.law = right.value(), .weight = 0.7}}};
  const std::array<Distribution, 2> sumTerms{left.value(), right.value()};
  const auto law = cell == 400U ? mixture(mixtureTerms, policy)
                                : finiteConvolution(sumTerms, policy);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  std::array<Scalar, bins - 1U> boundaries{};
  for (Index i = 0; i < boundaries.size(); ++i) {
    const Scalar p = static_cast<Scalar>(i + 1U) / static_cast<Scalar>(bins);
    Scalar low = -40.0;
    Scalar high = 40.0;
    for (Index iteration = 0; iteration < 100U; ++iteration) {
      const Scalar mid = (low + high) / 2.0;
      if (referenceCdf(mid, cell) < p) {
        low = mid;
      } else {
        high = mid;
      }
    }
    boundaries.at(i) = (low + high) / 2.0;
    VSS_CHECK(std::abs(referenceCdf(boundaries.at(i), cell) - p) < 1e-14);
  }
  qualifyCanonicalStream(cell, law.value(), boundaries);
  Rng rng(rootSeed + cell);
  Rng replay = rng;
  Rng expected = rng;
  std::array<Index, bins> counts{};
  const Index draws = sampling_qualification::settings().draws;
  for (Index i = 0; i < draws; ++i) {
    const auto value = sample(law.value(), rng, policy);
    const auto repeated = sample(law.value(), replay, policy);
    VSS_CHECK(value && repeated);
    if (!value || !repeated) {
      return;
    }
    VSS_CHECK(std::bit_cast<std::uint64_t>(value.value()) ==
              std::bit_cast<std::uint64_t>(repeated.value()));
    VSS_CHECK(std::isfinite(value.value()));
    if (!std::isfinite(value.value())) {
      return;
    }
    Index bin = 0U;
    while (bin < boundaries.size() && value.value() > boundaries.at(bin)) {
      ++bin;
    }
    ++counts.at(bin);
    static_cast<void>(expected.next());
    if (cell != 400U) {
      static_cast<void>(expected.next());
    }
  }
  if (sampling_qualification::full()) {
    for (Index i = 0; i < bins; ++i) {
      const Scalar lo =
          i == 0U ? 0.0 : referenceCdf(boundaries.at(i - 1U), cell);
      const Scalar hi =
          i + 1U == bins ? 1.0 : referenceCdf(boundaries.at(i), cell);
      const Scalar observed =
          static_cast<Scalar>(counts.at(i)) / static_cast<Scalar>(draws);
      VSS_CHECK(std::abs(observed - (hi - lo)) <= delta + referenceError);
    }
    VSS_CHECK(1.0 - std::exp(-2.0 * static_cast<Scalar>(draws) *
                             std::pow(0.02 - delta - referenceError, 2)) >=
              0.99);
  }
  const auto next = expected.next();
  VSS_CHECK(rng.next() == next && replay.next() == next);
}
} // namespace

int main(int argc, char** argv) {
  if (!sampling_qualification::settings(argc, argv).valid) {
    return 1;
  }
  const auto selected = sampling_qualification::settings().selected;
  if (selected < 400U || selected > 402U) {
    return 1;
  }
  try {
    qualify(selected);
  } catch (...) {
    VSS_CHECK(false);
  }
}
