#include "SamplingQualification.hpp"
#include "Test.hpp"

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
// Supplemental fixtures for positive/zero weights and well-separated
// components.
constexpr std::array<Scalar, 4> weights{0.0, 0.25, 0.75, 1.0};
constexpr std::array<Scalar, 3> locations{-2.0, 0.0, 3.0};
constexpr std::array<Scalar, 3> scales{0.25, 1.0, 4.0};
constexpr std::array<Scalar, 4> gridWeights{0.0, 0.25, 0.5, 0.75};

Scalar normalCdf(Scalar x) { return 0.5 * std::erfc(-x / std::numbers::sqrt2); }

Scalar referenceCdf(Scalar x, Scalar weight, Scalar location, Scalar scale) {
  return (weight * normalCdf(((x - location) / scale) + 3.0)) +
         ((1.0 - weight) * normalCdf(((x - location) / scale) - 3.0));
}

struct MixtureStreamReference {
  std::uint64_t seed;
  std::array<Scalar, 4> prefix;
  std::uint64_t next;
};
#include "ContinuousMixtureStreamReferences.inc"

void qualifyCanonicalStream(Index cell, const Distribution& law,
                            const std::array<Scalar, 15>& boundaries) {
  const auto& reference = mixtureStreams.at(cell - 420U);
  Rng rng(reference.seed);
  Rng replay(reference.seed);
  std::array<Index, 16> counts{};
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
  const Index index = cell >= 424U ? cell - 424U : 0U;
  const Scalar weight =
      cell < 424U ? weights.at(cell - 420U) : gridWeights.at(index % 4U);
  const Scalar location = cell < 424U ? 0.0 : locations.at(index / 12U);
  const Scalar scale = cell < 424U ? 1.0 : scales.at((index / 4U) % 3U);
  const auto left =
      cell < 424U ? normal(-8.0, 0.5) : normal(location - (3.0 * scale), scale);
  const auto right =
      cell < 424U ? normal(8.0, 1.0) : normal(location + (3.0 * scale), scale);
  const auto cdf = [&](Scalar x) {
    if (cell < 424U) {
      return (weight * normalCdf((x + 8.0) / 0.5)) +
             ((1.0 - weight) * normalCdf(x - 8.0));
    }
    return referenceCdf(x, weight, location, scale);
  };
  VSS_CHECK(left && right);
  if (!left || !right) {
    return;
  }
  const std::array<WeightedLaw, 2> terms{
      {{.law = left.value(), .weight = weight},
       {.law = right.value(), .weight = 1.0 - weight}}};
  const auto law = mixture(terms, policy);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  std::array<Scalar, 15> boundaries{};
  for (Index j = 0U; j < boundaries.size(); ++j) {
    const Scalar p = static_cast<Scalar>(j + 1U) / 16.0;
    Scalar lo = cell < 424U ? -20.0 : location - (16.0 * scale);
    Scalar hi = cell < 424U ? 20.0 : location + (16.0 * scale);
    for (Index k = 0U; k < 100U; ++k) {
      const Scalar mid = (lo + hi) / 2.0;
      if (cdf(mid) < p) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    boundaries.at(j) = (lo + hi) / 2.0;
    VSS_CHECK(std::abs(cdf(boundaries.at(j)) - p) < 1e-14);
  }
  qualifyCanonicalStream(cell, law.value(), boundaries);
  Rng rng(rootSeed + cell);
  Rng replay = rng;
  Rng expected = rng;
  std::array<Index, 16> counts{};
  const Index draws = sampling_qualification::settings().draws;
  for (Index i = 0U; i < draws; ++i) {
    const auto a = sample(law.value(), rng, policy);
    const auto b = sample(law.value(), replay, policy);
    VSS_CHECK(a && b);
    if (!a || !b) {
      return;
    }
    const Scalar x = a.value();
    VSS_CHECK(std::isfinite(x) && std::bit_cast<std::uint64_t>(x) ==
                                      std::bit_cast<std::uint64_t>(b.value()));
    if (!std::isfinite(x)) {
      return;
    }
    Index bin = 0U;
    while (bin < boundaries.size() && boundaries.at(bin) < x) {
      ++bin;
    }
    ++counts.at(bin);
    static_cast<void>(expected.next());
  }
  if (sampling_qualification::full()) {
    for (Index j = 0U; j < counts.size(); ++j) {
      const Scalar lo = j == 0U ? 0.0 : cdf(boundaries.at(j - 1U));
      const Scalar hi = j == 15U ? 1.0 : cdf(boundaries.at(j));
      const Scalar observed =
          static_cast<Scalar>(counts.at(j)) / static_cast<Scalar>(draws);
      VSS_CHECK(std::abs(observed - (hi - lo)) <= delta + referenceError);
    }
  }
  const auto next = expected.next();
  VSS_CHECK(rng.next() == next && replay.next() == next);
}
} // namespace

int main(int argc, char** argv) {
  const auto& settings = sampling_qualification::settings(argc, argv);
  if (!settings.valid || settings.selected < 420U || settings.selected > 459U) {
    return 1;
  }
  try {
    qualify(settings.selected);
  } catch (...) {
    VSS_CHECK(false);
  }
}
