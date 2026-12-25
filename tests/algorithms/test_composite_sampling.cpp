#include "SamplingQualification.hpp"
#include "Test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <span>
#include <vss/math/Core.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr Index bins = 16U;
constexpr Scalar delta = 0.008444020861;
constexpr Scalar referenceError = 1.0e-8;
constexpr std::uint64_t rootSeed = 0x735B2D18C409A6EFULL;
constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};

struct CompositeStreamReference {
  Index cell;
  std::uint64_t seed;
  std::array<Scalar, 4> prefix;
  std::uint64_t next;
};
#include "CompositeStreamReferences.inc"

void qualifyCanonicalStream(Index cell, const Distribution& law,
                            std::span<const Scalar> boundaries,
                            std::span<const Scalar> masses = {}) {
  const Index referenceIndex = cell < 3U ? cell : cell - 237U;
  const auto& reference = compositeStreams.at(referenceIndex);
  VSS_CHECK(reference.cell == cell);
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
    if (masses.empty()) {
      while (bin < boundaries.size() && boundaries[bin] < x) {
        ++bin;
      }
    } else {
      const auto found = std::ranges::find(boundaries, x);
      VSS_CHECK(found != boundaries.end());
      if (found == boundaries.end()) {
        return;
      }
      bin = static_cast<Index>(found - boundaries.begin());
    }
    ++counts.at(bin);
  }
  const auto next = rng.next();
  VSS_CHECK(replay.next() == next);
  if (sampling_qualification::full()) {
    VSS_CHECK(next == reference.next);
    const Scalar tolerance =
        std::sqrt(std::log(512.0 / 0.001) / (2.0 * static_cast<Scalar>(draws)));
    Index cumulative = 0U;
    Scalar expected = 0.0;
    const Index thresholds =
        masses.empty() ? boundaries.size() : masses.size() - 1U;
    for (Index i = 0U; i < thresholds; ++i) {
      cumulative += counts.at(i);
      expected = masses.empty() ? static_cast<Scalar>(i + 1U) / 16.0
                                : expected + masses[i];
      VSS_CHECK(std::abs(static_cast<Scalar>(cumulative) /
                             static_cast<Scalar>(draws) -
                         expected) <= tolerance + referenceError);
    }
  }
}

Scalar normalCdf(Scalar x) {
  return 0.5 * std::erfc(-x / std::numbers::sqrt2_v<Scalar>);
}

Scalar referenceCdf(Scalar x, bool convolution) {
  if (convolution) {
    return (0.65 * normalCdf(x)) + (0.35 * normalCdf(x - 1.0));
  }
  return (0.3 * normalCdf((x + 3.0) / 0.5)) + (0.7 * normalCdf(x - 3.0));
}

void qualify(bool convolution) {
  if (!sampling_qualification::includes(convolution ? 241U : 240U)) {
    return;
  }
  const auto left = normal(convolution ? 0.0 : -3.0, convolution ? 1.0 : 0.5);
  const auto right = convolution ? bernoulli(0.35) : normal(3.0, 1.0);
  const auto unused = normal(100.0, 1.0);
  VSS_CHECK(left && right && unused);
  if (!left || !right || !unused) {
    return;
  }
  const std::array<WeightedLaw, 3> components{
      {{.law = left.value(), .weight = 0.3},
       {.law = unused.value(), .weight = 0.0},
       {.law = right.value(), .weight = 0.7}}};
  const std::array<Distribution, 2> terms{left.value(), right.value()};
  const auto law = convolution ? finiteConvolution(terms, policy)
                               : mixture(components, policy);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  std::array<Scalar, bins - 1U> boundaries{};
  for (Index j = 0U; j < boundaries.size(); ++j) {
    const Scalar p = static_cast<Scalar>(j + 1U) / static_cast<Scalar>(bins);
    Scalar lo = -40.0;
    Scalar hi = 40.0;
    for (Index i = 0U; i < 100U; ++i) {
      const Scalar mid = (lo + hi) * 0.5;
      if (referenceCdf(mid, convolution) < p) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    boundaries.at(j) = (lo + hi) * 0.5;
    VSS_CHECK(std::abs(referenceCdf(boundaries.at(j), convolution) - p) <
              1.0e-14);
  }
  qualifyCanonicalStream(convolution ? 241U : 240U, law.value(), boundaries);
  Rng rng(rootSeed + (convolution ? 241U : 240U));
  Rng replay = rng;
  Rng expected = rng;
  std::array<Index, bins> counts{};
  for (Index i = 0U; i < sampling_qualification::settings().draws; ++i) {
    const auto a = sample(law.value(), rng, policy);
    const auto b = sample(law.value(), replay, policy);
    VSS_CHECK(a && b);
    if (!a || !b) {
      return;
    }
    const Scalar x = a.value();
    const bool sameBits = std::bit_cast<std::uint64_t>(x) ==
                          std::bit_cast<std::uint64_t>(b.value());
    VSS_CHECK(std::isfinite(x) && sameBits);
    if (!std::isfinite(x)) {
      return;
    }
    Index bin = 0U;
    while (bin < boundaries.size() && boundaries.at(bin) < x) {
      ++bin;
    }
    ++counts.at(bin);
    static_cast<void>(expected.next());
    if (convolution) {
      static_cast<void>(expected.next());
    }
  }
  if (sampling_qualification::full()) {
    for (const Index count : counts) {
      VSS_CHECK(std::abs((static_cast<Scalar>(count) /
                          static_cast<Scalar>(
                              sampling_qualification::settings().draws)) -
                         (1.0 / bins)) <= delta + referenceError);
    }
    // A bin whose probability differs by 0.02 is detected with at least
    // this Hoeffding lower bound under the alternative.
    const auto draws =
        static_cast<Scalar>(sampling_qualification::settings().draws);
    const Scalar power =
        1.0 -
        std::exp(-2.0 * draws * std::pow(0.02 - delta - referenceError, 2));
    VSS_CHECK(power >= 0.99);
  }
  const auto next = expected.next();
  VSS_CHECK(rng.next() == next && replay.next() == next);
}
// Full-size P08 qualification. The discrete bins are individual atoms;
// remaining bins are empty. These reference probabilities are computed from
// the input weights and independent Bernoulli product, never from evaluate().
template <std::size_t N>
void qualifyDiscreteComposite(const Distribution& law,
                              const std::array<Scalar, N>& atoms,
                              const std::array<Scalar, N>& probabilitiesAtAtoms,
                              std::uint64_t experimentId, Index wordsPerDraw) {
  const Index draws = sampling_qualification::settings().draws;
  constexpr Index maxExperiments = 4096U;
  static_assert(N <= bins);
  if (!sampling_qualification::includes(experimentId)) {
    return;
  }
  VSS_CHECK(experimentId < maxExperiments);
  if (experimentId >= maxExperiments) {
    return;
  }
  qualifyCanonicalStream(experimentId, law, atoms, probabilitiesAtAtoms);
  Rng rng(rootSeed + experimentId);
  Rng replay(rootSeed + experimentId);
  Rng expectedState(rootSeed + experimentId);
  std::array<Index, bins> counts{};
  for (Index index = 0U; index < draws; ++index) {
    const auto value = sample(law, rng, policy);
    const auto repeated = sample(law, replay, policy);
    VSS_CHECK(value.hasValue() && repeated.hasValue());
    if (!value || !repeated) {
      return;
    }
    VSS_CHECK(std::bit_cast<std::uint64_t>(value.value()) ==
              std::bit_cast<std::uint64_t>(repeated.value()));
    const auto found = std::find(atoms.begin(), atoms.end(), value.value());
    VSS_CHECK(found != atoms.end());
    if (found != atoms.end()) {
      ++counts.at(static_cast<std::size_t>(found - atoms.begin()));
    }
    for (Index word = 0U; word < wordsPerDraw; ++word) {
      static_cast<void>(expectedState.next());
    }
  }
  for (Index bin = 0U; bin < bins; ++bin) {
    const Scalar reference = bin < N ? probabilitiesAtAtoms.at(bin) : 0.0;
    const Scalar observed =
        static_cast<Scalar>(counts.at(bin)) / static_cast<Scalar>(draws);
    if (sampling_qualification::full()) {
      VSS_CHECK(std::abs(observed - reference) <= delta + referenceError);
    }
  }
  const auto next = expectedState.next();
  VSS_CHECK(rng.next() == next && replay.next() == next);
  // The power guarantee applies only to the full qualification experiment.
  if (sampling_qualification::full()) {
    VSS_CHECK(1.0 - std::exp((-2.0 * static_cast<Scalar>(draws)) *
                             std::pow(0.02 - delta - referenceError, 2)) >=
              0.99);
  }
}

void compositeP08Qualification() {
  const auto first = bernoulli(0.25);
  const auto second = bernoulli(0.75);
  VSS_CHECK(first.hasValue() && second.hasValue());
  if (first && second) {
    const std::array<WeightedLaw, 2> terms{
        {{.law = first.value(), .weight = 0.25},
         {.law = second.value(), .weight = 0.75}}};
    const auto mixed = mixture(terms, policy);
    VSS_CHECK(mixed.hasValue());
    if (mixed) {
      constexpr Scalar massZero = (0.25 * 0.75) + (0.75 * 0.25);
      qualifyDiscreteComposite(mixed.value(), std::array<Scalar, 2>{0, 1},
                               std::array<Scalar, 2>{massZero, 1 - massZero},
                               0U, 1U);
    }
    const std::array<Distribution, 2> laws{first.value(), second.value()};
    const auto sum = finiteConvolution(laws, policy);
    VSS_CHECK(sum.hasValue());
    if (sum) {
      qualifyDiscreteComposite(
          sum.value(), std::array<Scalar, 3>{0, 1, 2},
          std::array<Scalar, 3>{0.75 * 0.25, (0.75 * 0.75) + (0.25 * 0.25),
                                0.25 * 0.75},
          1U, 1U);
    }
  }
  const std::array<Scalar, 4> atoms{-2, -2, 1, 5};
  const std::array<Scalar, 4> weights{1, 2, 3, 4};
  const auto values = ConstVectorView::create(atoms, atoms.size());
  const auto masses = ConstVectorView::create(weights, weights.size());
  VSS_CHECK(values.hasValue() && masses.hasValue());
  if (values && masses) {
    const auto law =
        empirical(values.value(), masses.value(),
                  {.elements = 16U, .bytes = 1024U, .evaluations = 100U});
    VSS_CHECK(law.hasValue());
    if (law) {
      qualifyDiscreteComposite(
          law.value(), std::array<Scalar, 3>{-2, 1, 5},
          std::array<Scalar, 3>{3.0 / 10, 3.0 / 10, 4.0 / 10}, 2U, 1U);
    }
  }
}

} // namespace

int main(int argc, char** argv) {
  if (!sampling_qualification::settings(argc, argv).valid) {
    return 1;
  }
  const auto selected = sampling_qualification::settings().selected;
  if (selected > 2U && (selected < 240U || selected > 241U)) {
    return 1;
  }
  try {
    if (selected <= 2U) {
      compositeP08Qualification();
    }
    qualify(false);
    qualify(true);
  } catch (...) {
    VSS_CHECK(false);
  }
}
