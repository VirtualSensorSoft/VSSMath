#include "SamplingQualification.hpp"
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

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1e-13,
                                                 .rel = 1e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2e-9};
constexpr std::uint64_t rootSeed = 0x735B2D18C409A6EFULL;
// P08: 65536 marginal bins, N=131072; reference error <= 1e-8.
constexpr Scalar delta = 0.008444020861;
constexpr Scalar referenceError = 1e-8;

struct EmpiricalStreamReference {
  std::uint64_t seed;
  std::array<Index, 4> prefix;
  std::uint64_t next;
};
#include "EmpiricalScalarStreamReferences.inc"

void qualifyCanonicalStream(Index cell, const Distribution& law,
                            const std::array<Scalar, 3>& support) {
  const auto& reference = empiricalStreams.at(cell);
  Rng rng(reference.seed);
  Rng replay(reference.seed);
  std::array<Index, 3> counts{};
  const Index draws = sampling_qualification::full() ? 4096U : 64U;
  for (Index i = 0U; i < draws; ++i) {
    const auto value = sample(law, rng, policy);
    const auto repeated = sample(law, replay, policy);
    VSS_CHECK(value && repeated);
    if (!value || !repeated) {
      return;
    }
    VSS_CHECK(std::bit_cast<std::uint64_t>(value.value()) ==
              std::bit_cast<std::uint64_t>(repeated.value()));
    const auto* const found = std::ranges::find(support, value.value());
    VSS_CHECK(found != support.end());
    if (found == support.end()) {
      return;
    }
    const auto index = static_cast<Index>(found - support.begin());
    ++counts.at(index);
    if (i < reference.prefix.size()) {
      VSS_CHECK(index == reference.prefix.at(i));
    }
  }
  const auto next = rng.next();
  VSS_CHECK(replay.next() == next);
  if (sampling_qualification::full()) {
    VSS_CHECK(next == reference.next);
    // DKW union bound across at most 256 cells, familywise alpha 0.001.
    const Scalar tolerance =
        std::sqrt(std::log(512.0 / 0.001) / (2.0 * static_cast<Scalar>(draws)));
    Index cumulative = 0U;
    for (Index i = 0U; i < 2U; ++i) {
      cumulative += counts.at(i);
      const Scalar observed =
          static_cast<Scalar>(cumulative) / static_cast<Scalar>(draws);
      const Scalar expected = i == 0U ? 0.3 : 0.6;
      VSS_CHECK(std::abs(observed - expected) <= tolerance + referenceError);
    }
  }
}

void qualify(Index cell) {
  constexpr std::array<Scalar, 3> scales{0.25, 1.0, 4.0};
  constexpr std::array<Scalar, 3> offsets{-2.0, 0.0, 1e12};
  constexpr std::array<Scalar, 4> weights{1.0, 2.0, 3.0, 4.0};
  const Scalar scale = scales.at(cell / 3U);
  const Scalar offset = offsets.at(cell % 3U);
  const std::array<Scalar, 4> atoms{offset - (2 * scale), offset - (2 * scale),
                                    offset + scale, offset + (5 * scale)};
  const std::array<Scalar, 3> support{atoms.at(0), atoms.at(2), atoms.at(3)};
  constexpr std::array<Scalar, 3> mass{0.3, 0.3, 0.4};
  const auto x = ConstVectorView::create(atoms, atoms.size());
  const auto w = ConstVectorView::create(weights, weights.size());
  VSS_CHECK(x && w);
  if (!x || !w) {
    return;
  }
  const auto law =
      empirical(x.value(), w.value(),
                {.elements = 16U, .bytes = 1024U, .evaluations = 100U});
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  qualifyCanonicalStream(cell, law.value(), support);
  Rng rng(rootSeed + 300U + cell);
  Rng replay = rng;
  Rng expected = rng;
  std::array<Index, 16> counts{};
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
    const auto* const found = std::ranges::find(support, value.value());
    VSS_CHECK(found != support.end());
    if (found != support.end()) {
      ++counts.at(static_cast<Index>(found - support.begin()));
    }
    static_cast<void>(expected.next());
  }
  if (sampling_qualification::full()) {
    for (Index i = 0; i < counts.size(); ++i) {
      const Scalar reference = i < mass.size() ? mass.at(i) : 0.0;
      const Scalar observed =
          static_cast<Scalar>(counts.at(i)) / static_cast<Scalar>(draws);
      VSS_CHECK(std::abs(observed - reference) <= delta + referenceError);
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
  if (selected < 300U || selected > 308U) {
    return 1;
  }
  try {
    qualify(selected - 300U);
  } catch (...) {
    VSS_CHECK(false);
  }
}
