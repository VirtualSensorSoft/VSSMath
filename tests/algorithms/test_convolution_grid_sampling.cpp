#include "SamplingQualification.hpp"
#include "Test.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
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
constexpr std::array<Scalar, 4> parameters{0.0, 0.25, 0.75, 1.0};

struct ConvolutionStreamReference {
  Scalar left;
  Scalar right;
  std::uint64_t seed;
  std::array<Index, 4> prefix;
  std::uint64_t next;
};
#include "BernoulliConvolutionStreamReferences.inc"

void qualifyCanonicalStream(Index cell, const Distribution& law, Scalar p,
                            Scalar q, const std::array<Scalar, 3>& mass) {
  const auto& reference = convolutionStreams.at(cell);
  VSS_CHECK(reference.left == p && reference.right == q);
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
    const Scalar x = value.value();
    VSS_CHECK(std::bit_cast<std::uint64_t>(x) ==
              std::bit_cast<std::uint64_t>(repeated.value()));
    VSS_CHECK(x == 0.0 || x == 1.0 || x == 2.0);
    if (x != 0.0 && x != 1.0 && x != 2.0) {
      return;
    }
    const auto index = static_cast<Index>(x);
    ++counts.at(index);
    if (i < reference.prefix.size()) {
      VSS_CHECK(index == reference.prefix.at(i));
    }
  }
  const auto next = rng.next();
  VSS_CHECK(replay.next() == next);
  if (sampling_qualification::full()) {
    VSS_CHECK(next == reference.next);
    const Scalar tolerance =
        std::sqrt(std::log(512.0 / 0.001) / (2.0 * static_cast<Scalar>(draws)));
    Scalar observed = 0.0;
    Scalar expected = 0.0;
    for (Index i = 0U; i < 2U; ++i) {
      observed +=
          static_cast<Scalar>(counts.at(i)) / static_cast<Scalar>(draws);
      expected += mass.at(i);
      VSS_CHECK(std::abs(observed - expected) <= tolerance + referenceError);
    }
  }
}

void qualify(Index cell) {
  const Scalar p = parameters.at(cell / 4U);
  const Scalar q = parameters.at(cell % 4U);
  const auto left = bernoulli(p);
  const auto right = bernoulli(q);
  VSS_CHECK(left && right);
  if (!left || !right) {
    return;
  }
  const std::array<Distribution, 2> terms{left.value(), right.value()};
  const auto law = finiteConvolution(terms, policy);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  const std::array<Scalar, 3> mass{(1.0 - p) * (1.0 - q),
                                   (p * (1.0 - q)) + (q * (1.0 - p)), p * q};
  qualifyCanonicalStream(cell, law.value(), p, q, mass);
  Rng rng(rootSeed + 380U + cell);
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
    VSS_CHECK(value.value() == 0.0 || value.value() == 1.0 ||
              value.value() == 2.0);
    if (value.value() != 0.0 && value.value() != 1.0 && value.value() != 2.0) {
      return;
    }
    ++counts.at(static_cast<Index>(value.value()));
    // Finite discrete convolution is coalesced into one atomic law.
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
  if (selected < 380U || selected > 395U) {
    return 1;
  }
  try {
    qualify(selected - 380U);
  } catch (...) {
    VSS_CHECK(false);
  }
}
