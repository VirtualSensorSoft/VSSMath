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
constexpr Scalar delta = 0.008444020861;
constexpr Scalar referenceError = 1e-8;
constexpr std::array<Scalar, 4> parameters{0.0, 0.25, 0.75, 1.0};

struct StreamReference {
  Scalar left;
  Scalar right;
  Scalar weight;
  std::uint64_t seed;
  std::array<Index, 4> prefix;
  std::uint64_t next;
};
#include "BernoulliMixtureStreamReferences.inc"

void qualify(Index cell) {
  const Scalar leftP = parameters.at(cell / 16U);
  const Scalar rightP = parameters.at((cell / 4U) % 4U);
  const Scalar weight = parameters.at(cell % 4U);
  const auto left = bernoulli(leftP);
  const auto right = bernoulli(rightP);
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
  const Scalar p = (weight * leftP) + ((1.0 - weight) * rightP);
  const auto& stream = streams.at(cell);
  VSS_CHECK(stream.left == leftP && stream.right == rightP &&
            stream.weight == weight);
  Rng rng(stream.seed);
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
    VSS_CHECK(value.value() == 0.0 || value.value() == 1.0);
    if (value.value() != 0.0 && value.value() != 1.0) {
      return;
    }
    if (i < stream.prefix.size()) {
      VSS_CHECK(value.value() == static_cast<Scalar>(stream.prefix.at(i)));
    }
    ++counts.at(value.value() == 0.0 ? 0U : 1U);
    static_cast<void>(expected.next());
  }
  if (sampling_qualification::full()) {
    for (Index i = 0; i < counts.size(); ++i) {
      Scalar reference = 0.0;
      if (i == 0U) {
        reference = 1.0 - p;
      } else if (i == 1U) {
        reference = p;
      }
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
  if (sampling_qualification::full()) {
    VSS_CHECK(next == stream.next);
  }
}
} // namespace

int main(int argc, char** argv) {
  if (!sampling_qualification::settings(argc, argv).valid) {
    return 1;
  }
  const auto selected = sampling_qualification::settings().selected;
  if (selected < 310U || selected > 373U) {
    return 1;
  }
  try {
    qualify(selected - 310U);
  } catch (...) {
    VSS_CHECK(false);
  }
}
