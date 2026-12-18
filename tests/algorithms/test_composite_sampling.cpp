#include "SamplingQualification.hpp"
#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <span>
#include <string_view>
#include <vss/math/Core.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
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
    VSS_CHECK(std::isfinite(x) && x == b.value());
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
  if (selected < 240U || selected > 241U) {
    return 1;
  }
  try {
    qualify(false);
    qualify(true);
  } catch (...) {
    VSS_CHECK(false);
  }
}
