#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

struct StreamReference {
  Scalar location;
  Scalar scale;
  Scalar shape;
  std::uint64_t seed;
  std::array<Scalar, 4> prefix;
  std::uint64_t next;
};

#include "SkewStreamReferences.inc"

// The sampling screen uses these standardized quantile boundaries. Verify
// them by integrating the independent skew-normal density 2 phi(z) Phi(alpha
// z).
Scalar referenceCdf(Scalar z, Scalar alpha) {
  constexpr Index panels = 4096U;
  constexpr Scalar lower = -12;
  const Scalar step = (z - lower) / static_cast<Scalar>(panels);
  const auto density = [alpha](Scalar t) {
    return std::exp(-0.5 * t * t) / std::sqrt(2 * std::numbers::pi) *
           std::erfc(-alpha * t / std::numbers::sqrt2);
  };
  Scalar sum = density(lower) + density(z);
  for (Index i = 1U; i < panels; ++i) {
    const Scalar t = lower + step * static_cast<Scalar>(i);
    sum += (i % 2U == 0U ? 2 : 4) * density(t);
  }
  return sum * step / 3;
}

void checkSamplingBoundaries() {
  constexpr std::array<Scalar, 5> shapes{-8, -1, 0, 1, 8};
  for (std::size_t shape = 0; shape < shapes.size(); ++shape) {
    for (std::size_t i = 0; i < boundaries.at(shape).size(); ++i) {
      const Scalar expected = static_cast<Scalar>(i + 1U) / 16;
      const Scalar actual =
          referenceCdf(boundaries.at(shape).at(i), shapes.at(shape));
      VSS_CHECK(std::abs(actual - expected) <= 2e-10);
    }
  }
}

void checkStream(const StreamReference& reference) {
  const auto law =
      skewNormal(reference.location, reference.scale, reference.shape);
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  constexpr ProbabilityPolicy policy{.iteration = {.abs = 1e-13,
                                                   .rel = 1e-13,
                                                   .max_iterations = 1000U,
                                                   .max_evaluations = 10000U,
                                                   .bracket = std::nullopt},
                                     .max_draws = 1U,
                                     .abs_log_error = 2e-9};
  std::size_t degreeIndex = 0U;
  constexpr std::array<Scalar, 5> shapes{-8, -1, 0, 1, 8};
  while (degreeIndex + 1U < shapes.size() &&
         shapes.at(degreeIndex) != reference.shape) {
    ++degreeIndex;
  }
  auto bounds = boundaries.at(degreeIndex);
  for (auto& bound : bounds) {
    bound = reference.location + (reference.scale * bound);
  }
  Rng first(reference.seed);
  Rng replay(reference.seed);
  std::array<Index, 16> counts{};
  for (Index i = 0; i < 4096U; ++i) {
    const auto x = sample(law.value(), first, policy);
    const auto y = sample(law.value(), replay, policy);
    VSS_CHECK(x.hasValue() && y.hasValue());
    if (!x || !y) {
      return;
    }
    VSS_CHECK(std::isfinite(x.value()) && x.value() == y.value());
    if (i < reference.prefix.size()) {
      const auto expected = reference.prefix.at(i);
      VSS_CHECK(std::abs(x.value() - expected) <=
                2e-9 * (1.0 + std::abs(expected)));
    }
    const auto bin = static_cast<std::size_t>(
        std::upper_bound(bounds.begin(), bounds.end(), x.value()) -
        bounds.begin());
    ++counts.at(bin);
  }
  VSS_CHECK(first.next() == reference.next && replay.next() == reference.next);
  const Scalar delta =
      std::sqrt(std::log(2.0 * 1024.0 / 0.001) / (2.0 * 4096.0)) + 1e-8;
  Index cumulative = 0;
  for (std::size_t i = 0; i < bounds.size(); ++i) {
    cumulative += counts.at(i);
    VSS_CHECK(std::abs((static_cast<Scalar>(cumulative) / 4096.0) -
                       (static_cast<Scalar>(i + 1U) / 16.0)) <= delta);
  }
}
} // namespace

int main() {
  checkSamplingBoundaries();
  for (const auto& reference : streams) {
    checkStream(reference);
  }
}
