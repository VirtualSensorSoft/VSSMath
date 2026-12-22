#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

enum class Family : std::uint8_t { lognormal, beta, weibull };
struct StreamReference {
  Family family;
  Scalar a;
  Scalar b;
  std::uint64_t seed;
  std::array<Scalar, 4> prefix;
  std::array<Scalar, 15> bounds;
  std::uint64_t next;
};

#include "ContinuousStreamReferences.inc"

void checkStream(const StreamReference& reference) {
  const auto law = [&]() {
    switch (reference.family) {
    case Family::lognormal:
      return lognormal(reference.a, reference.b);
    case Family::beta:
      return beta(reference.a, reference.b);
    case Family::weibull:
      return weibull(reference.a, reference.b);
    }
    return lognormal(reference.a, reference.b);
  }();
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
  const auto& bounds = reference.bounds;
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
  for (const auto& reference : streams) {
    checkStream(reference);
  }
}
