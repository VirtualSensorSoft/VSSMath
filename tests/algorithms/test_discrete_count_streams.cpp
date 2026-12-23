#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

enum class Family : std::uint8_t {
  binomial,
  bernoulli,
  poisson,
  negative_binomial
};

struct StreamReference {
  Family family;
  Scalar n;
  Scalar p;
  std::uint64_t seed;
  std::array<Index, 4> prefix;
  std::uint64_t next;
};

#include "DiscreteCountStreamReferences.inc"

constexpr Index draws = 4096U;
constexpr std::size_t supportLimit = 4096U;
using Mass = std::array<long double, supportLimit + 1U>;

Result<Distribution> makeLaw(const StreamReference& reference) {
  switch (reference.family) {
  case Family::binomial:
    return binomial(static_cast<std::uint64_t>(reference.n), reference.p);
  case Family::bernoulli:
    return bernoulli(reference.p);
  case Family::poisson:
    return poisson(reference.p);
  case Family::negative_binomial:
    return negativeBinomial(reference.n, reference.p);
  }
  return Result<Distribution>::failure(ErrorCode::InvalidDomain,
                                       "unknown family");
}

// Relative masses are propagated from the mode for the unbounded laws.
// The geometric tail bound certifies the truncation before normalization.
Mass referenceMass(const StreamReference& reference) {
  Mass mass{};
  const long double p = reference.p;
  const long double n = reference.n;
  if (reference.family == Family::binomial ||
      reference.family == Family::bernoulli) {
    const auto trials = static_cast<std::size_t>(n);
    if (p == 1.0L) {
      mass.at(trials) = 1.0L;
    } else {
      mass.at(0U) = std::pow(1.0L - p, n);
      for (std::size_t k = 0U; k < trials; ++k) {
        mass.at(k + 1U) = mass.at(k) * (n - k) * p / ((k + 1.0L) * (1.0L - p));
      }
    }
  } else {
    const bool poissonLaw = reference.family == Family::poisson;
    const auto mode = static_cast<std::size_t>(
        poissonLaw ? p
                   : std::max(0.0L, std::floor((n - 1.0L) * (1.0L - p) / p)));
    mass.at(mode) = 1.0L;
    for (std::size_t k = mode; k > 0U; --k) {
      const long double ratio = poissonLaw ? p : (n + k - 1.0L) * (1.0L - p);
      mass.at(k - 1U) = mass.at(k) * k / ratio;
    }
    for (std::size_t k = mode; k < supportLimit; ++k) {
      const long double ratio = poissonLaw ? p : (n + k) * (1.0L - p);
      mass.at(k + 1U) = mass.at(k) * ratio / (k + 1.0L);
    }
    const long double ratio =
        poissonLaw
            ? p / (supportLimit + 1.0L)
            : std::max(1.0L, (n + supportLimit) / (supportLimit + 1.0L)) *
                  (1.0L - p);
    VSS_CHECK(ratio < 1.0L);
    VSS_CHECK(mass.back() * ratio / (1.0L - ratio) < 1e-12L);
  }
  long double total = 0.0L;
  for (const auto value : mass) {
    total += value;
  }
  VSS_CHECK(total > 0.0L);
  for (auto& value : mass) {
    value /= total;
  }
  return mass;
}

void checkStream(const StreamReference& reference) {
  const auto law = makeLaw(reference);
  VSS_CHECK(law);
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
  const auto mass = referenceMass(reference);
  std::array<Index, supportLimit + 1U> counts{};
  Rng first(reference.seed);
  Rng replay(reference.seed);
  for (Index i = 0U; i < draws; ++i) {
    const auto x = sample(law.value(), first, policy);
    const auto y = sample(law.value(), replay, policy);
    VSS_CHECK(x && y);
    if (!x || !y) {
      return;
    }
    const Scalar value = x.value();
    VSS_CHECK(value == y.value() && std::isfinite(value));
    VSS_CHECK(value >= 0.0 && value <= supportLimit &&
              value == std::floor(value));
    if (!std::isfinite(value) || value < 0.0 || value > supportLimit) {
      return;
    }
    const auto atom = static_cast<std::size_t>(value);
    if (i < reference.prefix.size()) {
      VSS_CHECK(atom == reference.prefix.at(i));
    }
    ++counts.at(atom);
  }
  VSS_CHECK(first.next() == reference.next && replay.next() == reference.next);
  const Scalar delta = std::sqrt(std::log(2.0 * 1024.0 / 0.001) /
                                 (2.0 * static_cast<Scalar>(draws))) +
                       1e-8;
  Index cumulative = 0U;
  long double expected = 0.0L;
  for (std::size_t k = 0U; k <= supportLimit; ++k) {
    cumulative += counts.at(k);
    expected += mass.at(k);
    VSS_CHECK(std::abs((static_cast<long double>(cumulative) / draws) -
                       expected) <= delta);
  }
}
} // namespace

int main() {
  try {
    for (const auto& reference : streams) {
      checkStream(reference);
    }
  } catch (...) {
    VSS_CHECK(false);
  }
}
