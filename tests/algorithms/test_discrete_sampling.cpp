#include "SamplingQualification.hpp"
#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vss/math/Core.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr Index bins = 16U;
constexpr Index maxExperiments = 4096U;
constexpr Scalar delta = 0.008444020861;
constexpr Scalar referenceError = 1.0e-8;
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
constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};

// Independent xoshiro reference words after the full qualification screen.
constexpr std::array<std::uint64_t, 24> fullScreenNext{
    0xE746514E081CBAC9ULL, 0x32E4AD37CF1A12C4ULL, 0x287FBDBB4491EAB0ULL,
    0x5F240EBFEB768D47ULL, 0x762532E5E3618D63ULL, 0x8296D50660BC4A9DULL,
    0x45929186922F37E0ULL, 0xDFAAE316DBC1872EULL, 0x15A5E1ACBFA927CAULL,
    0x3E92B6CA9276230BULL, 0x7D1BAEED528F2709ULL, 0x4AA89A2C5F0087E2ULL,
    0x6B34665C1B415888ULL, 0x743888AAC2181D12ULL, 0x573107999C17EFD8ULL,
    0x931E61A55C3907C2ULL, 0x6C7045371F551A10ULL, 0x13CE349E64D482CEULL,
    0x7B7BA52CC01B1917ULL, 0x43FDB860DF95470DULL, 0xBC132CF90FF84BE6ULL,
    0xA9C2BF40DF657275ULL, 0x574A37185D203810ULL, 0x89D5F7D672860B17ULL};

void qualifyBinomial(std::uint64_t n, Scalar p, Index experiment,
                     bool bernoulliLaw = false) {
  if (!sampling_qualification::includes(experiment)) {
    return;
  }
  VSS_CHECK(experiment < maxExperiments);
  if (experiment >= maxExperiments) {
    return;
  }
  const auto law = bernoulliLaw ? bernoulli(p) : binomial(n, p);
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  std::array<long double, 65> mass{};
  if (p == 1.0) {
    mass.at(static_cast<std::size_t>(n)) = 1.0L;
  } else {
    mass.at(0U) = std::pow(1.0L - p, static_cast<int>(n));
    for (std::uint64_t k = 0U; k < n; ++k) {
      mass.at(static_cast<std::size_t>(k + 1U)) =
          mass.at(static_cast<std::size_t>(k)) * (n - k) / (k + 1U) * p /
          (1.0L - p);
    }
  }
  // Small supports use atoms. Larger supports use independent reference
  // quantiles, coalescing repeated boundaries and padding empty bins.
  std::array<std::size_t, bins - 1U> boundaries{};
  std::size_t boundaryCount = 0U;
  if (n + 1U <= bins) {
    for (std::size_t k = 0U; k < n; ++k) {
      boundaries.at(boundaryCount++) = k;
    }
  } else {
    for (std::size_t j = 1U; j < bins; ++j) {
      long double cumulative = 0.0L;
      std::size_t k = 0U;
      for (; k < n; ++k) {
        cumulative += mass.at(k);
        if (cumulative >= static_cast<long double>(j) / bins) {
          break;
        }
      }
      if (k < n &&
          (boundaryCount == 0U || boundaries.at(boundaryCount - 1U) != k)) {
        boundaries.at(boundaryCount++) = k;
      }
    }
  }
  const auto activeBoundaries = std::span(boundaries).first(boundaryCount);
  std::array<long double, bins> expected{};
  for (std::size_t k = 0U; k <= n; ++k) {
    std::size_t bin = 0U;
    while (bin < boundaryCount && activeBoundaries[bin] < k) {
      ++bin;
    }
    expected.at(bin) += mass.at(k);
  }
  const auto& stream = streams.at(experiment - 3U);
  Rng rng(stream.seed);
  Rng replay(stream.seed);
  Rng expectedState(stream.seed);
  std::array<Index, bins> counts{};
  for (Index i = 0U; i < sampling_qualification::settings().draws; ++i) {
    const auto value = sample(law.value(), rng, policy);
    const auto repeated = sample(law.value(), replay, policy);
    VSS_CHECK(value.hasValue() && repeated.hasValue());
    if (!value || !repeated) {
      return;
    }
    const auto x = value.value();
    if (i < stream.prefix.size()) {
      VSS_CHECK(x == static_cast<Scalar>(stream.prefix.at(i)));
    }
    VSS_CHECK(x == repeated.value() && x >= 0.0 &&
              x <= static_cast<Scalar>(n) && x == std::floor(x));
    if (x < 0.0 || x > static_cast<Scalar>(n) || x != std::floor(x)) {
      return;
    }
    std::size_t bin = 0U;
    while (bin < boundaryCount &&
           activeBoundaries[bin] < static_cast<std::size_t>(x)) {
      ++bin;
    }
    ++counts.at(bin);
    static_cast<void>(expectedState.next());
  }
  if (sampling_qualification::full()) {
    for (Index b = 0U; b < bins; ++b) {
      const auto observed =
          static_cast<Scalar>(counts.at(b)) /
          static_cast<Scalar>(sampling_qualification::settings().draws);
      VSS_CHECK(std::abs(observed - expected.at(b)) <= delta + referenceError);
    }
  }
  const auto next = expectedState.next();
  VSS_CHECK(rng.next() == next && replay.next() == next);
  if (sampling_qualification::full()) {
    VSS_CHECK(next == fullScreenNext.at(experiment - 3U));
  }
}
void qualifyDiscrete() {
  Index experiment = 3U;
  for (const std::uint64_t n : {0ULL, 1ULL, 2ULL, 16ULL, 64ULL}) {
    for (const Scalar p : {0.0, 0.25, 0.5, 1.0}) {
      qualifyBinomial(n, p, experiment++);
    }
  }
  for (const Scalar p : {0.0, 0.25, 0.5, 1.0}) {
    qualifyBinomial(1U, p, experiment++, true);
  }
  VSS_CHECK(experiment <= maxExperiments);
}

} // namespace

int main(int argc, char** argv) {
  if (!sampling_qualification::settings(argc, argv).valid) {
    return 1;
  }
  if (!((sampling_qualification::settings().selected >= 3U &&
         sampling_qualification::settings().selected <= 26U))) {
    return 1;
  }
  try {
    qualifyDiscrete();
  } catch (...) {
    VSS_CHECK(false);
  }
}
