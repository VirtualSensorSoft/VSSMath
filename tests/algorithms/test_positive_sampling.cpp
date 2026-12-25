#include "SamplingQualification.hpp"
#include "Test.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr Index bins = 16U;
constexpr Index maxExperiments = 4096U;
constexpr Scalar delta = 0.008444020861;
constexpr Scalar referenceError = 1.0e-8;

// Domain-separated SHA-256 seeds in parameter-grid order.
constexpr std::array<std::uint64_t, 21> seeds{
    0x88D8D12E9F86D53FULL, 0x29B3369C13F1BF63ULL, 0x9447F3DFAC5328D6ULL,
    0x67A8B2D86B213143ULL, 0xDDDD42618AF33541ULL, 0x31505CD2ED314B04ULL,
    0x22FEDDADD07734D6ULL, 0x4A6E1FE7F690DB54ULL, 0xC6C5E645379E8768ULL,
    0x06BB0B67CBB75CB3ULL, 0x1C60B03053856B5FULL, 0x5A67B48229E4DC38ULL,
    0x8E14AFFD1BFEC0B2ULL, 0xE4E06C1B763330C0ULL, 0x85939EE88B9CA5FCULL,
    0xC6DE0B1B85985EF6ULL, 0xCADED6C888083E94ULL, 0x49EDC75E6E77F56AULL,
    0xFF37839E62A43CD4ULL, 0x0098E15AAA6870C2ULL, 0x6E50DF3CE915E0E8ULL};

struct ReplayFixture {
  std::array<std::uint64_t, 4> prefix;
  std::uint64_t next;
};
constexpr ReplayFixture lognormalReplay{
    .prefix = {0x3FED1B1F91922000ULL, 0x3FFAABED3A00FC00ULL,
               0x3FDE81383F560000ULL, 0x4008103B37BA6800ULL},
    .next = 0x782CB155A45F3581ULL};
constexpr ReplayFixture weibullReplay{
    .prefix = {0x3FE52764023D0800ULL, 0x3FE8FF2DE7542000ULL,
               0x3FE3A58CD7D26000ULL, 0x3FFE58819D1C9800ULL},
    .next = 0xDE3B4694EE277908ULL};

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};

void qualify(const Result<Distribution>& law, Scalar shape, Scalar scale,
             bool lognormalLaw, Index experiment) {
  if (!sampling_qualification::includes(experiment)) {
    return;
  }
  VSS_CHECK(law.hasValue() && experiment < maxExperiments);
  if (!law || experiment >= maxExperiments) {
    return;
  }
  std::array<Scalar, bins - 1U> boundaries{};
  for (std::size_t j = 1U; j < bins; ++j) {
    const Scalar p = static_cast<Scalar>(j) / bins;
    Scalar z = scale * std::pow(-std::log1p(-p), 1.0 / shape);
    if (lognormalLaw) {
      // Invert the independent standard-normal CDF on a fixed bracket.
      Scalar lo = -8.0;
      Scalar hi = 8.0;
      for (Index step = 0U; step < 64U; ++step) {
        const Scalar mid = (lo + hi) / 2.0;
        if (std::erfc(-mid / std::numbers::sqrt2) / 2.0 < p) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      z = std::exp(shape + (scale * ((lo + hi) / 2.0)));
    }
    boundaries.at(j - 1U) = z;
  }
  const auto seed = seeds.at(experiment - 105U);
  const ReplayFixture* fixture = nullptr;
  if (experiment == 109U) {
    fixture = &lognormalReplay;
  } else if (experiment == 121U) {
    fixture = &weibullReplay;
  }
  Rng rng(seed);
  Rng replay(seed);
  Rng expectedState(seed);
  std::array<Index, bins> counts{};
  for (Index i = 0U; i < sampling_qualification::settings().draws; ++i) {
    const auto value = sample(law.value(), rng, policy);
    const auto repeated = sample(law.value(), replay, policy);
    VSS_CHECK(value.hasValue() && repeated.hasValue());
    if (!value || !repeated) {
      return;
    }
    const Scalar x = value.value();
    if (fixture != nullptr && i < fixture->prefix.size()) {
      VSS_CHECK(std::bit_cast<std::uint64_t>(x) == fixture->prefix.at(i));
    }
    VSS_CHECK(x == repeated.value() && std::isfinite(x));
    std::size_t bin = 0U;
    while (bin < boundaries.size() && boundaries.at(bin) < x) {
      ++bin;
    }
    ++counts.at(bin);
    static_cast<void>(expectedState.next());
  }
  if (sampling_qualification::full()) {
    for (const Index count : counts) {
      VSS_CHECK(std::abs((static_cast<Scalar>(count) /
                          static_cast<Scalar>(
                              sampling_qualification::settings().draws)) -
                         (1.0 / bins)) <= delta + referenceError);
    }
  }
  const auto next = expectedState.next();
  VSS_CHECK(rng.next() == next && replay.next() == next);
  if (fixture != nullptr && sampling_qualification::settings().draws == 4096U) {
    VSS_CHECK(next == fixture->next);
  }
}
void qualifyPositive() {
  Index experiment = 105U;
  for (const Scalar mu : {-2.0, 0.0, 2.0}) {
    for (const Scalar sigma : {0.25, 1.0, 2.0}) {
      qualify(lognormal(mu, sigma), mu, sigma, true, experiment++);
    }
  }
  for (const Scalar shape : {0.25, 1.0, 2.0, 8.0}) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      qualify(weibull(shape, scale), shape, scale, false, experiment++);
    }
  }
  VSS_CHECK(experiment <= maxExperiments);
}
} // namespace
int main(int argc, char** argv) {
  if (!sampling_qualification::settings(argc, argv).valid) {
    return 1;
  }
  if (!((sampling_qualification::settings().selected >= 105U &&
         sampling_qualification::settings().selected <= 125U))) {
    return 1;
  }
  try {
    qualifyPositive();
  } catch (...) {
    VSS_CHECK(false);
  }
}
