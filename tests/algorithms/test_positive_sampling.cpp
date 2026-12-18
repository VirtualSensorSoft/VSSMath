#include "SamplingQualification.hpp"
#include "Test.hpp"

#include <array>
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
constexpr std::uint64_t rootSeed = 0x735B2D18C409A6EFULL;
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
  Rng rng(rootSeed + experiment);
  Rng replay(rootSeed + experiment);
  Rng expectedState(rootSeed + experiment);
  std::array<Index, bins> counts{};
  for (Index i = 0U; i < sampling_qualification::settings().draws; ++i) {
    const auto value = sample(law.value(), rng, policy);
    const auto repeated = sample(law.value(), replay, policy);
    VSS_CHECK(value.hasValue() && repeated.hasValue());
    if (!value || !repeated) {
      return;
    }
    const Scalar x = value.value();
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
