#include "SamplingQualification.hpp"
#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

void qualify(const Result<Distribution>& law, Scalar lower, Scalar width,
             Scalar modeFraction, Index experiment) {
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
    Scalar z = p;
    if (modeFraction >= 0.0) {
      if (p < modeFraction) {
        z = std::sqrt(p * modeFraction);
      } else {
        z = 1.0 - std::sqrt((1.0 - p) * (1.0 - modeFraction));
      }
    }
    boundaries.at(j - 1U) = lower + (width * z);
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
    VSS_CHECK(x == repeated.value() && x >= lower && x <= lower + width);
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
void qualifyBounded() {
  Index experiment = 48U;
  for (const Scalar lower : {-2.0, 0.0, 3.0}) {
    for (const Scalar width : {0.25, 1.0, 4.0}) {
      qualify(uniform(lower, lower + width), lower, width, -1.0, experiment++);
      for (const Scalar fraction : {0.0, 0.25, 0.5, 1.0}) {
        qualify(triangular(lower, lower + (width * fraction), lower + width),
                lower, width, fraction, experiment++);
      }
    }
  }
  VSS_CHECK(experiment <= maxExperiments);
}
} // namespace
int main(int argc, char** argv) {
  if (!sampling_qualification::settings(argc, argv).valid) {
    return 1;
  }
  if (!((sampling_qualification::settings().selected >= 48U &&
         sampling_qualification::settings().selected <= 92U))) {
    return 1;
  }
  try {
    qualifyBounded();
  } catch (...) {
    VSS_CHECK(false);
  }
}
