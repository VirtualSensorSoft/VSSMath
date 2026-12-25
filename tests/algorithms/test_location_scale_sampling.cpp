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
enum class Family : std::uint8_t { laplace, logistic };
struct StreamReference {
  Family family;
  Scalar a;
  Scalar b;
  std::uint64_t seed;
  std::array<Scalar, 4> prefix;
  std::array<Scalar, 15> bounds;
  std::uint64_t next;
};
#include "LocationScaleStreamReferences.inc"

// Independent xoshiro reference words after the full qualification screen.
constexpr std::array<std::uint64_t, 12> fullScreenNext{
    0x6AEDB8F4B8A259B6ULL, 0x47CA92EDF4EB77BAULL, 0x7EC80E6BC7C6F445ULL,
    0xDA6BE73520F8053CULL, 0x5698CCC52ACFB0F5ULL, 0x8F0AEF1107C205D9ULL,
    0x3FDE2A95FDBD5BA0ULL, 0x849E9A6A970FA1ABULL, 0x6A454A04691C701CULL,
    0x7FE382F09B1F3096ULL, 0x91192E00CA6A2359ULL, 0xC0C30252F6646F33ULL};
constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};

void qualify(const Result<Distribution>& law, Scalar location, Scalar scale,
             bool logisticLaw, Index experiment) {
  if (!sampling_qualification::includes(experiment)) {
    return;
  }
  VSS_CHECK(law.hasValue() && experiment < maxExperiments);
  if (!law || experiment >= maxExperiments) {
    return;
  }
  std::array<Scalar, bins - 1U> binBoundaries{};
  for (std::size_t j = 1U; j < bins; ++j) {
    const Scalar p = static_cast<Scalar>(j) / bins;
    Scalar z = std::log(p / (1.0 - p));
    if (!logisticLaw) {
      if (p < 0.5) {
        z = std::log(2.0 * p);
      } else {
        z = -std::log(2.0 * (1.0 - p));
      }
    }
    binBoundaries.at(j - 1U) = location + (scale * z);
  }
  const Index cell = experiment - 93U;
  const auto& stream = streams.at(cell * 4U);
  VSS_CHECK(stream.family ==
            (logisticLaw ? Family::logistic : Family::laplace));
  VSS_CHECK(stream.a == location && stream.b == scale);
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
    const Scalar x = value.value();
    if (i < stream.prefix.size()) {
      const auto expected = stream.prefix.at(i);
      VSS_CHECK(std::abs(x - expected) <= 2e-9 * (1.0 + std::abs(expected)));
    }
    VSS_CHECK(x == repeated.value() && std::isfinite(x));
    std::size_t bin = 0U;
    while (bin < binBoundaries.size() && binBoundaries.at(bin) < x) {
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
  if (sampling_qualification::full()) {
    VSS_CHECK(next == fullScreenNext.at(cell));
  }
}
void qualifyLocationScale() {
  Index experiment = 93U;
  for (const Scalar location : {-2.0, 0.0, 3.0}) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      qualify(laplace(location, scale), location, scale, false, experiment++);
    }
  }
  for (const Scalar scale : {0.25, 1.0, 4.0}) {
    qualify(logistic(0.0, scale), 0.0, scale, true, experiment++);
  }
  VSS_CHECK(experiment <= maxExperiments);
}
} // namespace
int main(int argc, char** argv) {
  if (!sampling_qualification::settings(argc, argv).valid) {
    return 1;
  }
  if (!((sampling_qualification::settings().selected >= 93U &&
         sampling_qualification::settings().selected <= 104U))) {
    return 1;
  }
  try {
    qualifyLocationScale();
  } catch (...) {
    VSS_CHECK(false);
  }
}
