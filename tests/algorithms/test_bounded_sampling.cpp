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
enum class Family : std::uint8_t { uniform, triangular };
struct StreamReference {
  Family family;
  Scalar a;
  Scalar b;
  Scalar c;
  std::uint64_t seed;
  std::array<Scalar, 4> prefix;
  std::array<Scalar, 15> bounds;
  std::uint64_t next;
};
#include "BoundedStreamReferences.inc"

// Independent xoshiro reference words after the full qualification screen.
constexpr std::array<std::uint64_t, 45> fullScreenNext{
    0x43D106F7432F1E71ULL, 0x5F57230085BC8F8BULL, 0xAB0A25C5D43E81A0ULL,
    0x31493E6726EC8C9AULL, 0x168B8C3DD6656FF5ULL, 0x7511CC3638C27D5CULL,
    0x046DE5365E4E79DDULL, 0x29F7624BCE1359AAULL, 0xD9AD9FCAFEA740FCULL,
    0x641BB92D74A9173AULL, 0x013069D612AE54CDULL, 0x1BFA7533E8E44080ULL,
    0xDB358FE1E3035430ULL, 0x03B90210CB753736ULL, 0x8FB3576B4D6B0EF2ULL,
    0xF653D47D8757453AULL, 0x3166DFD22BBF89C5ULL, 0x291640F56BA87FE1ULL,
    0x8F8B0294017986AAULL, 0xDDF8777A9B3B82BAULL, 0xADA6004CE1276AB0ULL,
    0xAC2CD65FE17AD502ULL, 0x84EB4DA6DD2B471AULL, 0x20F0C43C1048D825ULL,
    0xBC9D47AFC940CF07ULL, 0x6FFC2CF06572EC2BULL, 0xED6C1A7201355ECDULL,
    0x12E40C8144C5E334ULL, 0xD6F5A93DB86BC4ECULL, 0x11B7E23A9481F1F3ULL,
    0x0B06AD4504F9126CULL, 0xEC52D3C51BED613AULL, 0x8130151C0A7E20E2ULL,
    0x6E23C809EB976E43ULL, 0x1B10FCAC5BA79E67ULL, 0x531485DE45927DD2ULL,
    0x4B96D239B7D1492FULL, 0x339AA04DCD34A23AULL, 0x1F5FB6EA00F8B694ULL,
    0x99A995F30EE17FE3ULL, 0xBBF48D69D224B660ULL, 0xDDE62E319BCBEB76ULL,
    0x1801121A14BAD309ULL, 0x610A69A22DB9DABCULL, 0x69F1F47AE96D4851ULL};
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
  std::array<Scalar, bins - 1U> binBoundaries{};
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
    binBoundaries.at(j - 1U) = lower + (width * z);
  }
  const Index cell = experiment - 48U;
  const auto& stream = streams.at(cell * 4U);
  const bool isUniform = modeFraction < 0.0;
  VSS_CHECK(stream.family ==
            (isUniform ? Family::uniform : Family::triangular));
  VSS_CHECK(stream.a == lower && stream.c == lower + width);
  VSS_CHECK(stream.b ==
            (isUniform ? lower + width : lower + (width * modeFraction)));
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
    VSS_CHECK(x == repeated.value() && x >= lower && x <= lower + width);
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
