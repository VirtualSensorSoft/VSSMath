#include "SamplingQualification.hpp"
#include "Test.hpp"

#include <array>
#include <bit>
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
struct StreamReference {
  Scalar degrees;
  Scalar location;
  Scalar scale;
  std::uint64_t seed;
  std::array<Scalar, 4> prefix;
  std::uint64_t next;
};
#include "NormalStudentStreamReferences.inc"

// Independent xoshiro reference words after the full qualification screen.
constexpr std::array<std::uint64_t, 54> fullScreenNext{
    0xAD1460EE1CC50FA0ULL, 0x46D1AA76F8C07EB9ULL, 0xD246EF1F2E8E909CULL,
    0xDB08ED25CC7348EEULL, 0xEE526A27EE5198C7ULL, 0x5CD27680FD59D804ULL,
    0x09DA5CB87FA346E7ULL, 0xC8C149191A2FBE9CULL, 0x6E2CA62A7BADC695ULL,
    0x2F15821275DF2B8DULL, 0x90E6B7DBB846C206ULL, 0x9635F0B99EF67297ULL,
    0x6D8C7D75E6BB4057ULL, 0xAACB66AA53C06DD4ULL, 0x9F47CFC4E27AAC3DULL,
    0x5812378E0574FA05ULL, 0xEFCC7529AD35937FULL, 0x52967EB757CA3586ULL,
    0xA64A20B069619AB0ULL, 0xDF9AB1C981EB86CEULL, 0x622A880FB20B3DB9ULL,
    0xBB5F37FC57B708E6ULL, 0x854497FB408316AEULL, 0x87B3AA8DD3F1C03EULL,
    0xACFEF40AEC02D986ULL, 0x84B0CEC63826543FULL, 0xBF730BBE591EF66AULL,
    0xD0DBB93A008C832FULL, 0x78BC29C2182183A5ULL, 0x3BC7DC23B5DBEE7DULL,
    0x629D50ABE270EB75ULL, 0x6D71E1E12383D199ULL, 0xD48B4D43E124280AULL,
    0xFED66F91D1C2818DULL, 0x95EE43C884A6EE94ULL, 0x12F8509EC61D6DA3ULL,
    0x44425BEE548AFBB7ULL, 0xB704D14C29FF2FB1ULL, 0x1B4A140977EE5171ULL,
    0x48AAE9CEF9E20941ULL, 0x80FF56A2F13951AEULL, 0x44A906406258718DULL,
    0x35921940FD002C39ULL, 0x29B13A1130E73B79ULL, 0xEDE775B0CF161837ULL,
    0x91784A97D6A5540AULL, 0x4A3D5B6BDC915F5DULL, 0xE0897AEE8A8650C4ULL,
    0xE7006C84E79C8A5FULL, 0xA848A0590C794527ULL, 0x27283067DBE7AF62ULL,
    0xAF2BBC63CC45108CULL, 0xD108AAD773310F28ULL, 0xD99896F08BD64FEEULL};

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};

constexpr std::array<Scalar, 15> normalSixteenthQuantiles{
    -1.5341205443525463117,  -1.1503493803760081783,
    -0.88714655901887605669, -0.67448975019608174320,
    -0.48877641111466949891, (-5740096483262127.0 / 18014398509481984.0),
    -0.15731068461017069552, 0.0,
    0.15731068461017069552,  (5740096483262127.0 / 18014398509481984.0),
    0.48877641111466949891,  0.67448975019608174320,
    0.88714655901887605669,  1.1503493803760081783,
    1.5341205443525463117};

constexpr std::array<std::array<Scalar, 15>, 5> studentTSixteenthQuantiles{{
    {{-5.0273394921258481045, -2.4142135623730950488, -1.4966057626654890176,
      -1.0, -0.6681786379192989200, -0.41421356237309504880,
      -0.19891236737965800691, 0.0, 0.19891236737965800691,
      0.41421356237309504880, 0.6681786379192989200, 1.0, 1.4966057626654890176,
      2.4142135623730950488, 5.0273394921258481045}},
    {{-2.5560386016907751961, -1.6035674514745463081, -1.1322770341445957506,
      -0.81649658092772603273, -0.57207755354735538927, -0.36514837167011074230,
      -0.17817416127494958979, 0.0, 0.17817416127494958979,
      0.36514837167011074230, 0.57207755354735538927, 0.81649658092772603273,
      1.1322770341445957506, 1.6035674514745463081, 2.5560386016907751961}},
    {{-2.1130867292364239433, -1.4226252814618093187, -1.0394735612700100436,
      -0.76489232840434528066, -0.54279657233609649331, -0.34921808874173845215,
      -0.17114803723465060491, 0.0, 0.17114803723465060491,
      0.34921808874173845215, 0.54279657233609649331, 0.76489232840434528066,
      1.0394735612700100436, 1.4226252814618093187, 2.1130867292364239433}},
    {{-1.9356548620254178089, -1.3443975555090914243, -0.99744335883620118774,
      -0.74069708411268263298, -0.52868419672100766437, -0.34137558853884633659,
      -0.16764100069663705302, 0.0, 0.16764100069663705302,
      0.34137558853884633659, 0.52868419672100766437, 0.74069708411268263298,
      0.99744335883620118774, 1.3443975555090914243, 1.9356548620254178089}},
    {{-1.5782321882106298297, -1.1730648709194748623, -0.90055074846823851725,
      -0.68275569332129255301, -0.49386236955728855856, -0.32158112926225641013,
      -0.15866001377924148515, 0.0, 0.15866001377924148515,
      0.32158112926225641013, 0.49386236955728855856, 0.68275569332129255301,
      0.90055074846823851725, 1.1730648709194748623, 1.5782321882106298297}},
}};

void qualify(const Result<Distribution>& law, Scalar location, Scalar scale,
             Index nuIndex, Index experiment) {
  if (!sampling_qualification::includes(experiment)) {
    return;
  }
  VSS_CHECK(law.hasValue() && experiment < maxExperiments);
  if (!law || experiment >= maxExperiments) {
    return;
  }
  std::array<Scalar, bins - 1U> binBoundaries{};
  for (std::size_t j = 1U; j < bins; ++j) {
    const Scalar z =
        nuIndex == 0U ? normalSixteenthQuantiles.at(j - 1U)
                      : studentTSixteenthQuantiles.at(nuIndex - 1U).at(j - 1U);
    binBoundaries.at(j - 1U) = location + (scale * z);
  }
  const Index cell = nuIndex * 9U + ((experiment - 161U) / 6U);
  const auto& stream = streams.at(cell * 4U);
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
    const bool sameBits = std::bit_cast<std::uint64_t>(x) ==
                          std::bit_cast<std::uint64_t>(repeated.value());
    VSS_CHECK(sameBits && std::isfinite(x));
    if (!std::isfinite(x)) {
      return;
    }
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
    const auto draws =
        static_cast<Scalar>(sampling_qualification::settings().draws);
    const Scalar power =
        1.0 -
        std::exp(-2.0 * draws * std::pow(0.02 - delta - referenceError, 2));
    VSS_CHECK(power >= 0.99);
  }
  const auto next = expectedState.next();
  VSS_CHECK(rng.next() == next && replay.next() == next);
  if (sampling_qualification::full()) {
    VSS_CHECK(next == fullScreenNext.at(cell));
  }
}
void qualifyNormalStudent(Index cell) {
  constexpr std::array<Scalar, 5> degrees{1.0, 2.0, 3.0, 4.0, 30.0};
  constexpr std::array<Scalar, 3> locations{-2.0, 0.0, 3.0};
  constexpr std::array<Scalar, 3> scales{0.25, 1.0, 4.0};
  VSS_CHECK(cell < locations.size() * scales.size());
  if (cell >= locations.size() * scales.size()) {
    return;
  }
  const Scalar location = locations.at(cell / scales.size());
  const Scalar scale = scales.at(cell % scales.size());
  Index experiment = 161U + (cell * 6U);
  qualify(normal(location, scale), location, scale, 0U, experiment++);
  for (Index i = 0U; i < degrees.size(); ++i) {
    qualify(studentT(degrees.at(i), location, scale), location, scale, i + 1U,
            experiment++);
  }
  VSS_CHECK(experiment <= maxExperiments);
}
} // namespace
int main(int argc, char** argv) {
  if (!sampling_qualification::settings(argc, argv).valid) {
    return 1;
  }
  if (!((sampling_qualification::settings().selected >= 161U &&
         sampling_qualification::settings().selected <= 214U))) {
    return 1;
  }
  try {
    for (Index cell = 0U; cell < 9U; ++cell) {
      qualifyNormalStudent(cell);
    }
  } catch (...) {
    VSS_CHECK(false);
  }
}
