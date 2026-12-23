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
constexpr std::uint64_t rootSeed = 0x735B2D18C409A6EFULL;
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
  std::array<Scalar, bins - 1U> boundaries{};
  for (std::size_t j = 1U; j < bins; ++j) {
    const Scalar z =
        nuIndex == 0U ? normalSixteenthQuantiles.at(j - 1U)
                      : studentTSixteenthQuantiles.at(nuIndex - 1U).at(j - 1U);
    boundaries.at(j - 1U) = location + (scale * z);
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
    const bool sameBits = std::bit_cast<std::uint64_t>(x) ==
                          std::bit_cast<std::uint64_t>(repeated.value());
    VSS_CHECK(sameBits && std::isfinite(x));
    if (!std::isfinite(x)) {
      return;
    }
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
    const Scalar draws =
        static_cast<Scalar>(sampling_qualification::settings().draws);
    const Scalar power =
        1.0 -
        std::exp(-2.0 * draws * std::pow(0.02 - delta - referenceError, 2));
    VSS_CHECK(power >= 0.99);
  }
  const auto next = expectedState.next();
  VSS_CHECK(rng.next() == next && replay.next() == next);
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
