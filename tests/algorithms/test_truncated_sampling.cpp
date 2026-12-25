#include "SamplingQualification.hpp"
#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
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
  Scalar lo;
  Scalar hi;
  std::uint64_t seed;
  std::array<Scalar, 4> prefix;
  std::array<Scalar, 15> bounds;
  std::uint64_t next;
};
constexpr Scalar infinity = std::numeric_limits<Scalar>::infinity();
#include "TruncatedStreamReferences.inc"

// Independent xoshiro reference words after the full qualification screen.
constexpr std::array<std::uint64_t, 5> fullScreenNext{
    0x44E40734C996154FULL, 0x4FB19DE0BA065B79ULL, 0x12109CF566F564C0ULL,
    0xEB505E6A75E52060ULL, 0xE6627409E9625A34ULL};
constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};

constexpr std::array<std::array<Scalar, 15>, 5> referenceQuantiles{{
    {{-8.36903710765109499e-01, (-3123339272005399.0 / 4503599627370496.0),
      -5.63170090560666137e-01, -4.41770546686581445e-01,
      -3.26572242782649624e-01, -2.15563990886238538e-01,
      -1.07157774584512380e-01, 0.00000000000000000e+00,
      1.07157774584512519e-01, 2.15563990886238677e-01, 3.26572242782649624e-01,
      4.41770546686581445e-01, 5.63170090560666137e-01,
      (6246678544010801.0 / 9007199254740992.0), 8.36903710765109388e-01}},
    {{7.84124127331121967e-02, 1.57310684610170698e-01, 2.37202109328787686e-01,
      (5740096483262127.0 / 18014398509481984.0), 4.02250065321725137e-01,
      4.88776411114669518e-01, 5.79132162255555860e-01, 6.74489750196081705e-01,
      7.76421761147927714e-01, 8.87146559018875958e-01, 1.00999016924958207e+00,
      1.15034938037600787e+00, 1.31801089730353693e+00, 1.53412054435254630e+00,
      1.86273186742165153e+00}},
    {{8.00794143844501072e+00, 8.01642242484643752e+00, 8.02552235761155508e+00,
      8.03533962190501860e+00, 8.04599818285558399e+00, 8.05765731847128563e+00,
      8.07052647869456585e+00, 8.08488889901816954e+00, 8.10114100146431149e+00,
      8.11986224630511799e+00, 8.14194896361450660e+00, 8.16889870856489431e+00,
      8.20350938867008139e+00, 8.25203368138727100e+00,
      8.33427634233212800e+00}},
    {{-8.33427634233212800e+00, -8.25203368138727100e+00,
      -8.20350938867008139e+00, -8.16889870856489431e+00,
      -8.14194896361450660e+00, -8.11986224630511799e+00,
      -8.10114100146431149e+00, -8.08488889901816954e+00,
      -8.07052647869456585e+00, -8.05765731847128563e+00,
      -8.04599818285558399e+00, -8.03533962190501860e+00,
      -8.02552235761155508e+00, -8.01642242484643752e+00,
      -8.00794143844501072e+00}},
    {{8.00006226616074656e+00, 8.00012456335379163e+00, 8.00018689161032270e+00,
      8.00024925096158057e+00, 8.00031164143884155e+00, 8.00037406307344590e+00,
      8.00043651589676585e+00, 8.00049899994022873e+00, 8.00056151523531156e+00,
      8.00062406181352870e+00, 8.00068663970645666e+00, 8.00074924894571282e+00,
      8.00081188956295364e+00, 8.00087456158989951e+00,
      8.00093726505831171e+00}},
}};

void qualify(const Result<Distribution>& law, Index shapeIndex, Scalar scale,
             Index experiment) {
  if (!sampling_qualification::includes(experiment)) {
    return;
  }
  VSS_CHECK(law.hasValue() && experiment < maxExperiments);
  if (!law || experiment >= maxExperiments) {
    return;
  }
  std::array<Scalar, bins - 1U> binBoundaries{};
  for (std::size_t j = 0U; j < binBoundaries.size(); ++j) {
    binBoundaries.at(j) = scale * referenceQuantiles.at(shapeIndex).at(j);
  }
  const Index cell = experiment - 215U;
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
void qualifyTruncated() {
  constexpr Scalar inf = std::numeric_limits<Scalar>::infinity();
  constexpr std::array<std::array<Scalar, 2>, 5> intervals{
      {{-1, 1}, {0, inf}, {8, 9}, {-9, -8}, {8, 8.001}}};
  Index experiment = 215U;
  for (Index i = 0U; i < intervals.size(); ++i) {
    qualify(
        truncatedNormal(0.0, 1.0, intervals.at(i).at(0), intervals.at(i).at(1)),
        i, 1.0, experiment++);
  }
  VSS_CHECK(experiment <= maxExperiments);
}
} // namespace
int main(int argc, char** argv) {
  if (!sampling_qualification::settings(argc, argv).valid) {
    return 1;
  }
  if (!((sampling_qualification::settings().selected >= 215U &&
         sampling_qualification::settings().selected <= 219U))) {
    return 1;
  }
  try {
    qualifyTruncated();
  } catch (...) {
    VSS_CHECK(false);
  }
}
