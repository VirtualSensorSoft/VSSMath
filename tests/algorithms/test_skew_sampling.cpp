#include "SamplingQualification.hpp"
#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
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

constexpr std::array<std::array<Scalar, 15>, 5> referenceQuantiles{{
    {{-1.86273186742165131e+00, -1.53412054435254630e+00,
      -1.31801089730353671e+00, -1.15034938037600831e+00,
      -1.00999016924958207e+00, -8.87146559018865521e-01,
      -7.76421761142960687e-01, -6.74489749463961119e-01,
      -5.79132118022112730e-01, -4.88775104711105246e-01,
      -4.02228687379715732e-01, (-5736253856281177.0 / 18014398509481984.0),
      -2.35787209237912271e-01, -1.50414347834383899e-01,
      -4.96903787044722933e-02}},
    {{-1.85561589178582054e+00, -1.51737787533250623e+00,
      -1.28949986780022963e+00, -1.10779770277775169e+00,
      -9.50836058575959875e-01, -8.08398578672710810e-01,
      -6.74489750196081816e-01, -5.44952135617360334e-01,
      -4.16390410399350652e-01, -2.85507801098397740e-01,
      -1.48477411649362928e-01, 2.90951112951783718e-17,
      1.68709172258619866e-01, 3.75744594914500407e-01,
      6.74489750196081816e-01}},
    {{-1.53412054435254608e+00, -1.15034938037600809e+00,
      -8.87146559018876069e-01, -6.74489750196081816e-01,
      -4.88776411114669573e-01, (-358756030203883.0 / 1125899906842624.0),
      -1.57310684610170698e-01, 0.00000000000000000e+00,
      1.57310684610170698e-01, (358756030203883.0 / 1125899906842624.0),
      4.88776411114669573e-01, 6.74489750196081816e-01, 8.87146559018876069e-01,
      1.15034938037600809e+00, 1.53412054435254608e+00}},
    {{-6.74489750196081705e-01, -3.75744594914500130e-01,
      -1.68709172258619811e-01, -2.90951112951783718e-17,
      1.48477411649363067e-01, 2.85507801098397851e-01, 4.16390410399350541e-01,
      5.44952135617360445e-01, 6.74489750196081927e-01, 8.08398578672710921e-01,
      9.50836058575959986e-01, 1.10779770277775169e+00, 1.28949986780022963e+00,
      1.51737787533250645e+00, 1.85561589178582054e+00}},
    {{4.96903787044723003e-02, 1.50414347834383982e-01, 2.35787209237912299e-01,
      (5736253856281175.0 / 18014398509481984.0), 4.02228687379715732e-01,
      4.88775104711105246e-01, 5.79132118022112619e-01, 6.74489749463961230e-01,
      7.76421761142960798e-01, 8.87146559018865410e-01, 1.00999016924958207e+00,
      1.15034938037600787e+00, 1.31801089730353671e+00, 1.53412054435254608e+00,
      1.86273186742165175e+00}},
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
  std::array<Scalar, bins - 1U> boundaries{};
  for (std::size_t j = 0U; j < boundaries.size(); ++j) {
    boundaries.at(j) = scale * referenceQuantiles.at(shapeIndex).at(j);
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
void qualifySkew(Index cell) {
  constexpr std::array<Scalar, 5> shapes{-8.0, -1.0, 0.0, 1.0, 8.0};
  constexpr std::array<Scalar, 3> scales{0.5, 1.0, 2.0};
  VSS_CHECK(cell < shapes.size() * scales.size());
  if (cell >= shapes.size() * scales.size()) {
    return;
  }
  const Index shape = cell / scales.size();
  const Scalar scale = scales.at(cell % scales.size());
  qualify(skewNormal(0.0, scale, shapes.at(shape)), shape, scale, 220U + cell);
}
} // namespace
int main(int argc, char** argv) {
  if (!sampling_qualification::settings(argc, argv).valid) {
    return 1;
  }
  const auto selected = sampling_qualification::settings().selected;
  if (selected < 220U || selected > 234U) {
    return 1;
  }
  try {
    for (Index cell = 0; cell < 15U; ++cell) {
      qualifySkew(cell);
    }
  } catch (...) {
    VSS_CHECK(false);
  }
}
