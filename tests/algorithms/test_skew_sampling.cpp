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

struct StreamReference {
  std::uint64_t seed;
  std::array<Scalar, 4> prefix;
};
// SHA-256 seeds for (location, scale, shape); prefixes use independent
// skew-normal quantiles at the corresponding xoshiro uniform probabilities.
constexpr std::array<StreamReference, 15> streams{{
    {.seed = 1015032642916776210ULL,
     .prefix = {-0.166182074030231, -0.65098896236865078, -0.45307411014401267,
                -0.34375976752433302}},
    {.seed = 7364457410150004058ULL,
     .prefix = {-1.3697559261980494, -3.1437262059271518, -0.35000981111777102,
                -0.68884249228804406}},
    {.seed = 7283929007775551159ULL,
     .prefix = {-3.2866267404244027, -3.2637824963363378, -3.4648791190446695,
                -2.31596894688743}},
    {.seed = 5105720578393111830ULL,
     .prefix = {0.53459135967665805, -0.44060365623675751, 0.49267501577323836,
                -0.042754894824799973}},
    {.seed = 6694791410309586360ULL,
     .prefix = {-0.78829467819226406, -0.83321394900831314,
                -0.41905052059351217, -0.58739885438067851}},
    {.seed = 965088498194359768ULL,
     .prefix = {-1.2110062063477176, -2.3631701069124005, -0.22293750652410813,
                -1.4106957108176548}},
    {.seed = 3456999770772511187ULL,
     .prefix = {-0.6832165143207225, -0.15310030140083805,
                -0.014817909035984355, -0.17570147563533345}},
    {.seed = 7018156104804506557ULL,
     .prefix = {-0.42512492926273338, 0.52046485468858272,
                -0.059622341626731475, -0.27254093456211653}},
    {.seed = 12680129195678262914ULL,
     .prefix = {0.82786643017417949, 1.1031810112823031, -1.8275432459701804,
                -1.0007105537018428}},
    {.seed = 18036567802167353698ULL,
     .prefix = {0.19300526310995111, 0.38117099994121229, -0.17362761982952474,
                0.43868912861581583}},
    {.seed = 14468918416579295260ULL,
     .prefix = {-0.61160934387348442, -0.19096240668555328,
                -0.27381967337762092, -0.58869200960080426}},
    {.seed = 1976446056872163702ULL,
     .prefix = {0.69664456642055339, 0.69650876600481737, 2.5416611875083941,
                -1.3120263195850286}},
    {.seed = 3966493975535262ULL,
     .prefix = {0.094260631982888823, 0.43002556278805082, 0.70403538755476569,
                0.36600386665468365}},
    {.seed = 1946179185049910764ULL,
     .prefix = {0.52315099965697021, 0.26719737262005921, 0.55474877982328852,
                1.1353198068046439}},
    {.seed = 8164365264042977591ULL,
     .prefix = {1.8330257249266402, 2.4734262706011543, 1.2291553842767924,
                1.9838298900019644}},
}};

// Independent xoshiro reference words after the full qualification screen.
constexpr std::array<std::uint64_t, 15> fullScreenNext{
    0xB1CF968E6F77B5ADULL, 0x278AC58CB0491B95ULL, 0x11A7641AA57D74B0ULL,
    0xCFFC9764062FFE81ULL, 0x11CD0EBA4E4DA170ULL, 0x6006B8963B29E773ULL,
    0x89E1884205EF75BDULL, 0x29D0DC4E8F731368ULL, 0x8A5A2B2ED957FBB0ULL,
    0xF0D1546AD7ABC42FULL, 0xCAECA690D567CD06ULL, 0x47B830CE83D35DF7ULL,
    0xF652909D10FC159AULL, 0xA2B0B9CC22A6A4D9ULL, 0x6FAAFEC5E2299967ULL};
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
  std::array<Scalar, bins - 1U> binBoundaries{};
  for (std::size_t j = 0U; j < binBoundaries.size(); ++j) {
    binBoundaries.at(j) = scale * referenceQuantiles.at(shapeIndex).at(j);
  }
  const Index cell = experiment - 220U;
  const auto& stream = streams.at(cell);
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
