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
  Scalar a;
  Scalar b;
  std::uint64_t seed;
  std::array<Scalar, 4> prefix;
  std::array<Scalar, 15> bounds;
  std::uint64_t next;
};
#include "FisherStreamReferences.inc"

// Independent xoshiro reference words after the full qualification screen.
constexpr std::array<std::uint64_t, 4> fullScreenNext{
    0x56DE8FBA7C2E7795ULL, 0x6AAEF556C6CF04D7ULL, 0xC4DB4BE27341A2C5ULL,
    0x5752BDC08506DD9EULL};
constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};

constexpr std::array<std::array<Scalar, 15>, 4> fisherQuantiles{
    {{{6.66666666666666657e-02, 1.42857142857142849e-01,
       2.30769230769230782e-01, 3.33333333333333315e-01,
       4.54545454545454530e-01, 5.99999999999999978e-01,
       7.77777777777777790e-01, 1.00000000000000000e+00,
       1.28571428571428581e+00, 1.66666666666666674e+00,
       2.20000000000000018e+00, 3.00000000000000000e+00,
       4.33333333333333304e+00, 7.00000000000000000e+00,
       1.50000000000000000e+01}},
     {{6.55911179772890041e-02, 1.38089935299395089e-01,
       2.18800784900916506e-01, 3.09401076758503146e-01,
       4.12090756622109033e-01, 5.29822128134703529e-01,
       6.66666666666666630e-01, 8.28427124746190180e-01,
       1.02371578407381780e+00, 1.26598632371090414e+00,
       1.57770876399966364e+00, 2.00000000000000000e+00,
       2.61880215351700540e+00, 3.65685424949238014e+00,
       6.00000000000000000e+00}},
     {{1.66666666666666657e-01, 2.73459080339013560e-01,
       3.81853970395211961e-01, 5.00000000000000000e-01,
       6.33830541363598066e-01, 7.89897948556635532e-01,
       9.76833624681020085e-01, 1.20710678118654746e+00,
       1.50000000000000022e+00, 1.88742588672279288e+00,
       2.42664991614215975e+00, 3.23205080756887675e+00,
       4.57036751697599275e+00, 7.24165738677394089e+00,
       1.52459666924148340e+01}},
     {{3.39152580236955048e-01, 4.47109368006913588e-01,
       5.36468503060625657e-01, 6.19181132715551974e-01,
       7.00022796277402493e-01, 7.81863233603360741e-01,
       8.66998248430517982e-01, 9.57724340575023647e-01,
       1.05676049495804802e+00, 1.16776081267646581e+00,
       1.29618166490265074e+00, 1.45107857784152694e+00,
       1.64957021097623313e+00, 1.93097252205999381e+00,
       2.42619662403792846e+00}}}};

void qualify(const Result<Distribution>& law, Index shapeIndex,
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
    binBoundaries.at(j) = fisherQuantiles.at(shapeIndex).at(j);
  }
  const Index cell = experiment - 236U;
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
void qualifyFisher() {
  constexpr std::array<std::array<Scalar, 2>, 4> degrees{
      {{2, 2}, {2, 4}, {4, 2}, {8, 16}}};
  Index experiment = 236U;
  for (Index i = 0U; i < degrees.size(); ++i) {
    qualify(fisherF(degrees.at(i).at(0), degrees.at(i).at(1)), i, experiment++);
  }
  VSS_CHECK(experiment <= maxExperiments);
}
} // namespace
int main(int argc, char** argv) {
  if (!sampling_qualification::settings(argc, argv).valid) {
    return 1;
  }
  if (!((sampling_qualification::settings().selected >= 236U &&
         sampling_qualification::settings().selected <= 239U))) {
    return 1;
  }
  try {
    qualifyFisher();
  } catch (...) {
    VSS_CHECK(false);
  }
}
