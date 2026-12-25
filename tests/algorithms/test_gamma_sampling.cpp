#include "SamplingQualification.hpp"
#include "Test.hpp"

#include <array>
#include <bit>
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

// Domain-separated SHA-256 seeds in parameter-grid order.
constexpr std::array<std::uint64_t, 15> gammaSeeds{
    0x7CEF4B44D5D128B5ULL, 0x014937B6EA5544FEULL, 0x08527E41C738F1B1ULL,
    0xA45E4FC3F935AA53ULL, 0xB69F23ED1ED01EFFULL, 0xF0AFEDBA0B1D736FULL,
    0x0ACB42DD0304E58FULL, 0x6CC5BA8E0969B8B1ULL, 0xD2CDB5BEDF7B8D9DULL,
    0x7A07BCB78C722B47ULL, 0x9532D62EDD0938D3ULL, 0x07244859EF6E042CULL,
    0x8EDE42AB47B227E8ULL, 0x004DC23E9E3363E5ULL, 0xC41CE14105821E24ULL};
constexpr std::array<std::uint64_t, 5> chiSeeds{
    0xF7037F4BE8C0FB82ULL, 0xD9F439594A394389ULL, 0x26D216DC7A090C82ULL,
    0xD17880CF93AF6EDBULL, 0xB6312F0B5B5BFE44ULL};
struct ReplayFixture {
  std::array<std::uint64_t, 4> prefix;
  std::uint64_t next;
};
constexpr ReplayFixture gammaReplay{
    .prefix = {0x40136B966B8C0D00ULL, 0x3FE8C6AEBB2B502AULL,
               0x3FD5DB531850F1D4ULL, 0x3FF811C9D481AD76ULL},
    .next = 0x0F6BFEDD5972384CULL};
constexpr ReplayFixture chiReplay{
    .prefix = {0x4013362260C277FAULL, 0x3FFBCF08375A22A1ULL,
               0x4005DBAE8445E080ULL, 0x4002EEC3D1BAC1EEULL},
    .next = 0xE952C7044E0A3FCCULL};
constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};

constexpr std::array<std::array<Scalar, 15>, 5> gammaQuantiles{{
    {{1.02993064987257381e-05, 1.64809273826931318e-04, 8.34794189008034732e-04,
      2.64217710409339786e-03, 6.47038136038944646e-03, 1.34922967461610834e-02,
      2.52303508240959568e-02, 4.36738023528734018e-02, 7.14994857644139087e-02,
      1.12490765145323066e-01, 1.72372022140930836e-01, 2.60626001978232658e-01,
      3.95051824059930556e-01, 6.16109185529919223e-01,
      1.05607078289413070e+00}},
    {{6.45385211375711643e-02, 1.33531392624522627e-01, 2.07639364778244573e-01,
      2.87682072451780901e-01, 3.74693449441410587e-01, 4.70003629245735577e-01,
      5.75364144903561581e-01, std::numbers::ln2, 8.26678573184467913e-01,
      9.80829253011726521e-01, 1.16315080980568086e+00, 1.38629436111989057e+00,
      1.67397643357167158e+00, 2.07944154167983575e+00,
      2.77258872223978114e+00}},
    {{4.03526566596621172e-01, 6.09381067723078429e-01, 7.89671382684826617e-01,
      9.61278763114777113e-01, 1.13153655765971251e+00, 1.30514890407359507e+00,
      1.48606547522617749e+00, 1.67834699001666121e+00, 1.88684160874610840e+00,
      2.11803094975387651e+00, 2.38145769789687956e+00, 2.69263452888969512e+00,
      3.08009725991907590e+00, 3.60702353647018148e+00,
      4.47228498107957417e+00}},
    {{1.03626944678531121e+01, 1.15518611571859875e+01, 1.24194547093431016e+01,
      1.31520533191796183e+01, 1.38153319638592311e+01, 1.44424727998312381e+01,
      1.50545683888884767e+01, 1.56679295443172428e+01, 1.62977605481757273e+01,
      1.69609554221892864e+01, 1.76795016885387923e+01, 1.84864910633415640e+01,
      1.94399193316584125e+01, 2.06638969455328123e+01,
      2.25369443821604030e+01}},
    {{5.22026126284655163e+01, 5.49276799160765847e+01, 5.68511526618865943e+01,
      5.84379695717133885e+01, 5.98478476773465786e+01, 6.11593302853470036e+01,
      6.24205504422848989e+01, 6.36669770716638297e+01, 6.49298946593457345e+01,
      6.62422823764283635e+01, 6.76453030313259944e+01, 6.91991275760018993e+01,
      7.10072011592466339e+01, 7.32879127476897452e+01,
      7.66990739757461313e+01}},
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
    boundaries.at(j) = scale * gammaQuantiles.at(shapeIndex).at(j);
  }
  const bool chi = experiment >= 141U;
  const auto seed =
      chi ? chiSeeds.at(shapeIndex) : gammaSeeds.at(experiment - 126U);
  const ReplayFixture* fixture = nullptr;
  if (experiment == 133U) {
    fixture = &gammaReplay;
  } else if (experiment == 143U) {
    fixture = &chiReplay;
  }
  Rng rng(seed);
  Rng replay(seed);
  Rng expectedState(seed);
  std::array<Index, bins> counts{};
  for (Index i = 0U; i < sampling_qualification::settings().draws; ++i) {
    const auto value = sample(law.value(), rng, policy);
    const auto repeated = sample(law.value(), replay, policy);
    VSS_CHECK(value.hasValue() && repeated.hasValue());
    if (!value || !repeated) {
      return;
    }
    const Scalar x = value.value();
    if (fixture != nullptr && i < fixture->prefix.size()) {
      VSS_CHECK(std::bit_cast<std::uint64_t>(x) == fixture->prefix.at(i));
    }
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
  if (fixture != nullptr && sampling_qualification::settings().draws == 4096U) {
    VSS_CHECK(next == fixture->next);
  }
}
void qualifyGamma() {
  constexpr std::array<Scalar, 5> shapes{0.25, 1.0, 2.0, 16.0, 64.0};
  Index experiment = 126U;
  for (Index i = 0U; i < shapes.size(); ++i) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      qualify(gamma(shapes.at(i), scale), i, scale, experiment++);
    }
  }
  for (const Index i : {0U, 1U, 2U, 3U}) {
    qualify(chiSquare(2.0 * shapes.at(i)), i, 2.0, experiment++);
  }
  // IDs 145–234 are allocated to the parallel beta through skew-normal grids.
  constexpr Index finalChiSquareExperiment = 235U;
  qualify(chiSquare(2.0 * shapes.at(4U)), 4U, 2.0, finalChiSquareExperiment);
  VSS_CHECK(experiment == 145U && finalChiSquareExperiment < maxExperiments);
}
} // namespace
int main(int argc, char** argv) {
  if (!sampling_qualification::settings(argc, argv).valid) {
    return 1;
  }
  const auto selected = sampling_qualification::settings().selected;
  if ((selected < 126U || selected > 144U) && selected != 235U) {
    return 1;
  }
  try {
    qualifyGamma();
  } catch (...) {
    VSS_CHECK(false);
  }
}
