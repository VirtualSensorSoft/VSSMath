#include "Test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/DistributionMoments.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr std::array<Scalar, 3> locations{-2.0, 0.0, 3.0};
constexpr std::array<Scalar, 3> scales{0.25, 1.0, 4.0};
constexpr std::array<Scalar, 5> positiveZ{0.0, 1.0, 8.0, 20.0, 40.0};
constexpr std::array<Scalar, 9> signedZ{0.0,   -1.0, 1.0,   -8.0, 8.0,
                                        -20.0, 20.0, -40.0, 40.0};
constexpr std::array<Scalar, 9> probabilities{
    0.0, 1.0 / 4096.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 1.0 / 4096.0, 1.0};
constexpr std::array<Scalar, 5> degreesOfFreedom{1.0, 2.0, 3.0, 4.0, 30.0};

struct NormalSampleSeed final {
  Scalar location;
  Scalar scale;
  std::uint64_t seed;
};

struct StudentSampleSeed final {
  Scalar nu;
  Scalar location;
  Scalar scale;
  std::uint64_t seed;
};

struct LaplaceSampleSeed final {
  Scalar location;
  Scalar scale;
  std::uint64_t seed;
};

struct LogisticSampleSeed final {
  Scalar scale;
  std::uint64_t seed;
};

struct ReplayFixture final {
  std::array<std::uint64_t, 4> prefixBits;
  std::uint64_t nextWordAfterScreen;
};

constexpr ReplayFixture normalReplayFixture{
    {0x40028E1B0B39D000ULL, 0x3FE125AF83523000ULL, 0x3FE61912A90DC400ULL,
     0x3FD2516467C23800ULL},
    0x316F13F1FAA359A9ULL};
constexpr ReplayFixture studentReplayFixture{
    {0xBFF34A99EF90FE00ULL, 0xBFE9A01561696000ULL, 0x3FD946E6A4FD2800ULL,
     0x3FF3F498C6C65A00ULL},
    0x47A140F7420EA285ULL};
constexpr ReplayFixture laplaceReplayFixture{
    {0x3FCF5BE0A6F35000ULL, 0x4003D82CB96DD400ULL, 0xBFECB58654AAC000ULL,
     0x3F8D97580FC48000ULL},
    0xA5976357CAB4AD47ULL};
constexpr ReplayFixture logisticReplayFixture{
    {0xC0009EC7168B1000ULL, 0xBFE4764993A1B000ULL, 0xBFE1DE281C51E800ULL,
     0x3FFC9BD3EC037400ULL},
    0xCF19699066B53434ULL};

// First eight bytes of SHA-256, interpreted big-endian, over the P07-v1
// canonical seed input (family slug, little-endian binary64 parameters,
// operation "sample").
constexpr std::array<NormalSampleSeed, 9> normalSampleSeeds{{
    {-2.0, 0.25, 0x6EE11B281289DBD6ULL},
    {-2.0, 1.0, 0xE5EC9050EDA10098ULL},
    {-2.0, 4.0, 0xECFF3FE11B1BB663ULL},
    {0.0, 0.25, 0xCD2E2BE5CBDBD4E8ULL},
    {0.0, 1.0, 0xA207E0AF2C6041DDULL},
    {0.0, 4.0, 0x1DA29F9180992B70ULL},
    {3.0, 0.25, 0x6096E9862FC8B243ULL},
    {3.0, 1.0, 0x8C32E89BA3D8BF86ULL},
    {3.0, 4.0, 0xB0B345FEBEE10ADAULL},
}};

constexpr std::array<StudentSampleSeed, 45> studentSampleSeeds{{
    {1.0, -2.0, 0.25, 0x6A585422D9B9FD40ULL},
    {1.0, -2.0, 1.0, 0xE0280C82B6CA9A7CULL},
    {1.0, -2.0, 4.0, 0x5C923511E657E392ULL},
    {1.0, 0.0, 0.25, 0x20C10EB506FE68C4ULL},
    {1.0, 0.0, 1.0, 0x32981188BF279EC9ULL},
    {1.0, 0.0, 4.0, 0xB389A660DE797B02ULL},
    {1.0, 3.0, 0.25, 0xE5C8C76B78696334ULL},
    {1.0, 3.0, 1.0, 0xCB516FFFE9EA7D9FULL},
    {1.0, 3.0, 4.0, 0x00BA11C73EBFAAA3ULL},
    {2.0, -2.0, 0.25, 0x1F1608EB69696C92ULL},
    {2.0, -2.0, 1.0, 0x99A5C5B2252E944EULL},
    {2.0, -2.0, 4.0, 0x81A513B25E159D4EULL},
    {2.0, 0.0, 0.25, 0x1C915D521F5AC942ULL},
    {2.0, 0.0, 1.0, 0xBC57C42BCA879F56ULL},
    {2.0, 0.0, 4.0, 0x2FE53A646AEA3DD1ULL},
    {2.0, 3.0, 0.25, 0xFB2DB36C54A90936ULL},
    {2.0, 3.0, 1.0, 0x6414C28EECC00A1FULL},
    {2.0, 3.0, 4.0, 0xF08A8B17A8D44D6CULL},
    {3.0, -2.0, 0.25, 0x5DCF1AC1AFC8C8DEULL},
    {3.0, -2.0, 1.0, 0x2F8B2DA59CF833A1ULL},
    {3.0, -2.0, 4.0, 0xC153FA2ED4A87BFAULL},
    {3.0, 0.0, 0.25, 0xC86962138C12C1CEULL},
    {3.0, 0.0, 1.0, 0xCE107E236A8570AFULL},
    {3.0, 0.0, 4.0, 0x066850E48EA891E2ULL},
    {3.0, 3.0, 0.25, 0x89831E8DC2FCCE71ULL},
    {3.0, 3.0, 1.0, 0xE92C7110F543E380ULL},
    {3.0, 3.0, 4.0, 0x34FB47CBCB243976ULL},
    {4.0, -2.0, 0.25, 0xD465299DFAD274AAULL},
    {4.0, -2.0, 1.0, 0x1433341B71A5FADEULL},
    {4.0, -2.0, 4.0, 0xFD874E68075C2623ULL},
    {4.0, 0.0, 0.25, 0x633A409A8308A507ULL},
    {4.0, 0.0, 1.0, 0x9EDC5CAF1A419A2DULL},
    {4.0, 0.0, 4.0, 0x2AC1E7AA81BEB3B9ULL},
    {4.0, 3.0, 0.25, 0x447545E09749C950ULL},
    {4.0, 3.0, 1.0, 0x025F8FCBF5E5F93CULL},
    {4.0, 3.0, 4.0, 0xF1B7DAE0EED7773DULL},
    {30.0, -2.0, 0.25, 0x845C80324805C7D5ULL},
    {30.0, -2.0, 1.0, 0xF754D0021E4C3C1CULL},
    {30.0, -2.0, 4.0, 0xBC474E64223EDE72ULL},
    {30.0, 0.0, 0.25, 0x046C23FD1C4B6507ULL},
    {30.0, 0.0, 1.0, 0x67A0B20BF7561193ULL},
    {30.0, 0.0, 4.0, 0xD02CD01CF36C5305ULL},
    {30.0, 3.0, 0.25, 0xB5E7ECDAF537C2A4ULL},
    {30.0, 3.0, 1.0, 0xDF76C70635B66979ULL},
    {30.0, 3.0, 4.0, 0x99AD8505E9FF691EULL},
}};

// Seeds use the P07-v1 family slug, canonical little-endian parameter bytes,
// and the "sample" operation name.
constexpr std::array<LaplaceSampleSeed, 9> laplaceSampleSeeds{{
    {-2.0, 0.25, 0x9573795589C48233ULL},
    {-2.0, 1.0, 0x667657C5865CE0BBULL},
    {-2.0, 4.0, 0x0F9BF4BA4525CB7CULL},
    {0.0, 0.25, 0x41BB07B60115B97CULL},
    {0.0, 1.0, 0xBA7577B6E90ACE13ULL},
    {0.0, 4.0, 0x46BB4FFA651CE3CEULL},
    {3.0, 0.25, 0x606A88082435DB3DULL},
    {3.0, 1.0, 0xC2872312938950DAULL},
    {3.0, 4.0, 0xB3FEF88E0620CD02ULL},
}};

constexpr std::array<LogisticSampleSeed, 3> logisticSampleSeeds{{
    {0.25, 0x4780F1F72DD3F555ULL},
    {1.0, 0xCB7924A6A51BEC6BULL},
    {4.0, 0xB83CA2C420C58A1CULL},
}};

constexpr std::array<Scalar, 15> normalSixteenthQuantiles{
    -1.5341205443525463117, -1.1503493803760081783, -0.88714655901887605669,
    -0.67448975019608174320, -0.48877641111466949891,
    // NOLINTNEXTLINE(modernize-use-std-numbers): quantile reference, not 1/pi.
    -0.31863936396437516302, -0.15731068461017069552, 0.0,
    0.15731068461017069552,
    // NOLINTNEXTLINE(modernize-use-std-numbers): quantile reference, not 1/pi.
    0.31863936396437516302, 0.48877641111466949891, 0.67448975019608174320,
    0.88714655901887605669, 1.1503493803760081783, 1.5341205443525463117};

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

ProbabilityPolicy policy() {
  return {{1.0e-13, 1.0e-13, 1000U, 10000U, std::nullopt}, 10000U, 2.0e-9};
}

bool probabilityMatches(Scalar actual, Scalar expected) {
  if (expected == 0.0) {
    return actual == 0.0;
  }
  if (expected < 1.0e-8) {
    return std::abs(actual - expected) <= 2.0e-11 * expected;
  }
  return std::abs(actual - expected) <= 2.0e-13 + 2.0e-11 * std::abs(expected);
}

bool logMatches(Scalar actual, Scalar expected) {
  return std::abs(actual - expected) <= 2.0e-9;
}

Scalar normalLogDensity(Scalar z, Scalar scale) {
  return -0.5 * z * z - std::log(scale) -
         0.5 * std::log(2.0 * std::numbers::pi);
}

Scalar studentLogDensity(Scalar nu, Scalar z, Scalar scale = 1.0) {
  return std::lgamma(0.5 * (nu + 1.0)) - std::lgamma(0.5 * nu) -
         0.5 * std::log(nu * std::numbers::pi) -
         0.5 * (nu + 1.0) * std::log1p((z * z) / nu) - std::log(scale);
}

Scalar laplaceLogDensity(Scalar z, Scalar scale) {
  return -std::abs(z) - std::log(2.0 * scale);
}

Scalar laplaceLogCdf(Scalar z) {
  if (z <= 0.0) {
    return -std::numbers::ln2 + z;
  }
  return std::log1p(-0.5 * std::exp(-z));
}

Scalar laplaceLogSurvival(Scalar z) {
  if (z >= 0.0) {
    return -std::numbers::ln2 - z;
  }
  return std::log1p(-0.5 * std::exp(z));
}

Scalar logisticSoftplus(Scalar value) {
  if (value > 0.0) {
    return value + std::log1p(std::exp(-value));
  }
  return std::log1p(std::exp(value));
}

Scalar logisticLogCdf(Scalar z) { return -logisticSoftplus(-z); }

Scalar logisticLogSurvival(Scalar z) { return -logisticSoftplus(z); }

Scalar logisticLogDensity(Scalar z, Scalar scale) {
  return logisticLogCdf(z) + logisticLogSurvival(z) - std::log(scale);
}

Scalar laplaceQuantileStandardized(Scalar probability) {
  if (probability < 0.5) {
    return std::log(2.0 * probability);
  }
  if (probability > 0.5) {
    return -std::log(2.0 * (1.0 - probability));
  }
  return 0.0;
}

Scalar logisticQuantileStandardized(Scalar probability) {
  return std::log(probability) - std::log1p(-probability);
}

std::array<Scalar, 15> laplaceSixteenthQuantiles() {
  std::array<Scalar, 15> result{};
  for (Index index = 0U; index < result.size(); ++index) {
    const Scalar probability = static_cast<Scalar>(index + 1U) /
                               static_cast<Scalar>(result.size() + 1U);
    result.at(index) = laplaceQuantileStandardized(probability);
  }
  return result;
}

std::array<Scalar, 15> logisticSixteenthQuantiles() {
  std::array<Scalar, 15> result{};
  for (Index index = 0U; index < result.size(); ++index) {
    const Scalar probability = static_cast<Scalar>(index + 1U) /
                               static_cast<Scalar>(result.size() + 1U);
    result.at(index) = logisticQuantileStandardized(probability);
  }
  return result;
}

// Independent high-precision references for Q(z) and log(Q(z)), generated
// from the Gaussian integral at 100 decimal digits. The z=40 survival
// probability itself underflows binary64; its logarithm remains testable.
constexpr std::array<Scalar, 5> normalSurvival{
    0.5, 0.15865525393145705141476745436796208,
    6.2209605742717841235159951725881884e-16,
    2.7536241186062336950756227808574653e-89, 0.0};
constexpr std::array<Scalar, 5> normalLogSurvival{
    -std::numbers::ln2, -1.8410216450092635057707830732325290,
    -35.013437159914549895504128152535311,
    -203.91715537109726393680445865452690,
    -804.60844201375378816660683291860994};
constexpr std::array<Scalar, 7> normalQuantileZ{
    -3.487104104114431106830138, -2.326347874040841100885606,
    -0.674489750196081743202227, 0.0,
    0.674489750196081743202227,  2.326347874040841100885606,
    3.487104104114431106830138};

// Student-t reference tails use an independent density integral in the test
// below for quantile residuals. These tabulated values were generated using
// the regularized-beta identity at 100 decimal digits and independently pinned
// for the full center/mirrored-tail evaluation grid.
constexpr std::array<std::array<Scalar, 5>, 5> studentSurvival{{
    {{0.5, 0.25, 0.039583424160565542010851671340038026,
      0.015902251256176375181629692936021296,
      0.0079560899120258133182627167668431872}},
    {{0.5, 0.21132486540518711774542560974902127,
      0.0076340360826690690630373594990278577,
      0.0012453319461835484885885944663778527,
      0.00031220733609237031874770514949563786}},
    {{0.5, 0.19550110947788532095550170875509097,
      0.0020382887938927341221972440819852125,
      0.00013660162512365586011713468353940217,
      0.000017190340394579264141689992624439609}},
    {{0.5, 0.18695048315002944250271568637762133,
      0.00066194845460858393166316623151316304,
      0.000018441552901498663241158393737387033,
      0.0000011670081613006342976301421305789935}},
    {{0.5, 0.16265430771301494561688700810299005,
      0.0000000031329112378503794716808808928066067,
      3.3745418328856432006160541319670948e-19,
      6.8630225972032013935749175702671478e-28}},
}};
constexpr std::array<std::array<Scalar, 5>, 5> studentLogSurvival{{
    {{-std::numbers::ln2, -1.3862943611198906188344642429164,
      -3.2293448301554202742011487379719, -4.1412945913398824177179963809614,
      -4.8338176168946644197984185351864}},
    {{-std::numbers::ln2, -1.5543586830764358547187618528443,
      -4.875138598095856246963819554535, -6.6883531611625778068022404126224,
      -8.0718430521053007664766498584646}},
    {{-std::numbers::ln2, -1.6321892244941224947105416693502,
      -6.1956446496610145717288964977753, -8.8984417139462599083771874296125,
      -10.971162936870326005217502263679}},
    {{-std::numbers::ln2, -1.6769114931813458503578867648228,
      -7.3203228681877839803536819958474, -10.900904129634388866640745627799,
      -13.661067211281880192619951074832}},
    {{-std::numbers::ln2, -1.8161281418575997086173941109851,
      -19.58130315673729502358513546022, -42.53285720499674578952781080895,
      -62.546234647299175603474213162949}},
}};
constexpr std::array<std::array<Scalar, 7>, 5> studentQuantileZ{{
    {{-1303.797038145331916328822, -31.820515953773958039340, -1.0, 0.0, 1.0,
      31.820515953773958039340, 1303.797038145331916328822}},
    {{-45.238259494592871660910, -6.9645567342832741870823,
      -0.8164965809277260327324, 0.0, 0.8164965809277260327324,
      6.9645567342832741870823, 45.238259494592871660910}},
    {{-16.457074362081541840681, -4.5407028585681335552552,
      -0.7648923284043452806575, 0.0, 0.7648923284043452806575,
      4.5407028585681335552552, 16.457074362081541840681}},
    {{-10.369451948412544958977, -3.7469473879791968366075,
      -0.7406970841126826329844, 0.0, 0.7406970841126826329844,
      3.7469473879791968366075, 10.369451948412544958977}},
    {{-3.9103173380091425234892, -2.4572615424005913724641,
      -0.6827556933212925530051, 0.0, 0.6827556933212925530051,
      2.4572615424005913724641, 3.9103173380091425234892}},
}};

Scalar independentStudentSurvival(Scalar nu, Scalar z) {
  if (z == 0.0) {
    return 0.5;
  }
  const bool negative = z < 0.0;
  const Scalar positiveMagnitude = std::abs(z);

  // Transform integral_z^infinity f(t)dt using t=z/(1-u). Integrating a
  // normalized density ratio avoids underflow in extreme-tail references.
  const Scalar logAtZ = studentLogDensity(nu, positiveMagnitude);
  const Scalar logTailRatioLimit =
      std::lgamma(0.5 * (nu + 1.0)) - std::lgamma(0.5 * nu) -
      0.5 * std::log(nu * std::numbers::pi) -
      (nu + 1.0) * std::log(positiveMagnitude) - logAtZ;
  const auto ratio = [nu, positiveMagnitude, logAtZ,
                      logTailRatioLimit](Scalar u) {
    const Scalar oneMinusU = 1.0 - u;
    if (oneMinusU <= 0.0) {
      return nu == 1.0 ? std::exp(logTailRatioLimit) : 0.0;
    }
    const Scalar t = positiveMagnitude / oneMinusU;
    const Scalar logRatio =
        studentLogDensity(nu, t) - logAtZ - 2.0 * std::log(oneMinusU);
    return std::exp(logRatio);
  };
  constexpr Index intervals = 8192U;
  const Scalar step = 1.0 / static_cast<Scalar>(intervals);
  Scalar sum = ratio(0.0) + ratio(1.0);
  for (Index i = 1U; i < intervals; ++i) {
    sum += (i % 2U == 0U ? 2.0 : 4.0) * ratio(step * static_cast<Scalar>(i));
  }
  const Scalar positiveTail =
      std::exp(logAtZ) * positiveMagnitude * sum * step / 3.0;
  return negative ? 1.0 - positiveTail : positiveTail;
}

void normalGridConstructionAndEvaluation() {
  for (const Scalar location : locations) {
    for (const Scalar scale : scales) {
      const auto law = normal(location, scale);
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      for (const Scalar z : signedZ) {
        const Scalar magnitude = std::abs(z);
        const auto* const position =
            std::find(positiveZ.begin(), positiveZ.end(), magnitude);
        VSS_CHECK(position != positiveZ.end());
        if (position == positiveZ.end()) {
          continue;
        }
        const auto index = static_cast<std::size_t>(
            std::distance(positiveZ.begin(), position));
        const Scalar tail = normalSurvival.at(index);
        const Scalar logTail = normalLogSurvival.at(index);
        const Scalar expectedCdf = z < 0.0 ? tail : 1.0 - tail;
        const Scalar expectedSurvival = z < 0.0 ? 1.0 - tail : tail;
        const Scalar expectedLogCdf = z < 0.0 ? logTail : std::log1p(-tail);
        const Scalar expectedLogSurvival =
            z < 0.0 ? std::log1p(-tail) : logTail;
        const auto value =
            evaluate(law.value(), location + scale * z, policy());
        VSS_CHECK(value.hasValue());
        if (!value) {
          continue;
        }
        const Scalar expectedLogDensity = normalLogDensity(z, scale);
        VSS_CHECK(probabilityMatches(value.value().density_or_mass,
                                     std::exp(expectedLogDensity)));
        VSS_CHECK(probabilityMatches(value.value().cdf, expectedCdf));
        VSS_CHECK(probabilityMatches(value.value().survival, expectedSurvival));
        VSS_CHECK(
            logMatches(value.value().log_density_or_mass, expectedLogDensity));
        VSS_CHECK(logMatches(value.value().log_tails.log_cdf, expectedLogCdf));
        VSS_CHECK(logMatches(value.value().log_tails.log_survival,
                             expectedLogSurvival));
      }
    }
  }
  VSS_CHECK(normal(0.0, 0.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(normal(0.0, -1.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(
      normal(std::numeric_limits<Scalar>::infinity(), 1.0).status().code() ==
      ErrorCode::NonFiniteInput);
  VSS_CHECK(
      normal(std::numeric_limits<Scalar>::quiet_NaN(), 1.0).status().code() ==
      ErrorCode::NonFiniteInput);
  VSS_CHECK(
      normal(0.0, std::numeric_limits<Scalar>::infinity()).status().code() ==
      ErrorCode::NonFiniteInput);
  VSS_CHECK(
      normal(0.0, std::numeric_limits<Scalar>::quiet_NaN()).status().code() ==
      ErrorCode::NonFiniteInput);
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  for (const Scalar x : {-infinity, infinity}) {
    const auto endpoint = evaluate(normal(0.0, 1.0).value(), x, policy());
    VSS_CHECK(endpoint.hasValue());
    if (endpoint) {
      VSS_CHECK(endpoint.value().density_or_mass == 0.0);
      VSS_CHECK(endpoint.value().log_density_or_mass == -infinity);
      VSS_CHECK(endpoint.value().cdf == (x < 0.0 ? 0.0 : 1.0));
      VSS_CHECK(endpoint.value().survival == (x < 0.0 ? 1.0 : 0.0));
      VSS_CHECK(endpoint.value().log_tails.log_cdf ==
                (x < 0.0 ? -infinity : 0.0));
      VSS_CHECK(endpoint.value().log_tails.log_survival ==
                (x < 0.0 ? 0.0 : -infinity));
    }
  }
}

void normalGridQuantilesAndMoments() {
  for (const Scalar location : locations) {
    for (const Scalar scale : scales) {
      const auto law = normal(location, scale);
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      for (std::size_t i = 0U; i < probabilities.size(); ++i) {
        const Scalar p = probabilities.at(i);
        const auto result = quantile(law.value(), p, policy());
        VSS_CHECK(result.hasValue());
        if (!result) {
          continue;
        }
        if (p == 0.0 || p == 1.0) {
          VSS_CHECK(std::isinf(result.value()));
          VSS_CHECK((p == 0.0 && std::signbit(result.value())) ||
                    (p == 1.0 && !std::signbit(result.value())));
          continue;
        }
        const std::size_t referenceIndex = i - 1U;
        const Scalar referenceZ = normalQuantileZ.at(referenceIndex);
        const Scalar actualZ = (result.value() - location) / scale;
        const Scalar density = std::exp(normalLogDensity(referenceZ, 1.0));
        const Scalar targetTail = std::min(p, 1.0 - p);
        const Scalar probabilityError = 2.0e-13 + 2.0e-11 * targetTail;
        const Scalar coordinateBound =
            std::max(1.0e-11, 2.0 * probabilityError / density) +
            1.0e-11 * std::abs(referenceZ);
        VSS_CHECK(std::abs(actualZ - referenceZ) <= coordinateBound);
        const Scalar independentTail =
            0.5 * std::erfc(std::abs(actualZ) / std::numbers::sqrt2);
        VSS_CHECK(probabilityMatches(independentTail, targetTail));
      }
      const auto lawMean = mean(law.value(), policy(), {64U, 4096U, 10000U});
      const auto lawVariance =
          variance(law.value(), policy(), {64U, 4096U, 10000U});
      VSS_CHECK(lawMean.hasValue() && lawVariance.hasValue());
      if (lawMean) {
        VSS_CHECK(std::abs(lawMean.value() - location) <= 2.0e-12);
      }
      if (lawVariance) {
        VSS_CHECK(std::abs(lawVariance.value() - scale * scale) <=
                  2.0e-12 * scale * scale);
      }
    }
  }
}

void studentTGridConstructionAndEvaluation() {
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  for (std::size_t nuIndex = 0U; nuIndex < degreesOfFreedom.size(); ++nuIndex) {
    const Scalar nu = degreesOfFreedom.at(nuIndex);
    for (const Scalar location : locations) {
      for (const Scalar scale : scales) {
        const auto law = studentT(nu, location, scale);
        VSS_CHECK(law.hasValue());
        if (!law) {
          continue;
        }
        for (const Scalar z : signedZ) {
          const Scalar magnitude = std::abs(z);
          const auto* const position =
              std::find(positiveZ.begin(), positiveZ.end(), magnitude);
          VSS_CHECK(position != positiveZ.end());
          if (position == positiveZ.end()) {
            continue;
          }
          const auto zIndex = static_cast<std::size_t>(
              std::distance(positiveZ.begin(), position));
          const Scalar tail = studentSurvival.at(nuIndex).at(zIndex);
          const Scalar logTail = studentLogSurvival.at(nuIndex).at(zIndex);
          const Scalar expectedCdf = z < 0.0 ? tail : 1.0 - tail;
          const Scalar expectedSurvival = z < 0.0 ? 1.0 - tail : tail;
          const Scalar expectedLogCdf = z < 0.0 ? logTail : std::log1p(-tail);
          const Scalar expectedLogSurvival =
              z < 0.0 ? std::log1p(-tail) : logTail;
          const auto value =
              evaluate(law.value(), location + scale * z, policy());
          VSS_CHECK(value.hasValue());
          if (!value) {
            continue;
          }
          const Scalar expectedLogDensity = studentLogDensity(nu, z, scale);
          VSS_CHECK(probabilityMatches(value.value().density_or_mass,
                                       std::exp(expectedLogDensity)));
          VSS_CHECK(probabilityMatches(value.value().cdf, expectedCdf));
          VSS_CHECK(
              probabilityMatches(value.value().survival, expectedSurvival));
          VSS_CHECK(logMatches(value.value().log_density_or_mass,
                               expectedLogDensity));
          VSS_CHECK(
              logMatches(value.value().log_tails.log_cdf, expectedLogCdf));
          VSS_CHECK(logMatches(value.value().log_tails.log_survival,
                               expectedLogSurvival));
          if (location == 0.0 && scale == 1.0 && nu <= 2.0 && z > 0.0) {
            VSS_CHECK(probabilityMatches(value.value().survival,
                                         independentStudentSurvival(nu, z)));
          }
        }
      }
    }
  }

  constexpr Scalar branchOffset = 0x1p-20;
  for (const Scalar nu : degreesOfFreedom) {
    const auto standard = studentT(nu, 0.0, 1.0);
    VSS_CHECK(standard.hasValue());
    if (!standard) {
      continue;
    }
    const Scalar switchPoint = std::sqrt(nu);
    for (const Scalar z : {switchPoint * (1.0 - branchOffset), switchPoint,
                           switchPoint * (1.0 + branchOffset)}) {
      const auto value = evaluate(standard.value(), z, policy());
      VSS_CHECK(value.hasValue());
      if (value) {
        const Scalar independent = independentStudentSurvival(nu, z);
        VSS_CHECK(probabilityMatches(value.value().survival, independent));
        VSS_CHECK(logMatches(value.value().log_tails.log_survival,
                             std::log(independent)));
      }
    }
    for (const Scalar x : {-infinity, infinity}) {
      const auto endpoint = evaluate(standard.value(), x, policy());
      VSS_CHECK(endpoint.hasValue());
      if (endpoint) {
        VSS_CHECK(endpoint.value().density_or_mass == 0.0);
        VSS_CHECK(endpoint.value().log_density_or_mass == -infinity);
        VSS_CHECK(endpoint.value().cdf == (x < 0.0 ? 0.0 : 1.0));
        VSS_CHECK(endpoint.value().survival == (x < 0.0 ? 1.0 : 0.0));
      }
    }
  }

  // The incomplete-beta complement must retain resolution near the centre.
  // For |z|=2^-26, the density is smooth and the cubic Taylor remainder is
  // below binary64 rounding, so F(z)=1/2+f(0)z is an independent local anchor.
  constexpr Scalar nearCenter = 0x1p-26;
  for (const Scalar nu : degreesOfFreedom) {
    for (const Scalar location : locations) {
      for (const Scalar scale : scales) {
        const auto law = studentT(nu, location, scale);
        VSS_CHECK(law.hasValue());
        if (!law) {
          continue;
        }
        const Scalar densityAtCenter = std::exp(studentLogDensity(nu, 0.0));
        for (const Scalar sign : {-1.0, 1.0}) {
          const Scalar x = location + scale * sign * nearCenter;
          const Scalar standardized = (x - location) / scale;
          const Scalar expectedCdf = 0.5 + densityAtCenter * standardized;
          const Scalar expectedSurvival = 0.5 - densityAtCenter * standardized;
          const auto value = evaluate(law.value(), x, policy());
          VSS_CHECK(value.hasValue());
          if (!value) {
            continue;
          }
          VSS_CHECK(probabilityMatches(value.value().cdf, expectedCdf));
          VSS_CHECK(
              probabilityMatches(value.value().survival, expectedSurvival));
        }
      }
    }
  }
  VSS_CHECK(studentT(0.0, 0.0, 1.0).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(studentT(-1.0, 0.0, 1.0).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(studentT(1.0, 0.0, 0.0).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(studentT(1.0, 0.0, -1.0).status().code() ==
            ErrorCode::InvalidDomain);
  const Scalar notANumber = std::numeric_limits<Scalar>::quiet_NaN();
  VSS_CHECK(studentT(infinity, 0.0, 1.0).status().code() ==
            ErrorCode::NonFiniteInput);
  VSS_CHECK(studentT(notANumber, 0.0, 1.0).status().code() ==
            ErrorCode::NonFiniteInput);
  VSS_CHECK(studentT(1.0, infinity, 1.0).status().code() ==
            ErrorCode::NonFiniteInput);
  VSS_CHECK(studentT(1.0, 0.0, infinity).status().code() ==
            ErrorCode::NonFiniteInput);
  VSS_CHECK(studentT(1.0, 0.0, notANumber).status().code() ==
            ErrorCode::NonFiniteInput);
}

void studentTGridQuantilesAndMoments() {
  for (std::size_t nuIndex = 0U; nuIndex < degreesOfFreedom.size(); ++nuIndex) {
    const Scalar nu = degreesOfFreedom.at(nuIndex);
    for (const Scalar location : locations) {
      for (const Scalar scale : scales) {
        const auto law = studentT(nu, location, scale);
        VSS_CHECK(law.hasValue());
        if (!law) {
          continue;
        }
        for (std::size_t i = 0U; i < probabilities.size(); ++i) {
          const Scalar p = probabilities.at(i);
          const auto result = quantile(law.value(), p, policy());
          VSS_CHECK(result.hasValue());
          if (!result) {
            continue;
          }
          if (p == 0.0 || p == 1.0) {
            VSS_CHECK(std::isinf(result.value()));
            VSS_CHECK((p == 0.0 && std::signbit(result.value())) ||
                      (p == 1.0 && !std::signbit(result.value())));
            continue;
          }
          const std::size_t referenceIndex = i - 1U;
          const Scalar referenceZ =
              studentQuantileZ.at(nuIndex).at(referenceIndex);
          const Scalar actualZ = (result.value() - location) / scale;
          const Scalar density = std::exp(studentLogDensity(nu, referenceZ));
          const Scalar targetTail = std::min(p, 1.0 - p);
          const Scalar probabilityError = 2.0e-13 + 2.0e-11 * targetTail;
          const Scalar coordinateBound =
              std::max(1.0e-10, 2.0 * probabilityError / density) +
              1.0e-11 * std::abs(referenceZ);
          if (std::abs(actualZ - referenceZ) > coordinateBound) {
            std::cerr << "Student-t quantile bracket mismatch: nu=" << nu
                      << " location=" << location << " scale=" << scale
                      << " p=" << p << " z=" << actualZ
                      << " reference=" << referenceZ
                      << " bound=" << coordinateBound << '\n';
          }
          VSS_CHECK(std::abs(actualZ - referenceZ) <= coordinateBound);
          const Scalar independentTail =
              independentStudentSurvival(nu, std::abs(actualZ));
          if (!probabilityMatches(independentTail, targetTail)) {
            std::cerr << "Student-t quantile residual mismatch: nu=" << nu
                      << " location=" << location << " scale=" << scale
                      << " p=" << p << " z=" << actualZ
                      << " tail=" << independentTail
                      << " expected=" << targetTail << '\n';
          }
          VSS_CHECK(probabilityMatches(independentTail, targetTail));
        }

        const auto lawMean = mean(law.value(), policy(), {64U, 4096U, 10000U});
        if (nu > 1.0) {
          VSS_CHECK(lawMean.hasValue());
          if (lawMean) {
            VSS_CHECK(std::abs(lawMean.value() - location) <= 2.0e-10);
          }
        } else {
          VSS_CHECK(!lawMean.hasValue());
          VSS_CHECK(lawMean.status().code() == ErrorCode::InvalidDomain);
        }
        const auto lawVariance =
            variance(law.value(), policy(), {64U, 4096U, 10000U});
        if (nu > 2.0) {
          VSS_CHECK(lawVariance.hasValue());
          if (lawVariance) {
            const Scalar expectedVariance = scale * scale * nu / (nu - 2.0);
            VSS_CHECK(std::abs(lawVariance.value() - expectedVariance) <=
                      2.0e-10 * expectedVariance);
          }
        } else {
          VSS_CHECK(!lawVariance.hasValue());
          VSS_CHECK(lawVariance.status().code() == ErrorCode::InvalidDomain);
        }
      }
    }
  }

  const auto cauchy = studentT(1.0, 0.0, 1.0);
  VSS_CHECK(cauchy.hasValue());
  if (cauchy) {
    constexpr Scalar probability = 1.0e-5;
    const auto extremeQuantile =
        quantile(cauchy.value(), probability, policy());
    VSS_CHECK(extremeQuantile.hasValue());
    if (extremeQuantile) {
      const Scalar reference = -1.0 / std::tan(std::numbers::pi * probability);
      VSS_CHECK(std::isfinite(extremeQuantile.value()));
      VSS_CHECK(std::abs(extremeQuantile.value() - reference) <= 1.0e-8);
      const auto evaluated =
          evaluate(cauchy.value(), extremeQuantile.value(), policy());
      VSS_CHECK(evaluated.hasValue());
      if (evaluated) {
        VSS_CHECK(std::abs(evaluated.value().log_tails.log_cdf -
                           std::log(probability)) <= 2.0e-9);
      }
    }
  }

  const auto symmetric = studentT(30.0, 0.0, 1.0);
  VSS_CHECK(symmetric.hasValue());
  if (symmetric) {
    for (Index order = 1U; order <= 4U; ++order) {
      const auto moment = rawMoment(symmetric.value(), order, policy());
      VSS_CHECK(moment.hasValue());
      if (moment) {
        Scalar expected = 0.0;
        if (order == 2U) {
          expected = 30.0 / 28.0;
        } else if (order == 4U) {
          expected = 3.0 * 30.0 * 30.0 / (28.0 * 26.0);
        }
        VSS_CHECK(std::abs(moment.value() - expected) <=
                  2.0e-10 * std::max(1.0, std::abs(expected)));
      }
    }
  }
  for (const Scalar nu : degreesOfFreedom) {
    const auto law = studentT(nu, 0.0, 1.0);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    for (Index order = 1U; order <= 4U; ++order) {
      const auto moment = rawMoment(law.value(), order, policy());
      if (nu <= static_cast<Scalar>(order)) {
        VSS_CHECK(!moment.hasValue());
        VSS_CHECK(moment.status().code() == ErrorCode::InvalidDomain);
      } else {
        VSS_CHECK(moment.hasValue());
      }
    }
  }
  for (Index order = 1U; order <= 4U; ++order) {
    const auto threshold = static_cast<Scalar>(order);
    const Scalar justAbove =
        std::nextafter(threshold, std::numeric_limits<Scalar>::infinity());
    const auto law = studentT(justAbove, 0.0, 1.0);
    VSS_CHECK(law.hasValue());
    if (law) {
      const auto moment = rawMoment(law.value(), order, policy());
      VSS_CHECK(moment.hasValue());
      if (moment) {
        VSS_CHECK(std::isfinite(moment.value()));
      }
    }
  }
}

void checkRealLawEndpoints(const Distribution& law) {
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  const auto lower = evaluate(law, -infinity, policy());
  const auto upper = evaluate(law, infinity, policy());
  VSS_CHECK(lower.hasValue());
  VSS_CHECK(upper.hasValue());
  if (lower) {
    VSS_CHECK(!lower.value().on_support);
    VSS_CHECK(lower.value().density_or_mass == 0.0);
    VSS_CHECK(std::isinf(lower.value().log_density_or_mass));
    VSS_CHECK(lower.value().log_density_or_mass < 0.0);
    VSS_CHECK(lower.value().cdf == 0.0);
    VSS_CHECK(lower.value().survival == 1.0);
    VSS_CHECK(std::isinf(lower.value().log_tails.log_cdf));
    VSS_CHECK(lower.value().log_tails.log_cdf < 0.0);
    VSS_CHECK(lower.value().log_tails.log_survival == 0.0);
  }
  if (upper) {
    VSS_CHECK(!upper.value().on_support);
    VSS_CHECK(upper.value().density_or_mass == 0.0);
    VSS_CHECK(std::isinf(upper.value().log_density_or_mass));
    VSS_CHECK(upper.value().log_density_or_mass < 0.0);
    VSS_CHECK(upper.value().cdf == 1.0);
    VSS_CHECK(upper.value().survival == 0.0);
    VSS_CHECK(upper.value().log_tails.log_cdf == 0.0);
    VSS_CHECK(std::isinf(upper.value().log_tails.log_survival));
    VSS_CHECK(upper.value().log_tails.log_survival < 0.0);
  }
}

// Independent 75-digit incomplete-gamma log references and inverse references
// for shapes 1/4, 1, 2, 16, 64. Points are multiples of the mean.
constexpr std::array<std::array<Scalar, 3>, 25> gammaLogReferences{{
    {{1.2800294024017174, -0.77437755044304257, -0.61802233369752424}},
    {{0.14655863156179949, -0.44604149828681627, -1.022088026470138}},
    {{-0.4983017538581595, -0.29614720784889764, -1.3613205967645214}},
    {{-1.2681621392781184, -0.16666113874090943, -1.8739661438359683}},
    {{-3.8078829101180363, -0.017437159319538098, -4.0578576675755187}},
    {{-0.125, -2.1412905847632011, -0.125}},
    {{-0.5, -0.93275212956718856, -0.5}},
    {{-1, -0.45867514538708187, -1}},
    {{-2, -0.14541345786885906, -2}},
    {{-8, -0.00033551890807682015, -8}},
    {{-1.6362943611198906, -3.6306474840025786, -0.026856448685790246}},
    {{-1, -1.3308932682040546, -0.30685281944005471}},
    {{-1.3068528194400546, -0.52088580766434434, -0.90138771133189033}},
    {{-2.6137056388801092, -0.096046464683561567, -2.3905620875658995}},
    {{-13.227411277760218, -1.9130998002016608e-06, -13.166786655943785}},
    {{-19.502063675441711, -21.457301106447183, -4.799682758417206e-10}},
    {{-4.7076482586433528, -4.7998464301796311, -0.0082650727952938655}},
    {{-2.3104405502441732, -0.62875534153164514, -0.76197244169203837}},
    {{-7.9132328418449935, -0.00066014540063516827, -7.3233804977568049}},
    {{-83.118817425046629, -9.0279220457479087e-37, -82.995326216581674}},
    {{-78.00449927345187, -79.9529005944391, -1.8918925180086226e-35}},
    {{-14.667954522898754, -14.696322940705825, -4.1444617191963891e-07}},
    {{-2.9996821476221998, -0.66043996598022492, -0.72696043441777269}},
    {{-23.331409772345644, -1.4305824544005314e-10, -22.667769257899081}},
    {{-319.99486502179252, 0, -319.86387416027031}},
}};
constexpr std::array<std::array<Scalar, 7>, 5> gammaQuantileReferences{{
    {{2.3979744032628815e-15, 6.7496979295584601e-09, 0.0026421771040933979,
      0.043673802352873402, 0.26062600197823266, 2.4338854221970312,
      5.6240667075188648}},
    {{0.00024417043217391432, 0.010050335853501437, 0.2876820724517809,
      std::numbers::ln2, (2.0 * std::numbers::ln2), 4.60517018598809,
      8.317766166719343}},
    {{0.02226151496152436, 0.14855474025326595, 0.96127876311477711,
      1.6783469900166612, 2.6926345288896951, 6.6383520679938108,
      10.784556029926584}},
    {{5.6011040887351085, 8.1811077738329008, 13.152053319179618,
      15.667929544317243, 18.486491063341564, 26.742885918117675,
      33.758888336672726}},
    {{39.750038067333598, 46.87040639438797, 58.437969571713388,
      63.66697707166383, 69.199127576001899, 84.066601533332459,
      95.670055489357978}},
}};
constexpr std::array<std::array<Scalar, 15>, 5> gammaSamplingBoundaries{{
    {{1.0299306498725738e-05, 0.00016480927382693132, 0.00083479418900803473,
      0.0026421771040933979, 0.0064703813603894465, 0.013492296746161083,
      0.025230350824095957, 0.043673802352873402, 0.071499485764413909,
      0.11249076514532307, 0.17237202214093084, 0.26062600197823266,
      0.39505182405993056, 0.61610918552991922, 1.0560707828941307}},
    {{0.064538521137571164, 0.13353139262452263, 0.20763936477824457,
      0.2876820724517809, 0.37469344944141059, 0.47000362924573558,
      0.57536414490356158, std::numbers::ln2, 0.82667857318446791,
      0.98082925301172652, 1.1631508098056809, (2.0 * std::numbers::ln2),
      1.6739764335716716, 2.0794415416798357, 2.7725887222397811}},
    {{0.40352656659662117, 0.60938106772307843, 0.78967138268482662,
      0.96127876311477711, 1.1315365576597125, 1.3051489040735951,
      1.4860654752261775, 1.6783469900166612, 1.8868416087461084,
      2.1180309497538765, 2.3814576978968796, 2.6926345288896951,
      3.0800972599190759, 3.6070235364701815, 4.4722849810795742}},
    {{10.362694467853112, 11.551861157185987, 12.419454709343102,
      13.152053319179618, 13.815331963859231, 14.442472799831238,
      15.054568388888477, 15.667929544317243, 16.297760548175727,
      16.960955422189286, 17.679501688538792, 18.486491063341564,
      19.439919331658412, 20.663896945532812, 22.536944382160403}},
    {{52.202612628465516, 54.927679916076585, 56.851152661886594,
      58.437969571713388, 59.847847677346579, 61.159330285347004,
      62.420550442284899, 63.66697707166383, 64.929894659345734,
      66.242282376428363, 67.645303031325994, 69.199127576001899,
      71.007201159246634, 73.287912747689745, 76.699073975746131}},
}};

void gammaAndChiSquareGrids() {
  constexpr std::array<Scalar, 5> shapes{0.25, 1.0, 2.0, 16.0, 64.0};
  constexpr std::array<Scalar, 5> multiples{0.125, 0.5, 1.0, 2.0, 8.0};
  constexpr Limits limits{64U, 4096U, 10000U};
  for (Index shapeIndex = 0U; shapeIndex < shapes.size(); ++shapeIndex) {
    const Scalar shape = shapes.at(shapeIndex);
    for (Index scaleIndex = 0U; scaleIndex < 4U; ++scaleIndex) {
      // The final scale is the chi-square law with the same gamma shape.
      const Scalar scale = scaleIndex == 3U ? 2.0 : scales.at(scaleIndex);
      const auto law =
          scaleIndex == 3U ? chiSquare(2.0 * shape) : gamma(shape, scale);
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      const auto below = evaluate(law.value(), -1.0, policy());
      const auto zero = evaluate(law.value(), 0.0, policy());
      const auto upper = evaluate(
          law.value(), std::numeric_limits<Scalar>::infinity(), policy());
      VSS_CHECK(below.hasValue() && zero.hasValue() && upper.hasValue());
      if (below && zero && upper) {
        VSS_CHECK(!below.value().on_support && below.value().cdf == 0.0);
        VSS_CHECK(zero.value().on_support && zero.value().cdf == 0.0);
        if (shape < 1.0) {
          VSS_CHECK(std::isinf(zero.value().density_or_mass));
        } else {
          const Scalar density = shape == 1.0 ? 1.0 / scale : 0.0;
          VSS_CHECK(probabilityMatches(zero.value().density_or_mass, density));
        }
        VSS_CHECK(upper.value().cdf == 1.0 && upper.value().survival == 0.0);
      }
      for (Index point = 0U; point < multiples.size(); ++point) {
        const Scalar x = shape * scale * multiples.at(point);
        const auto value = evaluate(law.value(), x, policy());
        VSS_CHECK(value.hasValue());
        if (!value) {
          continue;
        }
        const auto& ref =
            gammaLogReferences.at(shapeIndex * multiples.size() + point);
        const Scalar logDensity = ref.at(0U) - std::log(scale);
        VSS_CHECK(value.value().on_support);
        VSS_CHECK(logMatches(value.value().log_density_or_mass, logDensity));
        VSS_CHECK(logMatches(value.value().log_tails.log_cdf, ref.at(1U)));
        VSS_CHECK(logMatches(value.value().log_tails.log_survival, ref.at(2U)));
        VSS_CHECK(probabilityMatches(value.value().density_or_mass,
                                     std::exp(logDensity)));
        VSS_CHECK(probabilityMatches(value.value().cdf, std::exp(ref.at(1U))));
        VSS_CHECK(
            probabilityMatches(value.value().survival, std::exp(ref.at(2U))));
      }
      for (Index i = 0U; i < probabilities.size(); ++i) {
        const Scalar p = probabilities.at(i);
        const auto q = quantile(law.value(), p, policy());
        VSS_CHECK(q.hasValue());
        if (!q) {
          continue;
        }
        if (p == 0.0 || p == 1.0) {
          VSS_CHECK(p == 0.0 ? q.value() == 0.0 : std::isinf(q.value()));
          continue;
        }
        const Scalar ref = gammaQuantileReferences.at(shapeIndex).at(i - 1U);
        VSS_CHECK(std::abs(q.value() / scale - ref) <=
                  2.0e-8 * std::max(1.0, ref));
        const auto atQ = evaluate(law.value(), q.value(), policy());
        VSS_CHECK(atQ.hasValue());
        if (atQ) {
          VSS_CHECK(probabilityMatches(p < 0.5 ? atQ.value().cdf
                                               : atQ.value().survival,
                                       p < 0.5 ? p : 1.0 - p));
        }
      }
      const auto m = mean(law.value(), policy(), limits);
      const auto v = variance(law.value(), policy(), limits);
      VSS_CHECK(m.hasValue() && v.hasValue());
      if (m && v) {
        VSS_CHECK(probabilityMatches(m.value(), shape * scale));
        VSS_CHECK(probabilityMatches(v.value(), shape * scale * scale));
      }
    }
  }
  for (const Scalar invalid : {0.0, -1.0}) {
    const auto a = gamma(invalid, 1.0);
    const auto b = gamma(1.0, invalid);
    const auto c = chiSquare(invalid);
    VSS_CHECK(!a && !b && !c);
    VSS_CHECK(a.status().code() == ErrorCode::InvalidDomain);
    VSS_CHECK(b.status().code() == ErrorCode::InvalidDomain);
    VSS_CHECK(c.status().code() == ErrorCode::InvalidDomain);
  }
}

void laplaceGridConstructionAndEvaluation() {
  constexpr std::array<Scalar, 5> standardizedPoints{-1000.0, -8.0, 0.0, 8.0,
                                                     1000.0};
  for (const Scalar location : locations) {
    for (const Scalar scale : scales) {
      const auto law = laplace(location, scale);
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      checkRealLawEndpoints(law.value());
      for (const Scalar z : standardizedPoints) {
        const Scalar x = location + scale * z;
        const Scalar logDensity = laplaceLogDensity(z, scale);
        const Scalar logCdf = laplaceLogCdf(z);
        const Scalar logSurvival = laplaceLogSurvival(z);
        const auto value = evaluate(law.value(), x, policy());
        VSS_CHECK(value.hasValue());
        if (!value) {
          continue;
        }
        VSS_CHECK(value.value().on_support);
        VSS_CHECK(probabilityMatches(value.value().density_or_mass,
                                     std::exp(logDensity)));
        VSS_CHECK(logMatches(value.value().log_density_or_mass, logDensity));
        VSS_CHECK(probabilityMatches(value.value().cdf, std::exp(logCdf)));
        VSS_CHECK(
            probabilityMatches(value.value().survival, std::exp(logSurvival)));
        VSS_CHECK(logMatches(value.value().log_tails.log_cdf, logCdf));
        VSS_CHECK(
            logMatches(value.value().log_tails.log_survival, logSurvival));
      }
    }
  }

  for (const Scalar invalidScale : {0.0, -1.0}) {
    const auto invalid = laplace(0.0, invalidScale);
    VSS_CHECK(!invalid.hasValue());
    VSS_CHECK(invalid.status().code() == ErrorCode::InvalidDomain);
  }
}

void logisticGridConstructionAndEvaluation() {
  constexpr std::array<Scalar, 5> standardizedPoints{-1000.0, -8.0, 0.0, 8.0,
                                                     1000.0};
  for (const Scalar scale : scales) {
    const auto law = logistic(0.0, scale);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    checkRealLawEndpoints(law.value());
    for (const Scalar z : standardizedPoints) {
      const Scalar x = scale * z;
      const Scalar logDensity = logisticLogDensity(z, scale);
      const Scalar logCdf = logisticLogCdf(z);
      const Scalar logSurvival = logisticLogSurvival(z);
      const auto value = evaluate(law.value(), x, policy());
      VSS_CHECK(value.hasValue());
      if (!value) {
        continue;
      }
      VSS_CHECK(value.value().on_support);
      VSS_CHECK(probabilityMatches(value.value().density_or_mass,
                                   std::exp(logDensity)));
      VSS_CHECK(logMatches(value.value().log_density_or_mass, logDensity));
      VSS_CHECK(probabilityMatches(value.value().cdf, std::exp(logCdf)));
      VSS_CHECK(
          probabilityMatches(value.value().survival, std::exp(logSurvival)));
      VSS_CHECK(logMatches(value.value().log_tails.log_cdf, logCdf));
      VSS_CHECK(logMatches(value.value().log_tails.log_survival, logSurvival));
      const auto mirrored = evaluate(law.value(), -x, policy());
      VSS_CHECK(mirrored.hasValue());
      if (mirrored) {
        VSS_CHECK(
            probabilityMatches(value.value().cdf, mirrored.value().survival));
        VSS_CHECK(
            probabilityMatches(value.value().survival, mirrored.value().cdf));
        VSS_CHECK(logMatches(value.value().log_tails.log_cdf,
                             mirrored.value().log_tails.log_survival));
        VSS_CHECK(logMatches(value.value().log_tails.log_survival,
                             mirrored.value().log_tails.log_cdf));
      }
    }
  }

  for (const Scalar invalidScale : {0.0, -1.0}) {
    const auto invalid = logistic(0.0, invalidScale);
    VSS_CHECK(!invalid.hasValue());
    VSS_CHECK(invalid.status().code() == ErrorCode::InvalidDomain);
  }
}

void laplaceGridQuantilesAndMoments() {
  constexpr Scalar standardizedBracket = 2.0e-8;
  constexpr Limits limits{64U, 4096U, 10000U};
  for (const Scalar location : locations) {
    for (const Scalar scale : scales) {
      const auto law = laplace(location, scale);
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      for (const Scalar probability : probabilities) {
        const auto value = quantile(law.value(), probability, policy());
        VSS_CHECK(value.hasValue());
        if (!value) {
          continue;
        }
        if (probability == 0.0 || probability == 1.0) {
          VSS_CHECK(std::isinf(value.value()));
          VSS_CHECK((probability == 0.0 && value.value() < 0.0) ||
                    (probability == 1.0 && value.value() > 0.0));
          continue;
        }
        const Scalar expectedZ = laplaceQuantileStandardized(probability);
        const Scalar standardized = (value.value() - location) / scale;
        VSS_CHECK(standardized >= expectedZ - standardizedBracket);
        VSS_CHECK(standardized <= expectedZ + standardizedBracket);
        const auto atQuantile = evaluate(law.value(), value.value(), policy());
        VSS_CHECK(atQuantile.hasValue());
        if (atQuantile && probability != 0.5) {
          const Scalar actualSmallerLogTail =
              probability < 0.5 ? atQuantile.value().log_tails.log_cdf
                                : atQuantile.value().log_tails.log_survival;
          const Scalar expectedSmallerLogTail = probability < 0.5
                                                    ? std::log(probability)
                                                    : std::log1p(-probability);
          VSS_CHECK(logMatches(actualSmallerLogTail, expectedSmallerLogTail));
        }
      }

      const auto lawMean = mean(law.value(), policy(), limits);
      const auto lawVariance = variance(law.value(), policy(), limits);
      VSS_CHECK(lawMean.hasValue());
      VSS_CHECK(lawVariance.hasValue());
      if (lawMean) {
        VSS_CHECK(std::abs(lawMean.value() - location) <= 2.0e-12);
      }
      if (lawVariance) {
        const Scalar expectedVariance = 2.0 * scale * scale;
        VSS_CHECK(std::abs(lawVariance.value() - expectedVariance) <=
                  2.0e-12 * std::max(1.0, expectedVariance));
      }
    }
  }
}

void logisticGridQuantilesAndMoments() {
  constexpr Scalar standardizedBracket = 2.0e-8;
  constexpr Limits limits{64U, 4096U, 10000U};
  for (const Scalar scale : scales) {
    const auto law = logistic(0.0, scale);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    for (const Scalar probability : probabilities) {
      const auto value = quantile(law.value(), probability, policy());
      VSS_CHECK(value.hasValue());
      if (!value) {
        continue;
      }
      if (probability == 0.0 || probability == 1.0) {
        VSS_CHECK(std::isinf(value.value()));
        VSS_CHECK((probability == 0.0 && value.value() < 0.0) ||
                  (probability == 1.0 && value.value() > 0.0));
        continue;
      }
      const Scalar expectedZ = logisticQuantileStandardized(probability);
      const Scalar standardized = value.value() / scale;
      VSS_CHECK(standardized >= expectedZ - standardizedBracket);
      VSS_CHECK(standardized <= expectedZ + standardizedBracket);
      const auto atQuantile = evaluate(law.value(), value.value(), policy());
      VSS_CHECK(atQuantile.hasValue());
      if (atQuantile && probability != 0.5) {
        const Scalar actualSmallerLogTail =
            probability < 0.5 ? atQuantile.value().log_tails.log_cdf
                              : atQuantile.value().log_tails.log_survival;
        const Scalar expectedSmallerLogTail = probability < 0.5
                                                  ? std::log(probability)
                                                  : std::log1p(-probability);
        VSS_CHECK(logMatches(actualSmallerLogTail, expectedSmallerLogTail));
      }
    }

    const auto lawMean = mean(law.value(), policy(), limits);
    const auto lawVariance = variance(law.value(), policy(), limits);
    VSS_CHECK(lawMean.hasValue());
    VSS_CHECK(lawVariance.hasValue());
    if (lawMean) {
      VSS_CHECK(std::abs(lawMean.value()) <= 2.0e-12);
    }
    if (lawVariance) {
      const Scalar expectedVariance =
          std::numbers::pi * std::numbers::pi * scale * scale / 3.0;
      VSS_CHECK(std::abs(lawVariance.value() - expectedVariance) <=
                2.0e-12 * std::max(1.0, expectedVariance));
    }
  }
}

void laplaceAndLogisticMomentRangeStatuses() {
  constexpr Limits limits{16U, 1024U, 1000U};
  const Scalar max = std::numeric_limits<Scalar>::max();
  const auto largeLaplace = laplace(0.0, 0.9 * std::sqrt(max));
  const auto largeLogistic = logistic(0.0, std::sqrt(max / 2.0));
  VSS_CHECK(largeLaplace.hasValue());
  VSS_CHECK(largeLogistic.hasValue());
  if (largeLaplace) {
    const auto value = variance(largeLaplace.value(), policy(), limits);
    VSS_CHECK(!value.hasValue());
    VSS_CHECK(value.status().code() == ErrorCode::NonFiniteResult);
  }
  if (largeLogistic) {
    const auto value = variance(largeLogistic.value(), policy(), limits);
    VSS_CHECK(!value.hasValue());
    VSS_CHECK(value.status().code() == ErrorCode::NonFiniteResult);
  }
}

void sampleGridCell(const Distribution& law, std::uint64_t seed,
                    Scalar location, Scalar scale,
                    const std::array<Scalar, 15>& standardizedBoundaries,
                    const ReplayFixture* replayFixture = nullptr) {
  constexpr Index screenDraws = 4096U;
  constexpr Index binCount = 16U;
  constexpr Scalar familywiseAlpha = 0.001;
  // Conservative upper bound across all registered continuous grid cells.
  constexpr Scalar qualifiedCellCount = 256.0;
  constexpr Scalar referenceProbabilityError = 1.0e-8;
  const Scalar dkwDelta =
      std::sqrt(std::log(2.0 * qualifiedCellCount / familywiseAlpha) /
                (2.0 * static_cast<Scalar>(screenDraws)));
  const Scalar acceptanceDelta = dkwDelta + referenceProbabilityError;
  const ProbabilityPolicy samplingPolicy{
      {1.0e-13, 1.0e-13, 1000U, 10000U, std::nullopt}, 1U, 2.0e-9};
  Rng rng(seed);
  Rng replay(seed);
  Rng expectedState(seed);
  std::array<Index, binCount> counts{};
  for (Index drawIndex = 0U; drawIndex < screenDraws; ++drawIndex) {
    const auto draw = sample(law, rng, samplingPolicy);
    if (!draw) {
      std::cerr << "C059 sampling failure seed=" << seed
                << " draw=" << drawIndex
                << " code=" << static_cast<int>(draw.status().code())
                << " message=" << draw.status().message() << '\n';
      VSS_CHECK(draw.hasValue());
      return;
    }
    VSS_CHECK(draw.hasValue());
    if (!draw) {
      continue;
    }
    VSS_CHECK(std::isfinite(draw.value()));
    if (!std::isfinite(draw.value())) {
      continue;
    }
    const Scalar standardized = (draw.value() - location) / scale;
    const auto bin = static_cast<Index>(
        std::upper_bound(standardizedBoundaries.begin(),
                         standardizedBoundaries.end(), standardized) -
        standardizedBoundaries.begin());
    ++counts.at(bin);
    const auto replayDraw = sample(law, replay, samplingPolicy);
    VSS_CHECK(replayDraw.hasValue());
    if (replayDraw) {
      VSS_CHECK(draw.value() == replayDraw.value());
      if (replayFixture != nullptr && drawIndex < 4U) {
        VSS_CHECK(std::bit_cast<std::uint64_t>(draw.value()) ==
                  replayFixture->prefixBits.at(drawIndex));
      }
    }
  }

  // DKW bounds the whole empirical CDF for each cell simultaneously; the
  // union bound allocates familywise alpha across at most 256 qualified cells.
  // Including the 1e-8 reference allowance, alternatives separated from the
  // acceptance boundary by sqrt(log(100)/(2*N)) have at least 99% power.
  Index cumulativeCount = 0U;
  for (Index boundary = 0U; boundary < standardizedBoundaries.size();
       ++boundary) {
    cumulativeCount += counts.at(boundary);
    const Scalar empiricalCdf =
        static_cast<Scalar>(cumulativeCount) / screenDraws;
    const Scalar referenceCdf = static_cast<Scalar>(boundary + 1U) / binCount;
    VSS_CHECK(std::abs(empiricalCdf - referenceCdf) <= acceptanceDelta);
  }

  for (Index drawIndex = 0U; drawIndex < screenDraws; ++drawIndex) {
    static_cast<void>(expectedState.next());
  }
  const std::uint64_t nextWord = expectedState.next();
  VSS_CHECK(rng.next() == nextWord);
  VSS_CHECK(replay.next() == nextWord);
  if (replayFixture != nullptr) {
    VSS_CHECK(nextWord == replayFixture->nextWordAfterScreen);
  }
}

void gammaAndChiSquareSamplingGrids() {
  constexpr std::array<Scalar, 5> shapes{0.25, 1.0, 2.0, 16.0, 64.0};
  for (Index shapeIndex = 0U; shapeIndex < shapes.size(); ++shapeIndex) {
    for (Index scaleIndex = 0U; scaleIndex < 4U; ++scaleIndex) {
      const Scalar scale = scaleIndex == 3U ? 2.0 : scales.at(scaleIndex);
      const auto law = scaleIndex == 3U ? chiSquare(2.0 * shapes.at(shapeIndex))
                                        : gamma(shapes.at(shapeIndex), scale);
      VSS_CHECK(law.hasValue());
      if (law) {
        const auto seed =
            std::uint64_t{0x4D4F4D454E540000ULL} +
            static_cast<std::uint64_t>(shapeIndex * 4U + scaleIndex);
        sampleGridCell(law.value(), seed, 0.0, scale,
                       gammaSamplingBoundaries.at(shapeIndex));
      }
    }
  }
}

Scalar standardNormalCdf(Scalar x) {
  return 0.5 * std::erfc(-x / std::numbers::sqrt2);
}

Scalar standardNormalSurvival(Scalar x) {
  return 0.5 * std::erfc(x / std::numbers::sqrt2);
}

template <typename Cdf>
Scalar invertIndependentCdf(const Cdf& cdf, Scalar probability, Scalar lower,
                            Scalar upper) {
  for (Index iteration = 0U; iteration < 160U; ++iteration) {
    const Scalar middle = std::midpoint(lower, upper);
    if (cdf(middle) < probability) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  return std::midpoint(lower, upper);
}

template <typename Cdf, typename Survival, typename Density>
void checkContinuousQuantileGrid(const Distribution& law,
                                 const Cdf& referenceCdf,
                                 const Survival& referenceSurvival,
                                 const Density& referenceDensity, Scalar lower,
                                 Scalar upper) {
  for (const Scalar probability : probabilities) {
    const auto actual = quantile(law, probability, policy());
    VSS_CHECK(actual.hasValue());
    if (!actual) {
      continue;
    }
    if (probability == 0.0 || probability == 1.0) {
      VSS_CHECK(std::isinf(actual.value()));
      VSS_CHECK((probability == 0.0 && std::signbit(actual.value())) ||
                (probability == 1.0 && !std::signbit(actual.value())));
      continue;
    }
    const Scalar reference =
        invertIndependentCdf(referenceCdf, probability, lower, upper);
    const Scalar targetTail = std::min(probability, 1.0 - probability);
    const Scalar referenceTail = probability <= 0.5
                                     ? referenceCdf(actual.value())
                                     : referenceSurvival(actual.value());
    const auto evaluated = evaluate(law, actual.value(), policy());
    VSS_CHECK(evaluated.hasValue());
    if (evaluated) {
      const Scalar actualTail = probability <= 0.5 ? evaluated.value().cdf
                                                   : evaluated.value().survival;
      VSS_CHECK(probabilityMatches(actualTail, referenceTail));
      VSS_CHECK(probabilityMatches(actualTail, targetTail));
    }
    const Scalar density = referenceDensity(reference);
    const Scalar probabilityError = 2.0e-13 + 2.0e-11 * targetTail;
    const Scalar coordinateBound =
        std::max(1.0e-10, 2.0 * probabilityError / density) +
        1.0e-11 * std::abs(reference);
    VSS_CHECK(std::abs(actual.value() - reference) <= coordinateBound);
  }
}

void mixtureQuantileAndMomentGrids() {
  const auto left = normal(-8.0, 1.0);
  const auto right = normal(8.0, 1.0);
  const auto zeroWeight = normal(100.0, 0.5);
  VSS_CHECK(left.hasValue() && right.hasValue() && zeroWeight.hasValue());
  if (left && right && zeroWeight) {
    const std::array<WeightedLaw, 3> terms{
        {{left.value(), 0.3}, {right.value(), 0.7}, {zeroWeight.value(), 0.0}}};
    const auto law = mixture(terms, policy());
    VSS_CHECK(law.hasValue());
    if (law) {
      const auto cdf = [](Scalar x) {
        return 0.3 * standardNormalCdf(x + 8.0) +
               0.7 * standardNormalCdf(x - 8.0);
      };
      const auto survival = [](Scalar x) {
        return 0.3 * standardNormalSurvival(x + 8.0) +
               0.7 * standardNormalSurvival(x - 8.0);
      };
      const auto density = [](Scalar x) {
        return 0.3 * std::exp(normalLogDensity(x + 8.0, 1.0)) +
               0.7 * std::exp(normalLogDensity(x - 8.0, 1.0));
      };
      checkContinuousQuantileGrid(law.value(), cdf, survival, density, -20.0,
                                  20.0);
    }
  }

  const auto firstCoin = bernoulli(0.25);
  const auto secondCoin = bernoulli(0.75);
  VSS_CHECK(firstCoin.hasValue() && secondCoin.hasValue());
  if (firstCoin && secondCoin) {
    const std::array<WeightedLaw, 2> terms{
        {{firstCoin.value(), 0.25}, {secondCoin.value(), 0.75}}};
    const auto law = mixture(terms, policy());
    VSS_CHECK(law.hasValue());
    if (law) {
      constexpr Scalar massAtZero = 0.375;
      for (const Scalar probability :
           {0.0, 0.01, massAtZero, std::nextafter(massAtZero, 1.0), 0.5, 0.99,
            1.0}) {
        const auto actual = quantile(law.value(), probability, policy());
        const Scalar expected = probability <= massAtZero ? 0.0 : 1.0;
        VSS_CHECK(actual.hasValue());
        if (actual) {
          if (actual.value() != expected) {
            std::cerr << "mixture quantile p=" << std::setprecision(17)
                      << probability << " actual=" << actual.value()
                      << " expected=" << expected << '\n';
          }
          VSS_CHECK(actual.value() == expected);
          const auto at = evaluate(law.value(), expected, policy());
          VSS_CHECK(at.hasValue());
          if (at) {
            VSS_CHECK(at.value().cdf >= probability);
          }
          if (expected > 0.0) {
            const auto before = evaluate(law.value(), expected - 1.0, policy());
            VSS_CHECK(before.hasValue());
            if (before) {
              VSS_CHECK(before.value().cdf < probability);
            }
          }
        }
      }
    }
  }

  const auto normalA = normal(-1.0, 2.0);
  const auto normalB = normal(3.0, 0.5);
  const auto ignored = normal(0.0, 100.0);
  VSS_CHECK(normalA.hasValue() && normalB.hasValue() && ignored.hasValue());
  if (normalA && normalB && ignored) {
    const std::array<WeightedLaw, 3> terms{{{normalA.value(), 0.25},
                                            {normalB.value(), 0.75},
                                            {ignored.value(), 0.0}}};
    const auto law = mixture(terms, policy());
    VSS_CHECK(law.hasValue());
    if (law) {
      const auto actualMean = mean(law.value(), policy(), {16U, 1024U, 100U});
      const auto actualVariance =
          variance(law.value(), policy(), {16U, 1024U, 100U});
      VSS_CHECK(actualMean.hasValue() && actualVariance.hasValue());
      if (actualMean && actualVariance) {
        constexpr Scalar expectedMean = 2.0;
        constexpr Scalar expectedVariance = 4.1875;
        VSS_CHECK(std::abs(actualMean.value() - expectedMean) <= 1.0e-12);
        VSS_CHECK(std::abs(actualVariance.value() - expectedVariance) <=
                  1.0e-12);
      }
    }
  }

  // The mixture mean is not representable at this offset; the between-law
  // variance must use centered coordinates before rounding the mean.
  const auto narrowLeft = normal(1.0e16, 1.0);
  const auto narrowRight = normal(1.0e16 + 2.0, 1.0);
  VSS_CHECK(narrowLeft.hasValue() && narrowRight.hasValue());
  if (narrowLeft && narrowRight) {
    const std::array<WeightedLaw, 2> terms{
        {{narrowLeft.value(), 1.0}, {narrowRight.value(), 1.0}}};
    const auto law = mixture(terms, policy());
    VSS_CHECK(law.hasValue());
    if (law) {
      const auto spread = variance(law.value(), policy(), {16U, 1024U, 100U});
      VSS_CHECK(spread.hasValue());
      if (spread) {
        VSS_CHECK(std::abs(spread.value() - 2.0) <= 1.0e-14);
      }
    }
  }

  const auto boundaryT = studentT(2.0, 1.0, 1.0);
  const auto gaussian = normal(2.0, 1.0);
  VSS_CHECK(boundaryT.hasValue() && gaussian.hasValue());
  if (boundaryT && gaussian) {
    const std::array<WeightedLaw, 2> terms{
        {{boundaryT.value(), 0.5}, {gaussian.value(), 0.5}}};
    const auto law = mixture(terms, policy());
    VSS_CHECK(law.hasValue());
    if (law) {
      const auto actualMean = mean(law.value(), policy(), {16U, 1024U, 100U});
      VSS_CHECK(actualMean.hasValue());
      if (actualMean) {
        VSS_CHECK(std::abs(actualMean.value() - 1.5) <= 1.0e-12);
      }
      const auto actualVariance =
          variance(law.value(), policy(), {16U, 1024U, 100U});
      VSS_CHECK(!actualVariance.hasValue());
      VSS_CHECK(actualVariance.status().code() == ErrorCode::InvalidDomain);
    }
  }
}

void finiteConvolutionQuantileGrid() {
  const auto firstCoin = bernoulli(0.25);
  const auto secondCoin = bernoulli(0.75);
  VSS_CHECK(firstCoin.hasValue() && secondCoin.hasValue());
  if (firstCoin && secondCoin) {
    const std::array<Distribution, 2> terms{firstCoin.value(),
                                            secondCoin.value()};
    const auto law = finiteConvolution(terms, policy());
    VSS_CHECK(law.hasValue());
    if (law) {
      constexpr std::array<Scalar, 3> atomMasses{0.1875, 0.625, 0.1875};
      constexpr std::array<Scalar, 3> cdfAtAtoms{0.1875, 0.8125, 1.0};
      for (const Scalar probability :
           {0.0, 0.01, 0.1875, std::nextafter(0.1875, 1.0), 0.5, 0.8125,
            std::nextafter(0.8125, 1.0), 0.99, 1.0}) {
        const auto actual = quantile(law.value(), probability, policy());
        VSS_CHECK(actual.hasValue());
        if (!actual) {
          continue;
        }
        Index expected = 0U;
        while (expected + 1U < cdfAtAtoms.size() &&
               cdfAtAtoms.at(expected) < probability) {
          ++expected;
        }
        VSS_CHECK(actual.value() == static_cast<Scalar>(expected));
        const auto at =
            evaluate(law.value(), static_cast<Scalar>(expected), policy());
        VSS_CHECK(at.hasValue());
        if (at) {
          VSS_CHECK(at.value().density_or_mass == atomMasses.at(expected));
          VSS_CHECK(at.value().cdf == cdfAtAtoms.at(expected));
        }
        if (expected > 0U) {
          const auto before = evaluate(
              law.value(), static_cast<Scalar>(expected - 1U), policy());
          VSS_CHECK(before.hasValue());
          if (before) {
            VSS_CHECK(before.value().cdf < probability);
          }
        }
      }
    }
  }

  const auto gaussian = normal(0.0, 1.0);
  const auto coin = bernoulli(0.4);
  VSS_CHECK(gaussian.hasValue() && coin.hasValue());
  if (gaussian && coin) {
    const std::array<Distribution, 2> terms{gaussian.value(), coin.value()};
    const auto law = finiteConvolution(terms, policy());
    VSS_CHECK(law.hasValue());
    if (law) {
      const auto cdf = [](Scalar x) {
        return 0.6 * standardNormalCdf(x) + 0.4 * standardNormalCdf(x - 1.0);
      };
      const auto survival = [](Scalar x) {
        return 0.6 * standardNormalSurvival(x) +
               0.4 * standardNormalSurvival(x - 1.0);
      };
      const auto density = [](Scalar x) {
        return 0.6 * std::exp(normalLogDensity(x, 1.0)) +
               0.4 * std::exp(normalLogDensity(x - 1.0, 1.0));
      };
      checkContinuousQuantileGrid(law.value(), cdf, survival, density, -12.0,
                                  12.0);
    }
  }
}

void empiricalVarianceGrid() {
  const std::array<Scalar, 4> observations{-2.0, -2.0, 1.0, 5.0};
  const std::array<Scalar, 4> masses{1.0, 2.0, 3.0, 4.0};
  const auto observationView =
      ConstVectorView::create(observations, observations.size());
  const auto massView = ConstVectorView::create(masses, masses.size());
  VSS_CHECK(observationView.hasValue() && massView.hasValue());
  if (!observationView || !massView) {
    return;
  }
  const auto law =
      empirical(observationView.value(), massView.value(), {16U, 1024U, 100U});
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }

  long double totalMass = 0.0L;
  long double weightedTotal = 0.0L;
  for (Index index = 0U; index < observations.size(); ++index) {
    totalMass += masses.at(index);
    weightedTotal +=
        static_cast<long double>(masses.at(index)) * observations.at(index);
  }
  const long double center = weightedTotal / totalMass;
  long double centeredSquares = 0.0L;
  for (Index index = 0U; index < observations.size(); ++index) {
    const auto difference =
        static_cast<long double>(observations.at(index)) - center;
    centeredSquares +=
        static_cast<long double>(masses.at(index)) * difference * difference;
  }
  const auto expectedVariance =
      static_cast<Scalar>(centeredSquares / totalMass);
  VSS_CHECK(std::abs(expectedVariance - 8.61) <= 1.0e-14);
  const auto actual = variance(law.value(), policy(), {16U, 1024U, 100U});
  VSS_CHECK(actual.hasValue());
  if (actual) {
    VSS_CHECK(std::abs(actual.value() - expectedVariance) <= 1.0e-12);
  }

  std::array<Scalar, 4> transformed{};
  for (Index index = 0U; index < observations.size(); ++index) {
    transformed.at(index) = 3.0 * observations.at(index) - 7.0;
  }
  const auto transformedView =
      ConstVectorView::create(transformed, transformed.size());
  const auto transformedLaw =
      empirical(transformedView.value(), massView.value(), {16U, 1024U, 100U});
  VSS_CHECK(transformedLaw.hasValue());
  if (transformedLaw) {
    const auto transformedVariance =
        variance(transformedLaw.value(), policy(), {16U, 1024U, 100U});
    VSS_CHECK(transformedVariance.hasValue());
    if (transformedVariance) {
      VSS_CHECK(std::abs(transformedVariance.value() -
                         9.0 * expectedVariance) <= 1.0e-11);
    }
  }
  // The exact mean lies halfway between representable doubles. Centering on
  // the rounded public mean would incorrectly return variance 2 instead of 1.
  const std::array<Scalar, 2> adjacent{1.0e16, 1.0e16 + 2.0};
  const std::array<Scalar, 2> equalMasses{1.0, 1.0};
  const auto adjacentView = ConstVectorView::create(adjacent, adjacent.size());
  const auto equalView =
      ConstVectorView::create(equalMasses, equalMasses.size());
  VSS_CHECK(adjacentView.hasValue() && equalView.hasValue());
  if (adjacentView && equalView) {
    const auto narrow =
        empirical(adjacentView.value(), equalView.value(), {16U, 1024U, 100U});
    VSS_CHECK(narrow.hasValue());
    if (narrow) {
      const auto spread =
          variance(narrow.value(), policy(), {16U, 1024U, 100U});
      VSS_CHECK(spread.hasValue());
      if (spread) {
        VSS_CHECK(std::abs(spread.value() - 1.0) <= 1.0e-14);
      }
    }
  }

  const auto tooSmall =
      variance(law.value(), policy(), {16U, sizeof(Scalar) - 1U, 100U});
  VSS_CHECK(!tooSmall.hasValue());
  VSS_CHECK(tooSmall.status().code() == ErrorCode::ResourceLimit);
}

template <std::size_t N>
void discreteCompositeSampleScreen(const Distribution& law,
                                   const std::array<Scalar, N>& atoms,
                                   const std::array<Scalar, N>& masses,
                                   std::uint64_t seed,
                                   std::uint64_t nextWordAfterScreen) {
  constexpr Index draws = 4096U;
  // P07: conservative union bound over the full P08 maximum of 65536 bins.
  const Scalar delta =
      std::sqrt(std::log(2.0 * 65536.0 / 0.001) / (2.0 * draws));
  Rng rng(seed);
  Rng replay(seed);
  Rng expectedState(seed);
  std::array<Index, N> counts{};
  for (Index index = 0U; index < draws; ++index) {
    const auto value = sample(law, rng, policy());
    const auto repeated = sample(law, replay, policy());
    VSS_CHECK(value.hasValue() && repeated.hasValue());
    if (!value || !repeated) {
      return;
    }
    VSS_CHECK(std::bit_cast<std::uint64_t>(value.value()) ==
              std::bit_cast<std::uint64_t>(repeated.value()));
    const auto found = std::find(atoms.begin(), atoms.end(), value.value());
    VSS_CHECK(found != atoms.end());
    if (found != atoms.end()) {
      ++counts.at(static_cast<std::size_t>(found - atoms.begin()));
    }
    static_cast<void>(expectedState.next());
  }
  Scalar cumulativeObserved = 0.0;
  Scalar cumulativeExpected = 0.0;
  for (Index index = 0U; index < N; ++index) {
    cumulativeObserved += static_cast<Scalar>(counts.at(index)) / draws;
    cumulativeExpected += masses.at(index);
    VSS_CHECK(std::abs(cumulativeObserved - cumulativeExpected) <=
              delta + 1.0e-8);
  }
  const auto next = expectedState.next();
  VSS_CHECK(next == nextWordAfterScreen);
  VSS_CHECK(rng.next() == next && replay.next() == next);
}

void compositeSamplingGrids() {
  const auto first = bernoulli(0.25);
  const auto second = bernoulli(0.75);
  VSS_CHECK(first.hasValue() && second.hasValue());
  if (first && second) {
    const std::array<WeightedLaw, 2> terms{
        {{first.value(), 0.25}, {second.value(), 0.75}}};
    const auto mixed = mixture(terms, policy());
    VSS_CHECK(mixed.hasValue());
    if (mixed) {
      discreteCompositeSampleScreen(mixed.value(), std::array<Scalar, 2>{0, 1},
                                    std::array<Scalar, 2>{0.375, 0.625},
                                    0xEEFE7FCDC0F1BED2ULL,
                                    0xD415A8872CBB8436ULL);
    }
    const std::array<Distribution, 2> laws{first.value(), second.value()};
    const auto sum = finiteConvolution(laws, policy());
    VSS_CHECK(sum.hasValue());
    if (sum) {
      discreteCompositeSampleScreen(
          sum.value(), std::array<Scalar, 3>{0, 1, 2},
          std::array<Scalar, 3>{0.1875, 0.625, 0.1875}, 0x49BB50229753FACDULL,
          0x752182365245B95DULL);
    }
  }
  const std::array<Scalar, 4> atoms{-2, -2, 1, 5};
  const std::array<Scalar, 4> weights{1, 2, 3, 4};
  const auto values = ConstVectorView::create(atoms, atoms.size());
  const auto masses = ConstVectorView::create(weights, weights.size());
  VSS_CHECK(values.hasValue() && masses.hasValue());
  if (values && masses) {
    const auto law =
        empirical(values.value(), masses.value(), {16U, 1024U, 100U});
    VSS_CHECK(law.hasValue());
    if (law) {
      discreteCompositeSampleScreen(
          law.value(), std::array<Scalar, 3>{-2, 1, 5},
          std::array<Scalar, 3>{0.3, 0.3, 0.4}, 0xD4178EBB2B55957BULL,
          0x38FFBC57098AADAEULL);
    }
  }
}

// Full-size P08 qualification. The discrete bins are individual atoms;
// remaining bins are empty. These reference probabilities are computed from
// the input weights and independent Bernoulli product, never from evaluate().
template <std::size_t N>
void qualifyDiscreteComposite(const Distribution& law,
                              const std::array<Scalar, N>& atoms,
                              const std::array<Scalar, N>& probabilitiesAtAtoms,
                              std::uint64_t experimentId, Index wordsPerDraw) {
  constexpr Index draws = 131072U;
  constexpr Index maxExperiments = 4096U;
  constexpr Index bins = 16U;
  constexpr Scalar delta = 0.008444020861;
  constexpr Scalar referenceError = 1.0e-8;
  constexpr std::uint64_t rootSeed = 0x735B2D18C409A6EFULL;
  static_assert(N <= bins);
  VSS_CHECK(experimentId < maxExperiments);
  if (experimentId >= maxExperiments) {
    return;
  }
  Rng rng(rootSeed + experimentId);
  Rng replay(rootSeed + experimentId);
  Rng expectedState(rootSeed + experimentId);
  std::array<Index, bins> counts{};
  for (Index index = 0U; index < draws; ++index) {
    const auto value = sample(law, rng, policy());
    const auto repeated = sample(law, replay, policy());
    VSS_CHECK(value.hasValue() && repeated.hasValue());
    if (!value || !repeated) {
      return;
    }
    VSS_CHECK(std::bit_cast<std::uint64_t>(value.value()) ==
              std::bit_cast<std::uint64_t>(repeated.value()));
    const auto found = std::find(atoms.begin(), atoms.end(), value.value());
    VSS_CHECK(found != atoms.end());
    if (found != atoms.end()) {
      ++counts.at(static_cast<std::size_t>(found - atoms.begin()));
    }
    for (Index word = 0U; word < wordsPerDraw; ++word) {
      static_cast<void>(expectedState.next());
    }
  }
  for (Index bin = 0U; bin < bins; ++bin) {
    const Scalar reference = bin < N ? probabilitiesAtAtoms.at(bin) : 0.0;
    const Scalar observed = static_cast<Scalar>(counts.at(bin)) / draws;
    VSS_CHECK(std::abs(observed - reference) <= delta + referenceError);
  }
  const auto next = expectedState.next();
  VSS_CHECK(rng.next() == next && replay.next() == next);
  // A >= 0.02 error in any declared bin is detected with >= 0.99 power.
  VSS_CHECK(1.0 - std::exp(-2.0 * draws *
                           std::pow(0.02 - delta - referenceError, 2)) >=
            0.99);
}

void compositeP08Qualification() {
  const auto first = bernoulli(0.25);
  const auto second = bernoulli(0.75);
  VSS_CHECK(first.hasValue() && second.hasValue());
  if (first && second) {
    const std::array<WeightedLaw, 2> terms{
        {{first.value(), 0.25}, {second.value(), 0.75}}};
    const auto mixed = mixture(terms, policy());
    VSS_CHECK(mixed.hasValue());
    if (mixed) {
      constexpr Scalar massZero = 0.25 * 0.75 + 0.75 * 0.25;
      qualifyDiscreteComposite(mixed.value(), std::array<Scalar, 2>{0, 1},
                               std::array<Scalar, 2>{massZero, 1 - massZero},
                               0U, 1U);
    }
    const std::array<Distribution, 2> laws{first.value(), second.value()};
    const auto sum = finiteConvolution(laws, policy());
    VSS_CHECK(sum.hasValue());
    if (sum) {
      qualifyDiscreteComposite(sum.value(), std::array<Scalar, 3>{0, 1, 2},
                               std::array<Scalar, 3>{0.75 * 0.25,
                                                     0.75 * 0.75 + 0.25 * 0.25,
                                                     0.25 * 0.75},
                               1U, 1U);
    }
  }
  const std::array<Scalar, 4> atoms{-2, -2, 1, 5};
  const std::array<Scalar, 4> weights{1, 2, 3, 4};
  const auto values = ConstVectorView::create(atoms, atoms.size());
  const auto masses = ConstVectorView::create(weights, weights.size());
  VSS_CHECK(values.hasValue() && masses.hasValue());
  if (values && masses) {
    const auto law =
        empirical(values.value(), masses.value(), {16U, 1024U, 100U});
    VSS_CHECK(law.hasValue());
    if (law) {
      qualifyDiscreteComposite(
          law.value(), std::array<Scalar, 3>{-2, 1, 5},
          std::array<Scalar, 3>{3.0 / 10, 3.0 / 10, 4.0 / 10}, 2U, 1U);
    }
  }
}

void lognormalAndWeibullGrids() {
  constexpr Limits limits{16U, 1024U, 100U};
  const auto invalid = ErrorCode::InvalidDomain;
  VSS_CHECK(lognormal(0.0, 0.0).status().code() == invalid);
  VSS_CHECK(weibull(0.0, 1.0).status().code() == invalid);
  VSS_CHECK(weibull(1.0, 0.0).status().code() == invalid);
  for (const Scalar mu : {-2.0, 0.0, 2.0}) {
    for (const Scalar sigma : {0.25, 1.0, 2.0}) {
      const auto law = lognormal(mu, sigma);
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      for (const Scalar z : {-8.0, 0.0, 8.0}) {
        const Scalar x = std::exp(mu + sigma * z);
        const auto value = evaluate(law.value(), x, policy());
        VSS_CHECK(value.hasValue());
        if (!value) {
          continue;
        }
        const Scalar logDensity = -0.5 * z * z - std::log(sigma * x) -
                                  0.5 * std::log(2.0 * std::numbers::pi);
        VSS_CHECK(logMatches(value.value().log_density_or_mass, logDensity));
        VSS_CHECK(probabilityMatches(value.value().density_or_mass,
                                     std::exp(logDensity)));
        VSS_CHECK(probabilityMatches(value.value().cdf, standardNormalCdf(z)));
        VSS_CHECK(probabilityMatches(value.value().survival,
                                     standardNormalSurvival(z)));
      }
      const auto zero = evaluate(law.value(), 0.0, policy());
      VSS_CHECK(zero.hasValue());
      if (zero) {
        VSS_CHECK(zero.value().cdf == 0.0 && zero.value().survival == 1.0);
      }
      for (const Scalar p : probabilities) {
        const auto q = quantile(law.value(), p, policy());
        VSS_CHECK(q.hasValue());
        if (!q) {
          continue;
        }
        if (p == 0.0) {
          VSS_CHECK(q.value() == 0.0);
          continue;
        }
        if (p == 1.0) {
          VSS_CHECK(q.value() == std::numeric_limits<Scalar>::infinity());
          continue;
        }
        const Scalar z = (std::log(q.value()) - mu) / sigma;
        VSS_CHECK(probabilityMatches(standardNormalCdf(z), p));
      }
      const auto m = mean(law.value(), policy(), limits);
      const auto v = variance(law.value(), policy(), limits);
      VSS_CHECK(m.hasValue() && v.hasValue());
      const Scalar expectedMean = std::exp(mu + 0.5 * sigma * sigma);
      const Scalar expectedVariance =
          std::expm1(sigma * sigma) * std::exp(2.0 * mu + sigma * sigma);
      if (m && v) {
        VSS_CHECK(probabilityMatches(m.value(), expectedMean));
        VSS_CHECK(probabilityMatches(v.value(), expectedVariance));
      }
      // Independently transform standard-normal reference quantiles.
      auto boundaries = normalSixteenthQuantiles;
      for (auto& boundary : boundaries) {
        boundary = std::exp(mu + sigma * boundary);
      }
      const auto seed =
          std::uint64_t{0x4C4F474E4F524D00ULL} +
          static_cast<std::uint64_t>((mu + 2.0) * 3.0 + sigma * 4.0);
      sampleGridCell(law.value(), seed, 0.0, 1.0, boundaries);
    }
  }
  for (const Scalar shape : {0.25, 1.0, 2.0, 8.0}) {
    for (const Scalar scale : scales) {
      const auto law = weibull(shape, scale);
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      for (const Scalar z : {0.000001, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0}) {
        const auto value = evaluate(law.value(), scale * z, policy());
        VSS_CHECK(value.hasValue());
        if (!value) {
          continue;
        }
        const Scalar hazard = std::pow(z, shape);
        const Scalar logDensity =
            std::log(shape / scale) + (shape - 1.0) * std::log(z) - hazard;
        // The fixed log tolerance applies to log probabilities in [-1e4,0].
        // Beyond that interval allow the rounding error of the large hazard.
        const Scalar logTolerance = std::max(
            2.0e-9, 32.0 * std::numeric_limits<Scalar>::epsilon() * hazard);
        VSS_CHECK(std::abs(value.value().log_density_or_mass - logDensity) <=
                  logTolerance);
        VSS_CHECK(probabilityMatches(value.value().cdf, -std::expm1(-hazard)));
        VSS_CHECK(
            probabilityMatches(value.value().survival, std::exp(-hazard)));
      }
      const auto zero = evaluate(law.value(), 0.0, policy());
      VSS_CHECK(zero.hasValue());
      if (zero) {
        VSS_CHECK(zero.value().cdf == 0.0 && zero.value().survival == 1.0);
        Scalar density = 0.0;
        if (shape < 1.0) {
          density = std::numeric_limits<Scalar>::infinity();
        } else if (shape == 1.0) {
          density = 1.0 / scale;
        }
        VSS_CHECK(zero.value().density_or_mass == density);
      }
      for (const Scalar p : probabilities) {
        const auto q = quantile(law.value(), p, policy());
        VSS_CHECK(q.hasValue());
        if (!q) {
          continue;
        }
        if (p == 1.0) {
          VSS_CHECK(q.value() == std::numeric_limits<Scalar>::infinity());
          continue;
        }
        const Scalar expected = scale * std::pow(-std::log1p(-p), 1.0 / shape);
        // The inverse is bracketed in coordinate space. Near zero its
        // coordinate error must be conditioned on the local density.
        const Scalar density =
            expected == 0.0
                ? 1.0
                : shape / scale * std::pow(expected / scale, shape - 1.0) *
                      std::exp(-std::pow(expected / scale, shape));
        const Scalar bound =
            1.0e-12 * scale + 2.0 * (2.0e-13 + 2.0e-11 * p) / density;
        VSS_CHECK(std::abs(q.value() - expected) <= bound);
        VSS_CHECK(probabilityMatches(
            -std::expm1(-std::pow(q.value() / scale, shape)), p));
      }
      const auto m = mean(law.value(), policy(), limits);
      const auto v = variance(law.value(), policy(), limits);
      VSS_CHECK(m.hasValue() && v.hasValue());
      const Scalar first = scale * std::tgamma(1.0 + 1.0 / shape);
      const Scalar second = scale * scale * std::tgamma(1.0 + 2.0 / shape);
      if (m && v) {
        VSS_CHECK(probabilityMatches(m.value(), first));
        VSS_CHECK(probabilityMatches(v.value(), second - first * first));
      }
      std::array<Scalar, 15> boundaries{};
      for (Index i = 0U; i < boundaries.size(); ++i) {
        const Scalar p = static_cast<Scalar>(i + 1U) / 16.0;
        boundaries.at(i) = scale * std::pow(-std::log1p(-p), 1.0 / shape);
      }
      const auto seed = std::uint64_t{0x57454942554C4C00ULL} +
                        static_cast<std::uint64_t>(shape * 16.0 + scale * 4.0);
      sampleGridCell(law.value(), seed, 0.0, 1.0, boundaries);
    }
  }
}

// Independent SciPy 1.16.3 beta references.
struct BetaReference final {
  std::array<Scalar, 7> quantiles;
  std::array<Scalar, 15> bins;
  std::array<Scalar, 3> cdf;
  std::array<Scalar, 3> survival;
};
constexpr std::array<BetaReference, 16> betaReferences{{
    BetaReference{
        {4.1982577443195648e-14, 1.1817044170221843e-07, 0.044910139437772591,
         0.5, 0.95508986056222744, 0.99999988182955835, 0.99999999999995803},
        {0.00018029429100060337, 0.0028800337819099658, 0.014478334670469288,
         0.044910139437772591, 0.10547571764367196, 0.20431172456311783,
         0.34041835940464155, 0.5, 0.65958164059535851, 0.79568827543688214,
         0.89452428235632808, 0.95508986056222744, 0.98552166532953067,
         0.99711996621809007, 0.99981970570899936},
        {0.39775677831735595, 0.5, 0.60224322168264433},
        {0.60224322168264421, 0.5, 0.39775677831735584}},
    BetaReference{
        {3.5527136788005009e-15, 1e-08, 0.00390625, 0.062499999999999924,
         0.31640625000000006, 0.96059600999999994, 0.99902379506966454},
        {1.52587890625e-05, 0.000244140625, 0.0012359619140625, 0.00390625,
         0.0095367431640625, 0.019775390625, 0.0366363525390625,
         0.062499999999999924, 0.10011291503906253, 0.15258789062499997,
         0.2234039306640625, 0.31640625000000006, 0.4358062744140625,
         0.586181640625, 0.7724761962890625},
        {0.70710678118654757, 0.8408964152537145, 0.93060485910209956},
        {0.29289321881345248, 0.15910358474628547, 0.069395140897900401}},
    BetaReference{
        {1.4551915228366882e-15, 4.0960000134217755e-09, 0.001602052270565276,
         0.026142469951341993, 0.14589803375031535, 0.76314044760783561,
         0.96086263481146994},
        {6.2500312502539125e-06, 0.00010000800104016323, 0.00050645516629348262,
         0.001602052270565276, 0.0039185194026560861, 0.0081530478241703171,
         0.01518999939625937, 0.026142469951341993, 0.04242814072214561,
         0.065906866464184227, 0.09913818064874956, 0.14589803375031535,
         0.21234500879025611, 0.31021271824857372, 0.46932452448831741},
        {0.83968930265902519, 0.94600846716042875, 0.98876766279598083},
        {0.16031069734097481, 0.053991532839571137, 0.011232337204019177}},
    BetaReference{
        {1.5344582560578189e-16, 4.3191160412591931e-10, 0.00016905795072201944,
         0.00279075943788818, 0.01653855279870722, 0.14418011009457873,
         0.30206175945933506},
        {6.5905001481879923e-07, 1.0546051355277048e-05, 5.3416854003019978e-05,
         0.00016905795072201944, 0.00041395215728567367, 0.00086299485352390982,
         0.0016131765143052449, 0.00279075943788818, 0.0045647434085393304,
         0.0071723097311995263, 0.010969197292877366, 0.01653855279870722,
         0.024961183950670349, 0.03865465820363008, 0.065336399823338318},
        {0.99913016125568344, 0.99999915593670696, 0.99999999999023903},
        {0.00086983874431657057, 8.4406329298933769e-07,
         9.7607201932961238e-12}},
    BetaReference{
        {0.00097620493033545586, 0.039403989999999993, 0.68359375,
         0.93750000000000011, 0.99609375, 0.99999998999999995,
         0.99999999999999645},
        {0.22752380371093747, 0.413818359375, (36975.0 / 65536.0), 0.68359375,
         0.7765960693359375, 0.847412109375, 0.8998870849609375,
         0.93750000000000011, 0.9633636474609375, 0.980224609375,
         0.9904632568359375, 0.99609375, 0.9987640380859375, 0.999755859375,
         0.9999847412109375},
        {0.069395140897900401, 0.15910358474628544, 0.29289321881345248},
        {0.93060485910209956, 0.8408964152537145, 0.70710678118654757}},
    BetaReference{{0.000244140625, 0.01, 0.25, 0.5, 0.75, 0.98999999999999999,
                   0.999755859375},
                  {0.0625, 0.125, 0.1875, 0.25, 0.3125, 0.375, 0.4375, 0.5,
                   0.5625, 0.625, 0.6875, 0.75, 0.8125, 0.875, 0.9375},
                  {0.25, 0.5, 0.75},
                  {0.75, 0.5, 0.25}},
    BetaReference{
        {0.00012207776399023043, 0.0050125628933800443, 0.13397459621556135,
         0.29289321881345259, 0.5, 0.90000000000000002, 0.984375},
        {0.031754163448145772, 0.064585653306514654, 0.098612181134002691,
         0.13397459621556135, 0.17084380241115005, 0.20943058495790517, 0.25,
         0.29289321881345259, 0.33856217223385232, 0.38762756430420553,
         0.44098300562505255, 0.5, 0.5669872981077807, 0.64644660940672627,
         0.75},
        {0.4375, 0.75, 0.9375},
        {0.5625, 0.25, 0.0625}},
    BetaReference{
        {1.5260535567712089e-05, 0.00062794874845210099, 0.017819451444741029,
         0.042396719301426369, 0.082995956795328771, 0.25010579066754418,
         0.40539644249863949},
        {0.0040255333015756685, 0.0083109832635872172, 0.012893616147352068,
         0.017819451444741029, 0.02314625928798781, 0.028947968675064745,
         0.035321370039690575, 0.042396719301426369, 0.050355344140468411,
         0.059460684465159307, 0.07011738907422789, 0.082995956795328771,
         0.099336465817845609, 0.12187391981335026, 0.15910358474628544},
        {0.98997740424238145, 0.9999847412109375, 0.99999999976716936},
        {0.010022595757618546, 1.52587890625e-05, 2.3283064365386963e-10}},
    BetaReference{
        {0.039137365188530053, 0.23685955239216419, 0.85410196624968471,
         0.97385753004865805, 0.99839794772943469, 0.99999999590400002,
         0.99999999999999856},
        {0.53067547551168259, 0.68978728175142634, 0.78765499120974392,
         0.85410196624968471, 0.90086181935125043, 0.9340931335358158,
         0.95757185927785438, 0.97385753004865805, 0.98481000060374058,
         0.99184695217582963, 0.99608148059734392, 0.99839794772943469,
         0.99949354483370656, 0.99989999199895985, 0.99999374996874979},
        {0.011232337204019173, 0.053991532839571109, 0.16031069734097475},
        {0.98876766279598083, 0.94600846716042886, 0.83968930265902519}},
    BetaReference{
        {0.015625, 0.10000000000000001, 0.5, 0.70710678118654746,
         0.86602540378443871, 0.99498743710661997, 0.9998779222360098},
        {0.25, 0.35355339059327379, 0.4330127018922193, 0.5,
         0.55901699437494745, 0.61237243569579447, 0.66143782776614768,
         0.70710678118654746, 0.75, 0.79056941504209477, 0.82915619758884995,
         0.86602540378443871, 0.90138781886599728, 0.93541434669348533,
         0.96824583655185426},
        {0.0625, 0.25, 0.5625},
        {0.9375, 0.75, 0.4375}},
    BetaReference{
        {0.0090484306034941692, 0.058903135778195254, 0.3263518223330697, 0.5,
         0.6736481776669303, 0.94109686422180472, 0.99095156939650586},
        {0.1522734244921142, 0.22106265083423771, 0.27685089890540826,
         0.3263518223330697, 0.37221806404588292, 0.41587279910948621,
         0.45823620665171777, 0.5, 0.54176379334828217, 0.58412720089051384,
         0.62778193595411702, 0.6736481776669303, 0.72314910109459174,
         0.77893734916576229, 0.84772657550788577},
        {0.15625, 0.5, 0.84375},
        {0.84375, 0.5, 0.15625}},
    BetaReference{
        {0.0013488966333535209, 0.0089672117059981116, 0.056628075382895368,
         0.096781601681452029, 0.15069107500964207, 0.33163329732253399,
         0.48055157094657763},
        {0.024171967396014467, 0.036278188390560837, 0.046758170846027014,
         0.056628075382895368, 0.066319870250959978, 0.076100608376665185,
         0.086184388133571627, 0.096781601681452029, 0.10813423327340135,
         0.12055667422702224, 0.13450160413381831, 0.15069107500964207,
         0.17042888624680422, 0.19654071255091199, 0.23765636244645016},
        {0.94988702121190727, 0.9998626708984375, 0.99999999697320163},
        {0.050112978788092732, 0.0001373291015625, 3.0267983675003052e-09}},
    BetaReference{
        {0.69793824054066489, 0.85581988990542124, 0.9834614472012928,
         0.9972092405621118, 0.99983094204927803, 0.99999999956808838,
         0.99999999999999989},
        {0.93466360017666172, 0.96134534179636988, 0.97503881604932963,
         0.9834614472012928, 0.98903080270712262, 0.99282769026880047,
         0.9954352565914607, 0.9972092405621118, 0.99838682348569474,
         0.99913700514647608, 0.99958604784271432, 0.99983094204927803,
         0.99994658314599694, 0.99998945394864469, 0.99999934094998522},
        {9.7607201932961108e-12, 8.4406329298933621e-07,
         0.00086983874431657078},
        {0.99999999999023925, 0.99999915593670696, 0.99913016125568344}},
    BetaReference{
        {0.59460355750136051, 0.74989420933245587, 0.91700404320467122,
         0.95760328069857359, 0.98218054855525894, 0.99937205125154793,
         0.99998473946443234},
        {0.8408964152537145, 0.87812608018664973, 0.90066353418215439,
         0.91700404320467122, 0.92988261092577207, 0.94053931553484071,
         0.94964465585953162, 0.95760328069857359, 0.9646786299603094,
         0.97105203132493523, 0.97685374071201214, 0.98218054855525894,
         0.98710638385264793, 0.99168901673641274, 0.99597446669842438},
        {2.3283064365386963e-10, 1.52587890625e-05, 0.01002259575761855},
        {0.99999999976716936, 0.9999847412109375, 0.98997740424238145}},
    BetaReference{
        {0.51944842905342237, 0.66836670267746601, 0.84930892499035793,
         0.903218398318548, 0.94337192461710462, 0.99103278829400188,
         0.99865110336664653},
        {0.76234363755354984, 0.80345928744908801, 0.82957111375319581,
         0.84930892499035793, 0.86549839586618171, 0.87944332577297779,
         0.89186576672659867, 0.903218398318548, 0.91381561186642835,
         0.92389939162333479, 0.93368012974904002, 0.94337192461710462,
         0.95324182915397304, 0.96372181160943915, 0.97582803260398554},
        {3.0267983675003052e-09, 0.0001373291015625, 0.050112978788092732},
        {0.99999999697320163, 0.9998626708984375, 0.94988702121190727}},
    BetaReference{
        {0.21712093912618557, 0.30137562089861697, 0.44013229005379845, 0.5,
         0.5598677099462015, 0.69862437910138309, 0.78287906087381443},
        {0.36585772984260945, 0.39859467850772434, 0.42146396870901781,
         0.44013229005379845, 0.45654170952028272, 0.47163805080294791,
         0.48598929125843066, 0.5, 0.51401070874156929, 0.52836194919705215,
         0.54345829047971728, 0.5598677099462015, 0.57853603129098219,
         0.60140532149227566, 0.63414227015739055},
        {0.0013016253995430695, 0.5, 0.99869837460045696},
        {0.99869837460045696, 0.5, 0.0013016253995430695}},
}};

void betaGridConstructionEvaluationAndMoments() {
  constexpr std::array<Scalar, 4> shapes{0.25, 1.0, 2.0, 16.0};
  constexpr std::array<Scalar, 7> targets{
      1.0 / 4096.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 1.0 / 4096.0};
  constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 100U};
  VSS_CHECK(beta(0.0, 1.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(beta(1.0, -1.0).status().code() == ErrorCode::InvalidDomain);
  for (Index ai = 0U; ai < shapes.size(); ++ai) {
    for (Index bi = 0U; bi < shapes.size(); ++bi) {
      const Scalar a = shapes.at(ai);
      const Scalar b = shapes.at(bi);
      const auto& ref = betaReferences.at((ai * shapes.size()) + bi);
      const auto law = beta(a, b);
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      const Scalar logNorm =
          std::lgamma(a + b) - (std::lgamma(a) + std::lgamma(b));
      constexpr std::array<Scalar, 3> coordinates{0.25, 0.5, 0.75};
      for (Index i = 0U; i < coordinates.size(); ++i) {
        const Scalar x = coordinates.at(i);
        const auto value = evaluate(law.value(), x, policy());
        VSS_CHECK(value.hasValue());
        if (!value) {
          continue;
        }
        const Scalar logDensity =
            logNorm + ((a - 1.0) * std::log(x)) + ((b - 1.0) * std::log1p(-x));
        VSS_CHECK(logMatches(value.value().log_density_or_mass, logDensity));
        VSS_CHECK(probabilityMatches(value.value().density_or_mass,
                                     std::exp(logDensity)));
        VSS_CHECK(probabilityMatches(value.value().cdf, ref.cdf.at(i)));
        VSS_CHECK(
            probabilityMatches(value.value().survival, ref.survival.at(i)));
      }
      const auto zero = evaluate(law.value(), 0.0, policy());
      const auto one = evaluate(law.value(), 1.0, policy());
      VSS_CHECK(zero.hasValue() && one.hasValue());
      if (zero && one) {
        VSS_CHECK(zero.value().cdf == 0.0 && zero.value().survival == 1.0);
        VSS_CHECK(one.value().cdf == 1.0 && one.value().survival == 0.0);
        const auto endpointDensity = [logNorm](Scalar shape) {
          if (shape < 1.0) {
            return std::numeric_limits<Scalar>::infinity();
          }
          if (shape == 1.0) {
            return std::exp(logNorm);
          }
          return 0.0;
        };
        const auto checkEndpointDensity = [&](Scalar actual, Scalar shape) {
          const Scalar expected = endpointDensity(shape);
          if (std::isinf(expected) || expected == 0.0) {
            VSS_CHECK(actual == expected);
          } else {
            VSS_CHECK(probabilityMatches(actual, expected));
          }
        };
        checkEndpointDensity(zero.value().density_or_mass, a);
        checkEndpointDensity(one.value().density_or_mass, b);
      }
      for (const Scalar x :
           {std::nextafter(0.0, 1.0), std::nextafter(1.0, 0.0)}) {
        const auto value = evaluate(law.value(), x, policy());
        VSS_CHECK(value.hasValue());
        if (value) {
          const Scalar logDensity = logNorm + ((a - 1.0) * std::log(x)) +
                                    ((b - 1.0) * std::log1p(-x));
          VSS_CHECK(logMatches(value.value().log_density_or_mass, logDensity));
        }
      }
      for (Index i = 0U; i < targets.size(); ++i) {
        const auto q = quantile(law.value(), targets.at(i), policy());
        VSS_CHECK(q.hasValue());
        if (q) {
          const Scalar expected = ref.quantiles.at(i);
          const Scalar density =
              std::exp(logNorm + ((a - 1.0) * std::log(expected)) +
                       ((b - 1.0) * std::log1p(-expected)));
          const Scalar bound =
              1.0e-12 +
              ((2.0 * (2.0e-13 + (2.0e-11 * targets.at(i)))) / density);
          VSS_CHECK(std::abs(q.value() - expected) <= bound);
        }
      }
      const auto lower = quantile(law.value(), 0.0, policy());
      const auto upper = quantile(law.value(), 1.0, policy());
      VSS_CHECK(lower.hasValue() && upper.hasValue());
      if (lower && upper) {
        VSS_CHECK(lower.value() == 0.0 && upper.value() == 1.0);
      }
      const auto m = mean(law.value(), policy(), limits);
      const auto v = variance(law.value(), policy(), limits);
      VSS_CHECK(m.hasValue() && v.hasValue());
      if (m && v) {
        const Scalar total = a + b;
        VSS_CHECK(probabilityMatches(m.value(), a / total));
        VSS_CHECK(probabilityMatches(
            v.value(), (a * b) / ((total * total) * (total + 1.0))));
      }
      sampleGridCell(law.value(), (0x4245544100000000ULL + (ai * 4U)) + bi, 0.0,
                     1.0, ref.bins);
    }
  }
}

void normalAndStudentSamplingGrids() {
  for (const NormalSampleSeed& entry : normalSampleSeeds) {
    const auto law = normal(entry.location, entry.scale);
    VSS_CHECK(law.hasValue());
    if (law) {
      sampleGridCell(law.value(), entry.seed, entry.location, entry.scale,
                     normalSixteenthQuantiles,
                     entry.seed == normalSampleSeeds.at(4U).seed
                         ? &normalReplayFixture
                         : nullptr);
    }
  }
  for (const StudentSampleSeed& entry : studentSampleSeeds) {
    const auto law = studentT(entry.nu, entry.location, entry.scale);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    const auto* const nu =
        std::find(degreesOfFreedom.begin(), degreesOfFreedom.end(), entry.nu);
    VSS_CHECK(nu != degreesOfFreedom.end());
    if (nu != degreesOfFreedom.end()) {
      const auto nuIndex =
          static_cast<std::size_t>(std::distance(degreesOfFreedom.begin(), nu));
      sampleGridCell(law.value(), entry.seed, entry.location, entry.scale,
                     studentTSixteenthQuantiles.at(nuIndex),
                     entry.seed == studentSampleSeeds.at(4U).seed
                         ? &studentReplayFixture
                         : nullptr);
    }
  }
}

void laplaceAndLogisticSamplingGrids() {
  const auto laplaceBoundaries = laplaceSixteenthQuantiles();
  for (const LaplaceSampleSeed& entry : laplaceSampleSeeds) {
    const auto law = laplace(entry.location, entry.scale);
    VSS_CHECK(law.hasValue());
    if (law) {
      sampleGridCell(law.value(), entry.seed, entry.location, entry.scale,
                     laplaceBoundaries,
                     entry.seed == laplaceSampleSeeds.at(4U).seed
                         ? &laplaceReplayFixture
                         : nullptr);
    }
  }
  const auto logisticBoundaries = logisticSixteenthQuantiles();
  for (const LogisticSampleSeed& entry : logisticSampleSeeds) {
    const auto law = logistic(0.0, entry.scale);
    VSS_CHECK(law.hasValue());
    if (law) {
      sampleGridCell(
          law.value(), entry.seed, 0.0, entry.scale, logisticBoundaries,
          entry.seed == logisticSampleSeeds.at(1U).seed ? &logisticReplayFixture
                                                        : nullptr);
    }
  }
}

} // namespace

namespace {
void boundedLawGrids() {
  constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 100U};
  const auto invalid = ErrorCode::InvalidDomain;
  VSS_CHECK(uniform(1.0, 1.0).status().code() == invalid);
  VSS_CHECK(uniform(2.0, 1.0).status().code() == invalid);
  VSS_CHECK(triangular(0.0, -1.0, 2.0).status().code() == invalid);
  VSS_CHECK(triangular(0.0, 3.0, 2.0).status().code() == invalid);
  VSS_CHECK(triangular(0.0, 0.0, 0.0).status().code() == invalid);
  for (const Scalar lower : {-2.0, 0.0, 3.0}) {
    for (const Scalar width : {0.25, 1.0, 4.0}) {
      const Scalar upper = lower + width;
      const auto u = uniform(lower, upper);
      VSS_CHECK(u.hasValue());
      if (u) {
        const auto m = mean(u.value(), policy(), limits);
        const auto v = variance(u.value(), policy(), limits);
        VSS_CHECK(m.hasValue() && v.hasValue());
        if (m && v) {
          VSS_CHECK(std::abs(m.value() - (lower + width / 2.0)) <= 1.0e-12);
          VSS_CHECK(probabilityMatches(v.value(), width * width / 12.0));
        }
        for (const Scalar z : {-0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25}) {
          const auto e = evaluate(u.value(), lower + width * z, policy());
          VSS_CHECK(e.hasValue());
          if (e) {
            const Scalar cdf = std::clamp(z, 0.0, 1.0);
            VSS_CHECK(probabilityMatches(e.value().cdf, cdf));
            VSS_CHECK(probabilityMatches(e.value().survival, 1.0 - cdf));
            if (z > 0.0 && z < 1.0) {
              VSS_CHECK(
                  probabilityMatches(e.value().density_or_mass, 1.0 / width));
            }
          }
        }
        std::array<Scalar, 15> boundaries{};
        for (Index i = 0U; i < boundaries.size(); ++i) {
          boundaries.at(i) = lower + width * static_cast<Scalar>(i + 1U) / 16.0;
        }
        const auto seed =
            std::uint64_t{0x554E49464F524D00ULL} +
            static_cast<std::uint64_t>((lower + 2.0) * 16.0 + width * 4.0);
        sampleGridCell(u.value(), seed, 0.0, 1.0, boundaries);
        for (const Scalar p : probabilities) {
          const auto q = quantile(u.value(), p, policy());
          VSS_CHECK(q.hasValue());
          if (q) {
            VSS_CHECK(std::abs(q.value() - (lower + width * p)) <= 1.0e-12);
          }
        }
      }
      for (const Scalar fraction : {0.0, 0.25, 0.5, 1.0}) {
        const auto t = triangular(lower, lower + width * fraction, upper);
        VSS_CHECK(t.hasValue());
        if (!t) {
          continue;
        }
        const auto m = mean(t.value(), policy(), limits);
        const auto v = variance(t.value(), policy(), limits);
        VSS_CHECK(m.hasValue() && v.hasValue());
        if (m && v) {
          VSS_CHECK(std::abs(m.value() - (lower + width * (1.0 + fraction) /
                                                      3.0)) <= 1.0e-12);
          VSS_CHECK(probabilityMatches(v.value(),
                                       (1.0 + fraction * fraction - fraction) *
                                           width * width / 18.0));
        }
        for (const Scalar z : {-0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25}) {
          Scalar cdf = std::clamp(z, 0.0, 1.0);
          Scalar density = 0.0;
          if (z > 0.0 && z < 1.0) {
            if (z < fraction) {
              cdf = z * z / fraction;
              density = 2.0 * z / (width * fraction);
            } else {
              cdf = 1.0 - (1.0 - z) * (1.0 - z) / (1.0 - fraction);
              density = 2.0 * (1.0 - z) / (width * (1.0 - fraction));
            }
          }
          const auto e = evaluate(t.value(), lower + width * z, policy());
          VSS_CHECK(e.hasValue());
          if (e) {
            VSS_CHECK(probabilityMatches(e.value().cdf, cdf));
            VSS_CHECK(probabilityMatches(e.value().survival, 1.0 - cdf));
            if (z > 0.0 && z < 1.0) {
              VSS_CHECK(probabilityMatches(e.value().density_or_mass, density));
            }
          }
        }
        std::array<Scalar, 15> boundaries{};
        for (Index i = 0U; i < boundaries.size(); ++i) {
          const Scalar p = static_cast<Scalar>(i + 1U) / 16.0;
          const Scalar z = p < fraction
                               ? std::sqrt(p * fraction)
                               : 1.0 - std::sqrt((1.0 - p) * (1.0 - fraction));
          boundaries.at(i) = lower + width * z;
        }
        const auto seed =
            std::uint64_t{0x545249414E470000ULL} +
            static_cast<std::uint64_t>((lower + 2.0) * 64.0 + width * 8.0 +
                                       fraction * 4.0);
        sampleGridCell(t.value(), seed, 0.0, 1.0, boundaries);
        for (const Scalar p : probabilities) {
          const Scalar z = p < fraction
                               ? std::sqrt(p * fraction)
                               : 1.0 - std::sqrt((1.0 - p) * (1.0 - fraction));
          const auto q = quantile(t.value(), p, policy());
          VSS_CHECK(q.hasValue());
          if (q) {
            VSS_CHECK(std::abs(q.value() - (lower + width * z)) <= 1.0e-12);
          }
        }
      }
    }
  }
  for (const Scalar mode : {0.0, 2.0}) {
    const auto t = triangular(0.0, mode, 2.0);
    VSS_CHECK(t.hasValue());
    if (t) {
      const auto e = evaluate(t.value(), 1.0, policy());
      VSS_CHECK(e.hasValue());
      if (e) {
        VSS_CHECK(probabilityMatches(e.value().cdf, mode == 0.0 ? 0.75 : 0.25));
      }
    }
  }
}
} // namespace

int main() {
  try {
    boundedLawGrids();
    normalGridConstructionAndEvaluation();
    normalGridQuantilesAndMoments();
    studentTGridConstructionAndEvaluation();
    studentTGridQuantilesAndMoments();
    gammaAndChiSquareGrids();
    laplaceGridConstructionAndEvaluation();
    logisticGridConstructionAndEvaluation();
    laplaceGridQuantilesAndMoments();
    logisticGridQuantilesAndMoments();
    laplaceAndLogisticMomentRangeStatuses();
    gammaAndChiSquareSamplingGrids();
    normalAndStudentSamplingGrids();
    laplaceAndLogisticSamplingGrids();
    mixtureQuantileAndMomentGrids();
    finiteConvolutionQuantileGrid();
    empiricalVarianceGrid();
    compositeSamplingGrids();
    compositeP08Qualification();
    betaGridConstructionEvaluationAndMoments();
    lognormalAndWeibullGrids();
  } catch (const std::exception& error) {
    std::cerr << "Unexpected exception in C059 probability grids: "
              << error.what() << '\n';
    return EXIT_FAILURE;
  } catch (...) {
    std::cerr
        << "Unexpected non-standard exception in C059 probability grids\n";
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.normal.construct
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.normal.evaluate
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.normal.quantile
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.normal.mean
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.normal.variance
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.student-t.construct
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.student-t.evaluate
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.student-t.quantile
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.student-t.mean
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.student-t.variance
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.laplace.construct
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.laplace.evaluate
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.laplace.quantile
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.laplace.sample
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.laplace.mean
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.laplace.variance
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.logistic.construct
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.logistic.evaluate
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.logistic.quantile
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.logistic.sample
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.logistic.mean
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.logistic.variance
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.gamma.construct
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.gamma.evaluate
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.gamma.quantile
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.gamma.sample
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.gamma.mean
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.gamma.variance
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.chi-square.construct
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.chi-square.evaluate
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.chi-square.quantile
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.chi-square.sample
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.chi-square.mean
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.chi-square.variance
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.mixture.quantile
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.mixture.mean
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.mixture.variance
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.finite-convolution.quantile
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.variance
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.mixture.sample
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.finite-convolution.sample
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.sample
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.uniform.construct
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.uniform.evaluate
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.uniform.quantile
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.uniform.sample
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.uniform.mean
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.uniform.variance
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.triangular.construct
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.triangular.evaluate
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.triangular.quantile
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.triangular.sample
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.triangular.mean
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.triangular.variance
