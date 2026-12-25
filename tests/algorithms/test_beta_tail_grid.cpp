#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1e-13,
                                                 .rel = 1e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2e-9};

// Independent SciPy beta quantile references, in ascending shape order.
constexpr std::array<std::array<Scalar, 7>, 16> quantiles{
    {{{4.1982577443195648e-14, 1.1817044170221843e-07, 0.044910139437772591,
       0.5, 0.95508986056222744, 0.99999988182955835, 0.99999999999995803}},
     {{3.5527136788005009e-15, 1e-08, 0.00390625, 0.062499999999999924,
       0.31640625000000006, 0.96059600999999994, 0.99902379506966454}},
     {{1.4551915228366882e-15, 4.0960000134217755e-09, 0.001602052270565276,
       0.026142469951341993, 0.14589803375031535, 0.76314044760783561,
       0.96086263481146994}},
     {{1.5344582560578189e-16, 4.3191160412591931e-10, 0.00016905795072201944,
       0.00279075943788818, 0.01653855279870722, 0.14418011009457873,
       0.30206175945933506}},
     {{0.00097620493033545586, 0.039403989999999993, 0.68359375,
       0.93750000000000011, 0.99609375, 0.99999998999999995,
       0.99999999999999645}},
     {{0.000244140625, 0.01, 0.25, 0.5, 0.75, 0.98999999999999999,
       0.999755859375}},
     {{0.00012207776399023043, 0.0050125628933800443, 0.13397459621556135,
       0.29289321881345259, 0.5, 0.90000000000000002, 0.984375}},
     {{1.5260535567712089e-05, 0.00062794874845210099, 0.017819451444741029,
       0.042396719301426369, 0.082995956795328771, 0.25010579066754418,
       0.40539644249863949}},
     {{0.039137365188530053, 0.23685955239216419, 0.85410196624968471,
       0.97385753004865805, 0.99839794772943469, 0.99999999590400002,
       0.99999999999999856}},
     {{0.015625, 0.10000000000000001, 0.5, 0.70710678118654746,
       0.86602540378443871, 0.99498743710661997, 0.9998779222360098}},
     {{0.0090484306034941692, 0.058903135778195254, 0.3263518223330697, 0.5,
       0.6736481776669303, 0.94109686422180472, 0.99095156939650586}},
     {{0.0013488966333535209, 0.0089672117059981116, 0.056628075382895368,
       0.096781601681452029, 0.15069107500964207, 0.33163329732253399,
       0.48055157094657763}},
     {{0.69793824054066489, 0.85581988990542124, 0.9834614472012928,
       0.9972092405621118, 0.99983094204927803, 0.99999999956808838,
       0.99999999999999989}},
     {{0.59460355750136051, 0.74989420933245587, 0.91700404320467122,
       0.95760328069857359, 0.98218054855525894, 0.99937205125154793,
       0.99998473946443234}},
     {{0.51944842905342237, 0.66836670267746601, 0.84930892499035793,
       0.903218398318548, 0.94337192461710462, 0.99103278829400188,
       0.99865110336664653}},
     {{0.21712093912618557, 0.30137562089861697, 0.44013229005379845, 0.5,
       0.5598677099462015, 0.69862437910138309, 0.78287906087381443}}}};

// 100-decimal-digit regularized incomplete beta integrals, rounded to Scalar.
// Shape order is (0.25, 1, 2, 16) in each dimension. The columns are
// log I_(2^-1074)(a,b) and log I_(2^-53)(b,a), respectively.
// The latter uses reflection at the largest binary64 value below one.
constexpr std::array<std::array<Scalar, 2U>, 16U> endpointLogTails{{
    {{-186.72740372569689, -9.8015858877708393}},
    {{-186.1100179803453, -38.123094930796995}},
    {{-185.88687442903111, -75.329899129719834}},
    {{-185.32448812286245, -591.16216234071044}},
    {{-745.82636628250111, -9.1842001424192752}},
    {{-744.44007192138122, -36.736800569677101}},
    {{-743.74692474082133, -73.473601139354201}},
    {{-741.66748319914143, -587.78880911483361}},
    {{-1490.7364418331281, -8.9610565911050664}},
    {{-1488.8801438427624, -36.043653389117154}},
    {{-1487.7815315540945, -72.374988850686094}},
    {{-1483.9674889570265, -584.95559577077745}},
    {{-11914.414503967977, -8.398670284936415}},
    {{-11911.041150742099, -33.964211847437319}},
    {{-11908.207937398043, -68.560946253618155}},
    {{-11891.520058678707, -568.26771705143983}},
}};

// 100-digit regularized incomplete beta integrals and their reflected
// counterparts at x = 1/4, 1/2, 3/4. Shape order matches endpointLogTails.
constexpr std::array<std::array<std::array<Scalar, 2U>, 3U>, 16U>
    interiorLogTails{{
        {{{{-0.92191457025676216, -0.50709389253987702}},
          {{-std::numbers::ln2, -std::numbers::ln2}},
          {{-0.50709389253987702, -0.92191457025676216}}}},
        {{{{-0.34657359027997264, -1.2279471772995156}},
          {{-0.17328679513998632, -1.8381998124887957}},
          {{-0.071920518112945225, -2.6679384298010023}}}},
        {{{{-0.17472333335331344, -1.8306414883369573}},
          {{-0.055503759483602873, -2.9189280439793541}},
          {{-0.011295896296510389, -4.4889584104239706}}}},
        {{{{-0.00087021727355931383, -7.0472027148555947}},
          {{-8.4406364921095944e-07, -13.985038353468662}},
          {{-9.7607201933437593e-12, -25.352654927929184}}}},
        {{{{-2.6679384298010023, -0.071920518112945225}},
          {{-1.8381998124887957, -0.17328679513998632}},
          {{-1.2279471772995156, -0.34657359027997264}}}},
        {{{{-1.3862943611198906, -0.2876820724517809}},
          {{-std::numbers::ln2, -std::numbers::ln2}},
          {{-0.2876820724517809, -1.3862943611198906}}}},
        {{{{-0.82667857318446791, -0.5753641449035618}},
          {{-0.2876820724517809, -1.3862943611198906}},
          {{-0.064538521137571178, -2.7725887222397811}}}},
        {{{{-0.010073160111567329, -4.6029131592284944}},
          {{-1.5258905479006077e-05, -11.090354888959125}},
          {{-2.3283064368097468e-10, -22.180709777918249}}}},
        {{{{-4.4889584104239706, -0.011295896296510389}},
          {{-2.9189280439793541, -0.055503759483602873}},
          {{-1.8306414883369573, -0.17472333335331344}}}},
        {{{{-2.7725887222397811, -0.064538521137571178}},
          {{-1.3862943611198906, -0.2876820724517809}},
          {{-0.5753641449035618, -0.82667857318446791}}}},
        {{{{-1.8562979903656263, -0.16989903679539747}},
          {{-std::numbers::ln2, -std::numbers::ln2}},
          {{-0.16989903679539747, -1.8562979903656263}}}},
        {{{{-0.051412226499791436, -2.9934752467943944}},
          {{-0.00013733853206696634, -8.8931303116229063}},
          {{-3.0267983720810594e-09, -19.615760420456713}}}},
        {{{{-25.352654927929184, -9.7607201933437593e-12}},
          {{-13.985038353468662, -8.4406364921095944e-07}},
          {{-7.0472027148555947, -0.00087021727355931383}}}},
        {{{{-22.180709777918249, -2.3283064368097468e-10}},
          {{-11.090354888959125, -1.5258905479006077e-05}},
          {{-4.6029131592284944, -0.010073160111567329}}}},
        {{{{-19.615760420456713, -3.0267983720810594e-09}},
          {{-8.8931303116229063, -0.00013733853206696634}},
          {{-2.9934752467943944, -0.051412226499791436}}}},
        {{{{-6.6441414881571346, -0.0013024732496854825}},
          {{-std::numbers::ln2, -std::numbers::ln2}},
          {{-0.0013024732496854825, -6.6441414881571346}}}},
    }};

void checkInteriorReferences() {
  Index row = 0U;
  for (const Scalar a : {0.25, 1.0, 2.0, 16.0}) {
    for (const Scalar b : {0.25, 1.0, 2.0, 16.0}) {
      const auto& expected = interiorLogTails.at(row++);
      const auto law = beta(a, b);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      Index column = 0U;
      for (const Scalar x : {0.25, 0.5, 0.75}) {
        const auto result = evaluate(law.value(), x, policy);
        VSS_CHECK(result);
        if (!result) {
          continue;
        }
        const auto& value = result.value();
        const auto& tails = expected.at(column++);
        const Scalar logDensity = std::lgamma(a + b) - std::lgamma(a) -
                                  std::lgamma(b) + (a - 1.0) * std::log(x) +
                                  (b - 1.0) * std::log1p(-x);
        VSS_CHECK(std::abs(value.log_density_or_mass - logDensity) <= 2e-9);
        VSS_CHECK(std::abs(value.log_tails.log_cdf - tails[0U]) <= 2e-9);
        VSS_CHECK(std::abs(value.log_tails.log_survival - tails[1U]) <= 2e-9);
        const Scalar cdf = std::exp(tails[0U]);
        const Scalar survival = std::exp(tails[1U]);
        VSS_CHECK(std::abs(value.cdf - cdf) <= 2e-13 + 2e-11 * cdf);
        VSS_CHECK(std::abs(value.survival - survival) <=
                  2e-13 + 2e-11 * survival);
      }
      for (const Scalar x : {0.0, 1.0}) {
        const auto result = evaluate(law.value(), x, policy);
        VSS_CHECK(result);
        if (!result) {
          continue;
        }
        const auto& value = result.value();
        const Scalar shape = x == 0.0 ? a : b;
        const Scalar other = x == 0.0 ? b : a;
        const Scalar inf = std::numeric_limits<Scalar>::infinity();
        VSS_CHECK(value.cdf == x && value.survival == 1.0 - x);
        VSS_CHECK(value.log_tails.log_cdf == (x == 0.0 ? -inf : 0.0));
        VSS_CHECK(value.log_tails.log_survival == (x == 0.0 ? 0.0 : -inf));
        if (shape < 1.0) {
          VSS_CHECK(value.density_or_mass == inf &&
                    value.log_density_or_mass == inf);
        } else if (shape > 1.0) {
          VSS_CHECK(value.density_or_mass == 0.0 &&
                    value.log_density_or_mass == -inf);
        } else {
          VSS_CHECK(std::abs(value.density_or_mass - other) <= 2e-11 * other);
          VSS_CHECK(std::abs(value.log_density_or_mass - std::log(other)) <=
                    2e-9);
        }
      }
      const auto lower = quantile(law.value(), 0.0, policy);
      const auto upper = quantile(law.value(), 1.0, policy);
      VSS_CHECK(lower && upper);
      if (lower && upper) {
        VSS_CHECK(lower.value() == 0.0 && upper.value() == 1.0);
      }
    }
  }
}

void checkEndpointLogTails() {
  Index row = 0U;
  for (const Scalar a : {0.25, 1.0, 2.0, 16.0}) {
    for (const Scalar b : {0.25, 1.0, 2.0, 16.0}) {
      const auto& expected = endpointLogTails.at(row++);
      const auto law = beta(a, b);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      const auto lower =
          evaluate(law.value(), std::nextafter(0.0, 1.0), policy);
      const auto upper =
          evaluate(law.value(), std::nextafter(1.0, 0.0), policy);
      VSS_CHECK(lower && upper);
      if (lower && upper) {
        VSS_CHECK(std::abs(lower.value().log_tails.log_cdf - expected[0U]) <=
                  2.0e-9);
        VSS_CHECK(std::abs(upper.value().log_tails.log_survival -
                           expected[1U]) <= 2.0e-9);
      }
    }
  }
}

void checkGrid() {
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  for (const Scalar invalid :
       {0.0, -1.0, infinity, std::numeric_limits<Scalar>::quiet_NaN()}) {
    const ErrorCode expected = std::isfinite(invalid)
                                   ? ErrorCode::InvalidDomain
                                   : ErrorCode::NonFiniteInput;
    VSS_CHECK(beta(invalid, 1.0).status().code() == expected);
    VSS_CHECK(beta(1.0, invalid).status().code() == expected);
  }
  Index row = 0U;
  for (const Scalar a : {0.25, 1.0, 2.0, 16.0}) {
    for (const Scalar b : {0.25, 1.0, 2.0, 16.0}) {
      const auto& reference = quantiles.at(row++);
      const auto law = beta(a, b);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      for (const Scalar x : {0.25, 0.5, 0.75, (a + 1.0) / (a + b + 2.0)}) {
        const auto e = evaluate(law.value(), x, policy);
        VSS_CHECK(e);
        if (!e) {
          continue;
        }
        VSS_CHECK(std::abs(e.value().log_tails.log_cdf -
                           std::log(e.value().cdf)) <= 2e-9);
        VSS_CHECK(std::abs(e.value().log_tails.log_survival -
                           std::log(e.value().survival)) <= 2e-9);
        if (b == 1.0) {
          const Scalar logCdf = a * std::log(x);
          const Scalar logSurvival = std::log(-std::expm1(logCdf));
          VSS_CHECK(std::abs(e.value().log_tails.log_cdf - logCdf) <= 2e-9);
          VSS_CHECK(std::abs(e.value().log_tails.log_survival - logSurvival) <=
                    2e-9);
        }
        if (a == 1.0) {
          const Scalar logSurvival = b * std::log1p(-x);
          VSS_CHECK(std::abs(e.value().log_tails.log_survival - logSurvival) <=
                    2e-9);
          VSS_CHECK(std::abs(e.value().log_tails.log_cdf -
                             std::log(-std::expm1(logSurvival))) <= 2e-9);
        }
      }
      Index column = 0U;
      for (const Scalar p :
           {0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12}) {
        const Scalar expectedQuantile = reference.at(column++);
        const auto q = quantile(law.value(), p, policy);
        VSS_CHECK(q);
        if (!q) {
          continue;
        }
        const auto e = evaluate(law.value(), q.value(), policy);
        VSS_CHECK(e);
        if (!e) {
          continue;
        }
        // Near 1, binary64 coordinate rounding limits attainable tail accuracy.
        const Scalar refDensity =
            std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
                     ((a - 1.0) * std::log(expectedQuantile)) +
                     ((b - 1.0) * std::log1p(-expectedQuantile)));
        const Scalar probabilityTolerance =
            2e-13 + (2e-11 * std::min(p, 1.0 - p));
        const Scalar coordinateTolerance =
            1e-12 + ((2.0 * probabilityTolerance) / refDensity);
        VSS_CHECK(std::abs(q.value() - expectedQuantile) <=
                  coordinateTolerance);
        if (b == 1.0 || a == 1.0) {
          const Scalar expected = b == 1.0 ? std::exp(std::log(p) / a)
                                           : -std::expm1(std::log1p(-p) / b);
          const Scalar spacing =
              std::abs(std::nextafter(expected, 1.0) - expected);
          VSS_CHECK(std::abs(q.value() - expected) <=
                    (2e-9 * expected) + (2.0 * spacing));
        }
        const Scalar tail = p <= 0.5 ? e.value().cdf : e.value().survival;
        const Scalar target = p <= 0.5 ? p : 1.0 - p;
        const Scalar x = q.value();
        const Scalar density = e.value().density_or_mass;
        const Scalar rounding =
            2.0 * density * std::abs(std::nextafter(x, 1.0) - x);
        VSS_CHECK(std::abs(tail - target) <= (2e-9 * target) + rounding);
      }
    }
  }
}
} // namespace

int main() {
  try {
    checkGrid();
    checkEndpointLogTails();
    checkInteriorReferences();
  } catch (...) {
    return 1;
  }
}
