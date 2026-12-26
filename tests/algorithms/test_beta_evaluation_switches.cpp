#include "Test.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

struct BetaSwitchReference {
  Scalar logCdf;
  Scalar logSurvival;
  Scalar logDensity;
};
#include "BetaSwitchReferences.inc"

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1e-13,
                                                 .rel = 1e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2e-9};

void checkSwitches() {
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  Index row = 0U;
  for (const Scalar a : {0.25, 1.0, 2.0, 16.0}) {
    for (const Scalar b : {0.25, 1.0, 2.0, 16.0}) {
      const auto law = beta(a, b);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      const Scalar threshold = (a + 1.0) / (a + b + 2.0);
      for (const Scalar point : {std::nextafter(threshold, 0.0), threshold,
                                 std::nextafter(threshold, 1.0)}) {
        const auto& reference = betaSwitchReferences.at(row++);
        const Scalar x = point;
        const auto result = evaluate(law.value(), x, policy);
        VSS_CHECK(result);
        if (result) {
          const auto& e = result.value();
          VSS_CHECK(std::abs(e.log_tails.log_cdf - reference.logCdf) <= 2e-9);
          VSS_CHECK(std::abs(e.log_tails.log_survival -
                             reference.logSurvival) <= 2e-9);
          VSS_CHECK(std::abs(e.log_density_or_mass - reference.logDensity) <=
                    2e-9);
          const Scalar cdf = std::exp(reference.logCdf);
          const Scalar survival = std::exp(reference.logSurvival);
          const Scalar density = std::exp(reference.logDensity);
          VSS_CHECK(std::abs(e.cdf - cdf) <= 2e-13 + (2e-11 * cdf));
          VSS_CHECK(std::abs(e.survival - survival) <=
                    2e-13 + (2e-11 * survival));
          VSS_CHECK(std::abs(e.density_or_mass - density) <= 2e-11 * density);
        }
      }
      for (const Scalar outside : {-infinity, -1.0, 2.0, infinity}) {
        const auto resultOutside = evaluate(law.value(), outside, policy);
        VSS_CHECK(resultOutside);
        if (!resultOutside) {
          continue;
        }
        const auto& e = resultOutside.value();
        const bool below = outside < 0.0;
        VSS_CHECK(e.cdf == (below ? 0.0 : 1.0));
        VSS_CHECK(e.survival == (below ? 1.0 : 0.0));
        VSS_CHECK(e.log_tails.log_cdf == (below ? -infinity : 0.0));
        VSS_CHECK(e.log_tails.log_survival == (below ? 0.0 : -infinity));
        VSS_CHECK(e.density_or_mass == 0.0 &&
                  e.log_density_or_mass == -infinity);
      }
    }
  }
}
} // namespace

int main() {
  try {
    checkSwitches();
  } catch (...) {
    return 1;
  }
}
