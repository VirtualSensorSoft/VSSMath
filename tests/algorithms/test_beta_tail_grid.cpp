#include "Test.hpp"

#include <cmath>
#include <limits>
#include <optional>
#include <vss/math/Core.hpp>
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

void checkGrid() {
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  for (const Scalar invalid :
       {0.0, -1.0, infinity, std::numeric_limits<Scalar>::quiet_NaN()}) {
    VSS_CHECK(!beta(invalid, 1.0));
    VSS_CHECK(!beta(1.0, invalid));
  }
  for (const Scalar a : {0.25, 1.0, 2.0, 16.0}) {
    for (const Scalar b : {0.25, 1.0, 2.0, 16.0}) {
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
      for (const Scalar p :
           {0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12}) {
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
  } catch (...) {
    return 1;
  }
}
