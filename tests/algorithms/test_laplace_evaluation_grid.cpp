#include "Test.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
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

void laplaceEvaluationGrid() {
  const ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                               .rel = 1.0e-13,
                                               .max_iterations = 1000U,
                                               .max_evaluations = 10000U,
                                               .bracket = std::nullopt},
                                 .max_draws = 10000U,
                                 .abs_log_error = 2.0e-9};
  for (const Scalar location : {-2.0, 0.0, 3.0}) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      const auto law = laplace(location, scale);
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      for (const Scalar z : {-1000.0, -8.0, 0.0, 8.0, 1000.0}) {
        const auto result =
            evaluate(law.value(), location + (scale * z), policy);
        VSS_CHECK(result.hasValue());
        if (!result) {
          continue;
        }
        const auto& value = result.value();
        const Scalar smallLogTail = -std::numbers::ln2 - std::abs(z);
        const Scalar smallTail = std::exp(smallLogTail);
        const Scalar largeLogTail = std::log1p(-smallTail);
        const Scalar logCdf = z <= 0.0 ? smallLogTail : largeLogTail;
        const Scalar logSurvival = z <= 0.0 ? largeLogTail : smallLogTail;
        const Scalar logDensity = -std::abs(z) - std::log(2.0 * scale);
        const Scalar cdf = std::exp(logCdf);
        const Scalar survival = std::exp(logSurvival);
        const Scalar density = std::exp(logDensity);
        VSS_CHECK(std::abs(value.log_tails.log_cdf - logCdf) <= 1.0e-12);
        VSS_CHECK(std::abs(value.log_tails.log_survival - logSurvival) <=
                  1.0e-12);
        VSS_CHECK(std::abs(value.log_density_or_mass - logDensity) <= 1.0e-12);
        VSS_CHECK(std::abs(value.cdf - cdf) <= 1.0e-14 * cdf);
        VSS_CHECK(std::abs(value.survival - survival) <= 1.0e-14 * survival);
        VSS_CHECK(std::abs(value.density_or_mass - density) <=
                  1.0e-14 * density);
        if (std::abs(z) == 1000.0) {
          VSS_CHECK(value.density_or_mass == 0.0);
          VSS_CHECK(std::isfinite(value.log_density_or_mass));
        }
      }
      for (const Scalar x : {-std::numeric_limits<Scalar>::infinity(),
                             std::numeric_limits<Scalar>::infinity()}) {
        const auto result = evaluate(law.value(), x, policy);
        VSS_CHECK(result.hasValue());
        if (result) {
          VSS_CHECK(result.value().density_or_mass == 0.0);
          VSS_CHECK(result.value().cdf == (x < 0.0 ? 0.0 : 1.0));
          VSS_CHECK(result.value().survival == (x < 0.0 ? 1.0 : 0.0));
        }
      }
    }
  }
  VSS_CHECK(laplace(0.0, 0.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(laplace(0.0, -1.0).status().code() == ErrorCode::InvalidDomain);
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.laplace.quantile
void laplaceQuantileGrid() {
  const ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                               .rel = 1.0e-13,
                                               .max_iterations = 1000U,
                                               .max_evaluations = 10000U,
                                               .bracket = std::nullopt},
                                 .max_draws = 10000U,
                                 .abs_log_error = 2.0e-9};
  for (const Scalar location : {-2.0, 0.0, 3.0}) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      const auto law = laplace(location, scale);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      for (const Scalar p :
           {0.0, 0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12, 1.0}) {
        const auto q = quantile(law.value(), p, policy);
        VSS_CHECK(q);
        if (!q) {
          continue;
        }
        if (p == 0.0 || p == 1.0) {
          VSS_CHECK(std::isinf(q.value()));
          VSS_CHECK(std::signbit(q.value()) == (p == 0.0));
          continue;
        }
        const Scalar tail = std::min(p, 1.0 - p);
        const Scalar z =
            p <= 0.5 ? std::log(2.0 * p) : -std::log(2.0 * (1.0 - p));
        const Scalar actualZ = (q.value() - location) / scale;
        // The inverse lies in this independently calculated standardized
        // bracket, allowing for rounding in the translated coordinate.
        const Scalar bracketWidth = 2.0e-12 * (1.0 + std::abs(z));
        VSS_CHECK(actualZ >= z - bracketWidth && actualZ <= z + bracketWidth);
        const auto evaluated = evaluate(law.value(), q.value(), policy);
        VSS_CHECK(evaluated);
        if (evaluated) {
          const Scalar actualTail =
              p <= 0.5 ? evaluated.value().cdf : evaluated.value().survival;
          const Scalar independentTail = 0.5 * std::exp(-std::abs(actualZ));
          VSS_CHECK(std::abs(actualTail - tail) <= 2.0e-11 * tail);
          VSS_CHECK(std::abs(independentTail - tail) <= 2.0e-11 * tail);
        }
      }
    }
  }
}

} // namespace

int main() {
  try {
    laplaceEvaluationGrid();
    laplaceQuantileGrid();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
