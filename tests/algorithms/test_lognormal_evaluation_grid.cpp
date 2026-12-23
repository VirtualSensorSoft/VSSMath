#include "Test.hpp"

#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/DistributionMoments.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};

void lognormalEvaluationGrid() {
  for (const Scalar location : {-2.0, 0.0, 2.0}) {
    for (const Scalar scale : {0.25, 1.0, 2.0}) {
      const auto law = lognormal(location, scale);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      for (const Scalar z : {-8.0, 0.0, 8.0}) {
        const Scalar x = std::exp(location + (scale * z));
        const Scalar actualZ = (std::log(x) - location) / scale;
        const Scalar lower = 0.5 * std::erfc(-actualZ / std::numbers::sqrt2);
        const Scalar upper = 0.5 * std::erfc(actualZ / std::numbers::sqrt2);
        const Scalar logLower =
            actualZ <= 0.0 ? std::log(lower) : std::log1p(-upper);
        const Scalar logUpper =
            actualZ >= 0.0 ? std::log(upper) : std::log1p(-lower);
        const Scalar logDensity = (-(actualZ * actualZ) / 2.0) -
                                  std::log(scale) - std::log(x) -
                                  (std::log(2.0 * std::numbers::pi) / 2.0);
        const auto result = evaluate(law.value(), x, policy);
        VSS_CHECK(result);
        if (!result) {
          continue;
        }
        const auto& value = result.value();
        VSS_CHECK(std::abs(value.cdf - lower) <= 2.0e-11 * lower);
        VSS_CHECK(std::abs(value.survival - upper) <= 2.0e-11 * upper);
        VSS_CHECK(std::abs(value.log_tails.log_cdf - logLower) <= 2.0e-11);
        VSS_CHECK(std::abs(value.log_tails.log_survival - logUpper) <= 2.0e-11);
        VSS_CHECK(std::abs(value.log_density_or_mass - logDensity) <= 2.0e-11);
        const Scalar density = std::exp(logDensity);
        VSS_CHECK(std::abs(value.density_or_mass - density) <=
                  2.0e-11 * density);
      }
      for (const Scalar x : {-1.0, 0.0}) {
        const auto result = evaluate(law.value(), x, policy);
        VSS_CHECK(result);
        if (result) {
          VSS_CHECK(result.value().density_or_mass == 0.0);
          VSS_CHECK(result.value().cdf == 0.0);
          VSS_CHECK(result.value().survival == 1.0);
          VSS_CHECK(result.value().log_tails.log_cdf ==
                    -std::numeric_limits<Scalar>::infinity());
          VSS_CHECK(result.value().log_tails.log_survival == 0.0);
        }
      }
    }
  }
  VSS_CHECK(lognormal(0.0, 0.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(lognormal(0.0, -1.0).status().code() == ErrorCode::InvalidDomain);
}
void lognormalQuantileRepresentation() {
  const auto tiny = lognormal(-1000.0, 1.0);
  const auto huge = lognormal(710.0, 1.0);
  const auto ordinary = lognormal(0.0, 1.0);
  VSS_CHECK(tiny && huge && ordinary);
  if (!tiny || !huge || !ordinary) {
    return;
  }
  const auto unresolvable = quantile(tiny.value(), 0.5, policy);
  VSS_CHECK(!unresolvable &&
            unresolvable.status().code() == ErrorCode::NoConvergence);
  const auto overflow = quantile(huge.value(), 0.5, policy);
  VSS_CHECK(!overflow &&
            overflow.status().code() == ErrorCode::NonFiniteResult);
  const auto median = quantile(ordinary.value(), 0.5, policy);
  VSS_CHECK(median);
  if (median) {
    VSS_CHECK(std::abs(median.value() - 1.0) <= 1.0e-12);
  }
  const auto endpoint = quantile(tiny.value(), 0.0, policy);
  VSS_CHECK(endpoint && endpoint.value() == 0.0);
}

void lognormalScalarMoments() {
  constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 100U};
  const auto standard = lognormal(0.0, 1.0);
  VSS_CHECK(standard.hasValue());
  if (standard) {
    const auto center = mean(standard.value(), policy, limits);
    const auto spread = variance(standard.value(), policy, limits);
    VSS_CHECK(center.hasValue() && spread.hasValue());
    if (center && spread) {
      // For exp(Z), Z ~ N(0,1), E[exp(Z)] = exp(1/2).
      // The centered variance is exp(1) * (exp(1) - 1).
      const Scalar expectedMean = std::exp(0.5);
      const Scalar expectedVariance = std::numbers::e * std::expm1(1.0);
      VSS_CHECK(std::abs(center.value() - expectedMean) <= 1.0e-13);
      VSS_CHECK(std::abs(spread.value() - expectedVariance) <= 1.0e-13);
    }
  }

  const auto wide = lognormal(0.0, 40.0);
  VSS_CHECK(wide.hasValue());
  if (wide) {
    const auto center = mean(wide.value(), policy, limits);
    const auto spread = variance(wide.value(), policy, limits);
    VSS_CHECK(!center.hasValue() &&
              center.status().code() == ErrorCode::NonFiniteResult);
    VSS_CHECK(!spread.hasValue() &&
              spread.status().code() == ErrorCode::NonFiniteResult);
  }
}

} // namespace

int main() {
  try {
    lognormalEvaluationGrid();
    lognormalQuantileRepresentation();
    lognormalScalarMoments();
  } catch (...) {
    return 1;
  }
}
