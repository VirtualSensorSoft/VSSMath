#include "Test.hpp"

#include <cmath>
#include <cstdlib>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

Scalar logSigmoid(Scalar z) {
  return z >= 0.0 ? -std::log1p(std::exp(-z)) : z - std::log1p(std::exp(z));
}

void logisticEvaluationGrid() {
  const ProbabilityPolicy policy{
      {1.0e-13, 1.0e-13, 1000U, 10000U, std::nullopt}, 10000U, 2.0e-9};
  for (const Scalar scale : {0.25, 1.0, 4.0}) {
    const auto law = logistic(0.0, scale);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    for (const Scalar z : {-1000.0, -8.0, 0.0, 8.0, 1000.0}) {
      const auto result = evaluate(law.value(), scale * z, policy);
      VSS_CHECK(result.hasValue());
      if (!result) {
        continue;
      }
      const auto& value = result.value();
      const Scalar logCdf = logSigmoid(z);
      const Scalar logSurvival = logSigmoid(-z);
      const Scalar logDensity = logCdf + logSurvival - std::log(scale);
      VSS_CHECK(std::abs(value.log_tails.log_cdf - logCdf) <= 1.0e-12);
      VSS_CHECK(std::abs(value.log_tails.log_survival - logSurvival) <=
                1.0e-12);
      VSS_CHECK(std::abs(value.log_density_or_mass - logDensity) <= 1.0e-12);
      const Scalar cdf = std::exp(logCdf);
      const Scalar survival = std::exp(logSurvival);
      const Scalar density = std::exp(logDensity);
      VSS_CHECK(std::abs(value.cdf - cdf) <= 1.0e-14 * cdf);
      VSS_CHECK(std::abs(value.survival - survival) <= 1.0e-14 * survival);
      VSS_CHECK(std::abs(value.density_or_mass - density) <= 1.0e-14 * density);
      if (std::abs(z) == 1000.0) {
        VSS_CHECK(value.density_or_mass == 0.0);
        VSS_CHECK(std::isfinite(value.log_density_or_mass));
      }
    }
    for (const Scalar x : {-INFINITY, INFINITY}) {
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
} // namespace

int main() {
  try {
    logisticEvaluationGrid();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
