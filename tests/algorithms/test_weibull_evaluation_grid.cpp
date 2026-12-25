#include "Test.hpp"

#include <cmath>
#include <limits>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr ProbabilityPolicy policy{
    {1e-13, 1e-13, 1000U, 10000U, std::nullopt}, 10000U, 2e-9};

void weibullEvaluation() {
  constexpr Scalar inf = std::numeric_limits<Scalar>::infinity();
  VSS_CHECK(weibull(0, 1).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(weibull(1, 0).status().code() == ErrorCode::InvalidDomain);
  for (const Scalar shape : {0.25, 1.0, 2.0, 8.0}) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      const auto law = weibull(shape, scale);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      for (const Scalar x : {-inf, -scale, 0.0, inf}) {
        const auto result = evaluate(law.value(), x, policy);
        VSS_CHECK(result);
        if (!result) {
          continue;
        }
        const auto& value = result.value();
        if (x == 0) {
          Scalar density = 0;
          Scalar logDensity = -inf;
          if (shape < 1) {
            density = inf;
            logDensity = inf;
          } else if (shape == 1) {
            density = 1 / scale;
            logDensity = -std::log(scale);
          }
          VSS_CHECK(value.density_or_mass == density);
          VSS_CHECK(value.log_density_or_mass == logDensity);
          VSS_CHECK(value.on_support);
        } else {
          VSS_CHECK(value.density_or_mass == 0);
          VSS_CHECK(value.log_density_or_mass == -inf);
        }
        VSS_CHECK(value.cdf == (x == inf ? 1 : 0));
        VSS_CHECK(value.survival == (x == inf ? 0 : 1));
        VSS_CHECK(value.log_tails.log_cdf == (x == inf ? 0 : -inf));
        VSS_CHECK(value.log_tails.log_survival == (x == inf ? -inf : 0));
      }
      for (const Scalar z : {1e-6, 1e-3, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0}) {
        const auto result = evaluate(law.value(), scale * z, policy);
        VSS_CHECK(result);
        if (!result) {
          continue;
        }
        const auto& value = result.value();
        // Weibull cumulative hazard H=z^shape and density H' exp(-H).
        const Scalar hazard = std::pow(z, shape);
        const Scalar logDensity =
            std::log(shape / scale) + (shape - 1) * std::log(z) - hazard;
        const Scalar cdf = -std::expm1(-hazard);
        const Scalar survival = std::exp(-hazard);
        const Scalar logCdf =
            hazard <= 0.5 ? std::log(cdf) : std::log1p(-survival);
        const Scalar tolerance = 2e-9 + 1e-13 * hazard;
        VSS_CHECK(value.on_support);
        VSS_CHECK(std::abs(value.log_density_or_mass - logDensity) <=
                  tolerance);
        VSS_CHECK(std::abs(value.log_tails.log_survival + hazard) <= tolerance);
        VSS_CHECK(std::abs(value.log_tails.log_cdf - logCdf) <= 2e-9);
        VSS_CHECK(std::abs(value.cdf - cdf) <= 2e-12);
        VSS_CHECK(std::abs(value.survival - survival) <= 2e-12);
        const Scalar density = std::exp(logDensity);
        VSS_CHECK(std::abs(value.density_or_mass - density) <=
                  2e-11 * density + 1e-300);
      }
    }
  }
}
} // namespace

int main() {
  try {
    weibullEvaluation();
  } catch (...) {
    return 1;
  }
}
