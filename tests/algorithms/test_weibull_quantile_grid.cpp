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

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};

void weibullQuantiles() {
  for (const Scalar shape : {0.25, 1.0, 2.0, 8.0}) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      const auto law = weibull(shape, scale);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      const auto lower = quantile(law.value(), 0.0, policy);
      const auto upper = quantile(law.value(), 1.0, policy);
      VSS_CHECK(lower && lower.value() == 0.0);
      VSS_CHECK(upper &&
                upper.value() == std::numeric_limits<Scalar>::infinity());
      for (const Scalar p :
           {0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12}) {
        const auto q = quantile(law.value(), p, policy);
        VSS_CHECK(q);
        if (!q) {
          continue;
        }
        // Invert the independent Weibull cumulative hazard.
        const Scalar expected = std::pow(-std::log1p(-p), 1.0 / shape);
        const Scalar z = q.value() / scale;
        VSS_CHECK(std::abs(z - expected) <= 2.0e-9 * expected);
        // The hazard is strictly increasing on positive coordinates.
        // Verify the enclosure in standardized coordinates independently.
        const Scalar lowerHazard = std::pow(z * (1.0 - 4.0e-9), shape);
        const Scalar upperHazard = std::pow(z * (1.0 + 4.0e-9), shape);
        const Scalar targetHazard = -std::log1p(-p);
        VSS_CHECK(lowerHazard <= targetHazard && targetHazard <= upperHazard);
        const Scalar hazard = std::pow(z, shape);
        const Scalar logTail =
            p <= 0.5 ? std::log(-std::expm1(-hazard)) : -hazard;
        const Scalar target = p <= 0.5 ? std::log(p) : std::log1p(-p);
        VSS_CHECK(std::abs(logTail - target) <= 2.0e-9);
      }
    }
  }
}
} // namespace

int main() {
  try {
    weibullQuantiles();
  } catch (...) {
    return 1;
  }
}
