#include "Test.hpp"

#include <algorithm>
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

constexpr ProbabilityPolicy policy{{1e-13, 1e-13, 1000U, 10000U, std::nullopt},
                                   10000U, 2e-9};

struct Reference {
  int degrees;
  Scalar z;
  Scalar tail;
  Scalar logTail;
  Scalar density;
};

// Student tails use I_{nu/(nu+z*z)}(nu/2,1/2)/2. The normal
// uses erfc(z/sqrt(2))/2. Density uses the respective analytic formula.
#include "NormalStudentEvaluationReferences.inc"

void near(Scalar actual, Scalar expected, Scalar tolerance) {
  VSS_CHECK(std::abs(actual - expected) <= tolerance);
}

void evaluateGrid() {
  for (const auto& reference : references) {
    for (const Scalar location : {-2.0, 0.0, 3.0}) {
      for (const Scalar scale : {0.25, 1.0, 4.0}) {
        const auto law = reference.degrees == 0
                             ? normal(location, scale)
                             : studentT(reference.degrees, location, scale);
        VSS_CHECK(law);
        if (!law) {
          continue;
        }
        for (const Scalar sign : {-1.0, 1.0}) {
          const auto result =
              evaluate(law.value(), location + sign * scale * reference.z, policy);
          VSS_CHECK(result);
          if (!result) {
            continue;
          }
          const auto& value = result.value();
          const Scalar large = 1.0 - reference.tail;
          const Scalar logLarge = std::log1p(-reference.tail);
          const Scalar density = reference.density / scale;
          near(value.cdf, sign < 0 ? reference.tail : large, 3e-10);
          near(value.survival, sign < 0 ? large : reference.tail, 3e-10);
          near(value.log_tails.log_cdf,
               sign < 0 ? reference.logTail : logLarge, 3e-9);
          near(value.log_tails.log_survival,
               sign < 0 ? logLarge : reference.logTail, 3e-9);
          near(value.density_or_mass, density, 3e-10 * density);
          near(value.log_density_or_mass, std::log(density), 3e-9);
          // Independent tail values give quantile checks without using the
          // implementation's CDF as the inverse reference.
          if (reference.z <= 5 && reference.z > 0) {
            const Scalar p = sign < 0 ? reference.tail : large;
            const auto q = quantile(law.value(), p, policy);
            VSS_CHECK(q);
            if (q) {
              const Scalar expected = location + sign * scale * reference.z;
              near(q.value(), expected, 2e-7 * std::max(1.0, scale * reference.z));
            }
          }
        }
      }
    }
  }
}
} // namespace

int main() { evaluateGrid(); }
