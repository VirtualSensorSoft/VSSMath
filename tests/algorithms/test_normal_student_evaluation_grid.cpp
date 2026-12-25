#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr ProbabilityPolicy policy{
    {1e-13, 1e-13, 1000U, 10000U, std::nullopt}, 10000U, 2e-9};

struct Reference {
  int degrees;
  Scalar z;
  Scalar tail;
  Scalar logTail;
  Scalar logDensity;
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
          const auto result = evaluate(
              law.value(), location + sign * scale * reference.z, policy);
          VSS_CHECK(result);
          if (!result) {
            continue;
          }
          const auto& value = result.value();
          const Scalar large = 1.0 - reference.tail;
          const Scalar logLarge = std::log1p(-reference.tail);
          const Scalar logDensity = reference.logDensity - std::log(scale);
          const Scalar density = std::exp(logDensity);
          const Scalar tailTolerance = 3e-9 * reference.tail;
          near(value.cdf, sign < 0 ? reference.tail : large,
               sign < 0 ? tailTolerance : 3e-10);
          near(value.survival, sign < 0 ? large : reference.tail,
               sign < 0 ? 3e-10 : tailTolerance);
          near(value.log_tails.log_cdf, sign < 0 ? reference.logTail : logLarge,
               3e-9);
          near(value.log_tails.log_survival,
               sign < 0 ? logLarge : reference.logTail, 3e-9);
          near(value.density_or_mass, density, 3e-10 * density);
          near(value.log_density_or_mass, logDensity, 3e-9);
        }
      }
    }
  }
}
void endpoints() {
  constexpr Scalar inf = std::numeric_limits<Scalar>::infinity();
  for (const Scalar nu : {0.0, 1.0, 2.0, 3.0, 4.0, 30.0}) {
    const auto law = nu == 0 ? normal(0, 1) : studentT(nu, 0, 1);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    for (const Scalar x : {-inf, inf}) {
      const auto result = evaluate(law.value(), x, policy);
      VSS_CHECK(result);
      if (result) {
        const auto& value = result.value();
        VSS_CHECK(value.density_or_mass == 0 &&
                  value.log_density_or_mass == -inf);
        VSS_CHECK(value.cdf == (x < 0 ? 0 : 1));
        VSS_CHECK(value.survival == (x < 0 ? 1 : 0));
        VSS_CHECK(value.log_tails.log_cdf == (x < 0 ? -inf : 0));
        VSS_CHECK(value.log_tails.log_survival == (x < 0 ? 0 : -inf));
      }
    }
  }
}

// Integrate the Student density after t=sqrt(nu)*tan(theta). This
// independently computes the smaller tail for the returned quantile.
Scalar studentTail(Scalar nu, Scalar z) {
  constexpr Index intervals = 2048U;
  const Scalar start = std::atan(z / std::sqrt(nu));
  const Scalar step = (std::numbers::pi / 2 - start) / intervals;
  const auto integrand = [nu](Scalar theta) {
    return std::pow(std::cos(theta), nu - 1);
  };
  Scalar sum = integrand(start) + integrand(std::numbers::pi / 2);
  for (Index i = 1U; i < intervals; ++i) {
    sum += (i % 2U == 0U ? 2 : 4) *
           integrand(start + step * static_cast<Scalar>(i));
  }
  const Scalar factor =
      std::exp(std::lgamma((nu + 1) / 2) - std::lgamma(nu / 2)) /
      std::sqrt(std::numbers::pi);
  return factor * sum * step / 3;
}

void quantileGrid() {
  constexpr Scalar inf = std::numeric_limits<Scalar>::infinity();
  constexpr std::array<Scalar, 9> probabilities{
      0, 0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1 - 0x1p-12, 1};
  constexpr std::array<int, 6> degrees{0, 1, 2, 3, 4, 30};
  for (std::size_t n = 0; n < degrees.size(); ++n) {
    const auto nu = degrees.at(n);
    for (const Scalar location : {-2.0, 0.0, 3.0}) {
      for (const Scalar scale : {0.25, 1.0, 4.0}) {
        const auto law =
            nu == 0 ? normal(location, scale) : studentT(nu, location, scale);
        VSS_CHECK(law);
        if (!law) {
          continue;
        }
        for (const Scalar p : probabilities) {
          const auto q = quantile(law.value(), p, policy);
          VSS_CHECK(q);
          if (!q) {
            continue;
          }
          if (p == 0 || p == 1) {
            VSS_CHECK(q.value() == (p == 0 ? -inf : inf));
            continue;
          }
          const Scalar z = (q.value() - location) / scale;
          if (p == 0.5) {
            near(z, 0, 1e-10);
            continue;
          }
          const Scalar tail = std::min(p, 1 - p);
          Index index = 0U;
          if (tail < 0.001) {
            index = 2U;
          } else if (tail < 0.1) {
            index = 1U;
          }
          const Scalar magnitude = quantileMagnitudes.at(n).at(index);
          const Scalar expected = p < 0.5 ? -magnitude : magnitude;
          const Scalar logDensity =
              nu == 0
                  ? -0.5 * expected * expected -
                        0.5 * std::log(2 * std::numbers::pi)
                  : std::lgamma((nu + 1.0) / 2) - std::lgamma(nu / 2.0) -
                        0.5 * std::log(nu * std::numbers::pi) -
                        (nu + 1.0) / 2 * std::log1p(expected * expected / nu);
          const Scalar probabilityError = 2e-13 + 2e-11 * tail;
          const Scalar bound =
              std::max(1e-10, 2 * probabilityError / std::exp(logDensity)) +
              1e-11 * magnitude;
          near(z, expected, bound);
          const Scalar actualTail =
              nu == 0 ? 0.5 * std::erfc(std::abs(z) / std::numbers::sqrt2)
                      : studentTail(nu, std::abs(z));
          near(actualTail, tail, 2e-13 + 2e-11 * tail);
        }
      }
    }
  }
}

} // namespace

int main() {
  try {
    evaluateGrid();
    endpoints();
    quantileGrid();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
