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

// Independent long-double series and continued fraction for regularized gamma.
struct Tails {
  long double p;
  long double q;
};
Tails tails(long double a, long double x) {
  const long double factor = std::exp((a * std::log(x)) - x - std::lgamma(a));
  if (x < a + 1) {
    long double term = 1 / a;
    long double sum = term;
    for (int n = 1; n < 10000; ++n) {
      term *= x / (a + n);
      sum += term;
      if (std::abs(term) < std::abs(sum) * 1e-19L) {
        break;
      }
    }
    const long double p = factor * sum;
    return {.p = p, .q = 1 - p};
  }
  constexpr long double tiny = 1e-100L;
  long double b = x + 1 - a;
  long double c = 1 / tiny;
  long double d = 1 / b;
  long double h = d;
  for (int n = 1; n < 10000; ++n) {
    const long double an = -n * (n - a);
    b += 2;
    d = (an * d) + b;
    if (std::abs(d) < tiny) {
      d = tiny;
    }
    c = b + (an / c);
    if (std::abs(c) < tiny) {
      c = tiny;
    }
    d = 1 / d;
    const long double delta = d * c;
    h *= delta;
    if (std::abs(delta - 1) < 1e-19L) {
      break;
    }
  }
  const long double q = factor * h;
  return {.p = 1 - q, .q = q};
}
void check(const Distribution& law, Scalar shape, Scalar scale) {
  const auto zero = evaluate(law, 0, policy);
  const auto infinity =
      evaluate(law, std::numeric_limits<Scalar>::infinity(), policy);
  VSS_CHECK(zero && infinity);
  if (zero && infinity) {
    VSS_CHECK(zero.value().cdf == 0 && zero.value().survival == 1);
    Scalar density = 0;
    if (shape < 1) {
      density = std::numeric_limits<Scalar>::infinity();
    } else if (shape == 1) {
      density = 1 / scale;
    }
    VSS_CHECK(zero.value().density_or_mass == density);
    VSS_CHECK(infinity.value().cdf == 1 && infinity.value().survival == 0);
    VSS_CHECK(infinity.value().density_or_mass == 0);
  }
  for (const Scalar z :
       {0.01, 0.5, 1.0, 2.0, 8.0, shape, shape + 1, 2 * shape}) {
    const auto value = evaluate(law, z * scale, policy);
    VSS_CHECK(value);
    if (!value) {
      continue;
    }
    const auto ref = tails(shape, z);
    const long double logDensity =
        ((shape - 1) * std::log(static_cast<long double>(z))) - z -
        std::lgamma(static_cast<long double>(shape)) -
        std::log(static_cast<long double>(scale));
    const auto& v = value.value();
    VSS_CHECK(std::abs(v.log_density_or_mass - logDensity) < 2e-9L);
    VSS_CHECK(std::abs(v.log_tails.log_cdf - std::log(ref.p)) < 2e-9L);
    VSS_CHECK(std::abs(v.log_tails.log_survival - std::log(ref.q)) < 2e-9L);
    VSS_CHECK(std::abs(v.cdf - ref.p) < 2e-12L);
    VSS_CHECK(std::abs(v.survival - ref.q) < 2e-12L);
    VSS_CHECK(std::abs(v.density_or_mass - std::exp(logDensity)) <
              2e-12L + (2e-11L * std::exp(logDensity)));
  }
}
} // namespace
int main() {
  try {
    for (const Scalar a : {0.25, 1., 2., 16., 64.}) {
      for (const Scalar scale : {0.25, 1., 4.}) {
        const auto law = probability::gamma(a, scale);
        VSS_CHECK(law);
        if (law) {
          check(law.value(), a, scale);
        }
      }
    }
    for (const Scalar nu : {0.5, 2., 4., 32., 128.}) {
      const auto law = chiSquare(nu);
      VSS_CHECK(law);
      if (law) {
        check(law.value(), nu / 2, 2);
      }
    }
  } catch (...) {
    return 1;
  }
}
