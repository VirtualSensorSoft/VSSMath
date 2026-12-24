#include "Test.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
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
constexpr std::array<Scalar, 7> probabilities{0x1p-12, 0.01, 0.25,         0.5,
                                              0.75,    0.99, 1.0 - 0x1p-12};
constexpr std::array<Scalar, 5> shapes{0.25, 1.0, 2.0, 16.0, 64.0};

// Independent regularized gamma tails for checking the quantile enclosure.
// The lower series and upper continued fraction use long-double arithmetic.
struct GammaTails {
  long double lower;
  long double upper;
};

GammaTails gammaTails(long double a, long double x) {
  const long double factor = std::exp((a * std::log(x)) - x - std::lgamma(a));
  constexpr long double tolerance = 1.0e-18L;
  if (x < a + 1.0L) {
    long double term = 1.0L / a;
    long double sum = term;
    for (int n = 1; n <= 10000; ++n) {
      term *= x / (a + n);
      sum += term;
      if (std::abs(term) <= tolerance * std::abs(sum)) {
        const long double lower = factor * sum;
        return {.lower = lower, .upper = 1.0L - lower};
      }
    }
  } else {
    constexpr long double tiny = 1.0e-100L;
    long double b = x + 1.0L - a;
    long double c = 1.0L / tiny;
    long double d = 1.0L / b;
    long double h = d;
    for (int n = 1; n <= 10000; ++n) {
      const long double numerator = -static_cast<long double>(n) * (n - a);
      b += 2.0L;
      d = (numerator * d) + b;
      c = b + (numerator / c);
      if (std::abs(d) < tiny) {
        d = tiny;
      }
      if (std::abs(c) < tiny) {
        c = tiny;
      }
      d = 1.0L / d;
      const long double change = d * c;
      h *= change;
      if (std::abs(change - 1.0L) <= tolerance) {
        const long double upper = factor * h;
        return {.lower = 1.0L - upper, .upper = upper};
      }
    }
  }
  throw std::runtime_error("independent gamma reference did not converge");
}
// Unit-scale Gamma inverse references from 65-digit regularized lower-gamma
// evaluation and bisection. Chi-square(nu) = Gamma(nu/2, scale=2).
constexpr std::array<std::array<Scalar, 7>, 5> reference{{
    {{2.397974403262901102e-15, 6.749697929558467691e-9,
      0.002642177104093397068, 0.04367380235287341037, 0.2606260019782326113,
      2.433885422197032803, 5.624066707518864331}},
    {{0.0002441704321739144567, 0.01005033585350144118, 0.2876820724517809274,
      std::numbers::ln2, 1.386294361119890619, 4.605170185988091368,
      8.317766166719343713}},
    {{0.02226151496152435532, 0.1485547402532659477, 0.9612787631147770958,
      1.678346990016660653, 2.692634528889695771, 6.638352067993812269,
      10.78455602992658541}},
    {{5.601104088735106595, 8.181107773832899875, 13.15205331917961497,
      15.66792954431724998, 18.48649106334156015, 26.74288591811768164,
      33.75888833667272887}},
    {{39.75003806733360422, 46.87040639438797199, 58.43796957171338897,
      63.66697707166383158, 69.19912757600190092, 84.06660153333245221,
      95.67005548935790755}},
}};

void checkQuantiles(const Distribution& law, Index shapeIndex, Scalar scale) {
  const auto lower = quantile(law, 0.0, policy);
  const auto upper = quantile(law, 1.0, policy);
  VSS_CHECK(lower && lower.value() == 0.0);
  VSS_CHECK(upper && upper.value() == std::numeric_limits<Scalar>::infinity());
  for (Index i = 0; i < probabilities.size(); ++i) {
    const auto q = quantile(law, probabilities.at(i), policy);
    VSS_CHECK(q);
    if (!q) {
      continue;
    }
    const Scalar standardized = q.value() / scale;
    const Scalar expected = reference.at(shapeIndex).at(i);
    // Relative coordinates preserve resolution at the shape-1/4 lower tail.
    VSS_CHECK(std::abs(standardized - expected) <= 2.0e-8 * expected);

    const Scalar p = probabilities.at(i);
    const long double shape = shapes.at(shapeIndex);
    const long double z = standardized;
    const auto lo = gammaTails(shape, z * (1.0L - 4.0e-8L));
    const auto hi = gammaTails(shape, z * (1.0L + 4.0e-8L));
    VSS_CHECK(lo.lower <= p && hi.lower >= p);
    const auto referenceTail = gammaTails(shape, z);
    const long double smaller =
        p <= 0.5 ? referenceTail.lower : referenceTail.upper;
    const long double target = p <= 0.5 ? p : 1.0L - p;
    VSS_CHECK(std::abs(std::log(smaller) - std::log(target)) <= 2.0e-9L);
    const auto value = evaluate(law, q.value(), policy);
    VSS_CHECK(value);
    if (value) {
      const Scalar actualLogTail = p <= 0.5
                                       ? value.value().log_tails.log_cdf
                                       : value.value().log_tails.log_survival;
      const Scalar expectedLogTail = p <= 0.5 ? std::log(p) : std::log1p(-p);
      VSS_CHECK(std::abs(actualLogTail - expectedLogTail) <= 2.0e-9);
    }
  }
}

void gammaAndChiSquareQuantiles() {
  for (Index i = 0; i < shapes.size(); ++i) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      const auto law = probability::gamma(shapes.at(i), scale);
      VSS_CHECK(law);
      if (law) {
        checkQuantiles(law.value(), i, scale);
      }
    }
    const auto law = chiSquare(2.0 * shapes.at(i));
    VSS_CHECK(law);
    if (law) {
      checkQuantiles(law.value(), i, 2.0);
    }
  }
}
} // namespace

int main() {
  try {
    gammaAndChiSquareQuantiles();
  } catch (...) {
    return 1;
  }
}
