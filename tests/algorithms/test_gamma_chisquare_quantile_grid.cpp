#include "Test.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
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
constexpr std::array<Scalar, 7> probabilities{0x1p-12, 0.01, 0.25,         0.5,
                                              0.75,    0.99, 1.0 - 0x1p-12};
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
  constexpr std::array<Scalar, 5> shapes{0.25, 1.0, 2.0, 16.0, 64.0};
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
