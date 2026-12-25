#include "Test.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/VectorView.hpp>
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

void separatedNormalTails() {
  const auto left = normal(-40.0, 1.0);
  const auto right = normal(40.0, 1.0);
  VSS_CHECK(left && right);
  if (!left || !right) {
    return;
  }
  const std::array<WeightedLaw, 2> terms{{
      {.law = left.value(), .weight = 1.0},
      {.law = right.value(), .weight = 3.0},
  }};
  const auto law = mixture(terms, policy);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  // Independent standard-normal log survival at z=40, after ordinary
  // probabilities and densities have underflowed.
  constexpr Scalar logTail40 = -804.6084420137539;
  const Scalar logDensity40 = -800.0 - (0.5 * std::log(2.0 * std::numbers::pi));
  for (const Scalar x : {-80.0, 0.0, 80.0}) {
    const auto value = evaluate(law.value(), x, policy);
    VSS_CHECK(value);
    if (!value) {
      continue;
    }
    Scalar weight = 1.0;
    if (x < 0.0) {
      weight = 0.25;
    } else if (x > 0.0) {
      weight = 0.75;
    }
    VSS_CHECK(std::abs(value.value().log_density_or_mass -
                       (logDensity40 + std::log(weight))) < 2e-9);
    VSS_CHECK(value.value().density_or_mass == 0.0);
    if (x < 0.0) {
      VSS_CHECK(std::abs(value.value().log_tails.log_cdf -
                         (logTail40 + std::log(0.25))) < 2e-9);
      VSS_CHECK(value.value().cdf == 0.0);
    } else if (x > 0.0) {
      VSS_CHECK(std::abs(value.value().log_tails.log_survival -
                         (logTail40 + std::log(0.75))) < 2e-9);
      VSS_CHECK(value.value().survival == 0.0);
    } else {
      VSS_CHECK(std::abs(value.value().cdf - 0.25) < 1e-13);
      VSS_CHECK(std::abs(value.value().survival - 0.75) < 1e-13);
      VSS_CHECK(std::abs(value.value().log_tails.log_cdf - std::log(0.25)) <
                1e-13);
      VSS_CHECK(std::abs(value.value().log_tails.log_survival -
                         std::log(0.75)) < 1e-13);
    }
  }
}

void integerMixtureEndpoints() {
  const auto coin = bernoulli(0.25);
  const auto counts = binomial(2U, 0.5);
  VSS_CHECK(coin && counts);
  if (!coin || !counts) {
    return;
  }
  const std::array<WeightedLaw, 2> terms{{
      {.law = coin.value(), .weight = 1.0},
      {.law = counts.value(), .weight = 3.0},
  }};
  const auto law = mixture(terms, policy);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  constexpr std::array<Scalar, 3> masses{0.375, 0.4375, 0.1875};
  constexpr Scalar inf = std::numeric_limits<Scalar>::infinity();
  for (const Scalar x :
       {-inf, -1.0, std::nextafter(0.0, -inf), 0.0, std::nextafter(0.0, inf),
        0.5, 1.0, 1.5, 2.0, std::nextafter(2.0, inf), inf}) {
    const auto value = evaluate(law.value(), x, policy);
    VSS_CHECK(value);
    if (!value) {
      continue;
    }
    Scalar mass = 0.0;
    if (x == 0.0) {
      mass = masses[0];
    } else if (x == 1.0) {
      mass = masses[1];
    } else if (x == 2.0) {
      mass = masses[2];
    }
    Scalar cdf = 0.0;
    if (x >= 2.0) {
      cdf = 1.0;
    } else if (x >= 1.0) {
      cdf = masses[0] + masses[1];
    } else if (x >= 0.0) {
      cdf = masses[0];
    }
    const auto logProbability = [](Scalar p) {
      return p == 0.0 ? -inf : std::log(p);
    };
    const auto matches = [](Scalar actual, Scalar expected) {
      return actual == expected || std::abs(actual - expected) < 2e-12;
    };
    VSS_CHECK(matches(value.value().density_or_mass, mass));
    VSS_CHECK(matches(value.value().cdf, cdf));
    VSS_CHECK(matches(value.value().survival, 1.0 - cdf));
    VSS_CHECK(matches(value.value().log_density_or_mass, logProbability(mass)));
    VSS_CHECK(matches(value.value().log_tails.log_cdf, logProbability(cdf)));
    VSS_CHECK(matches(value.value().log_tails.log_survival,
                      logProbability(1.0 - cdf)));
  }
}

void atomicMixtureOverlappingSupport() {
  constexpr std::array<Scalar, 2> leftValues{0.0, 2.0};
  constexpr std::array<Scalar, 2> rightValues{2.0, 4.0};
  constexpr std::array<Scalar, 2> leftMasses{1.0, 3.0};
  constexpr std::array<Scalar, 2> rightMasses{1.0, 1.0};
  const auto left = ConstVectorView::create(leftValues, 2U);
  const auto right = ConstVectorView::create(rightValues, 2U);
  const auto lm = ConstVectorView::create(leftMasses, 2U);
  const auto rm = ConstVectorView::create(rightMasses, 2U);
  VSS_CHECK(left && right && lm && rm);
  if (!left || !right || !lm || !rm) {
    return;
  }
  constexpr Limits limits{.elements = 32U, .bytes = 2048U, .evaluations = 100U};
  const auto a = empirical(left.value(), lm.value(), limits);
  const auto b = empirical(right.value(), rm.value(), limits);
  VSS_CHECK(a && b);
  if (!a || !b) {
    return;
  }
  const std::array<WeightedLaw, 2> terms{{
      {.law = a.value(), .weight = 2.0},
      {.law = b.value(), .weight = 3.0},
  }};
  const auto law = mixture(terms, policy, limits);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  struct Point {
    Scalar x;
    Scalar mass;
    Scalar cdf;
  };
  constexpr std::array<Point, 7> points{{
      {.x = -1.0, .mass = 0.0, .cdf = 0.0},
      {.x = 0.0, .mass = 0.1, .cdf = 0.1},
      {.x = 1.0, .mass = 0.0, .cdf = 0.1},
      {.x = 2.0, .mass = 0.6, .cdf = 0.7},
      {.x = 3.0, .mass = 0.0, .cdf = 0.7},
      {.x = 4.0, .mass = 0.3, .cdf = 1.0},
      {.x = 5.0, .mass = 0.0, .cdf = 1.0},
  }};
  for (const auto& point : points) {
    const auto value = evaluate(law.value(), point.x, policy);
    VSS_CHECK(value);
    if (!value) {
      continue;
    }
    const auto matches = [](Scalar actual, Scalar expected) {
      return actual == expected || std::abs(actual - expected) < 2e-12;
    };
    const auto logProbability = [](Scalar p) {
      return p == 0.0 ? -std::numeric_limits<Scalar>::infinity() : std::log(p);
    };
    VSS_CHECK(matches(value.value().density_or_mass, point.mass));
    VSS_CHECK(matches(value.value().cdf, point.cdf));
    VSS_CHECK(matches(value.value().survival, 1.0 - point.cdf));
    VSS_CHECK(
        matches(value.value().log_density_or_mass, logProbability(point.mass)));
    VSS_CHECK(
        matches(value.value().log_tails.log_cdf, logProbability(point.cdf)));
    VSS_CHECK(matches(value.value().log_tails.log_survival,
                      logProbability(1.0 - point.cdf)));
  }
}
} // namespace

int main() {
  separatedNormalTails();
  integerMixtureEndpoints();
  atomicMixtureOverlappingSupport();
}
