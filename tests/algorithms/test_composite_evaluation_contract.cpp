#include "Test.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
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
constexpr Scalar infinity = std::numeric_limits<Scalar>::infinity();

void checkValue(const Distribution& law, Scalar x, Scalar density, Scalar cdf,
                Scalar survival) {
  const auto actual = evaluate(law, x, policy);
  VSS_CHECK(actual);
  if (!actual) {
    return;
  }
  const auto& value = actual.value();
  const auto check = [](Scalar observed, Scalar expected) {
    VSS_CHECK(std::abs(observed - expected) <= 3e-12 * (1.0 + expected));
  };
  const auto checkLog = [](Scalar observed, Scalar expected) {
    if (expected == 0.0) {
      VSS_CHECK(observed == -infinity);
    } else {
      VSS_CHECK(std::abs(observed - std::log(expected)) <= 3e-9);
    }
  };
  check(value.density_or_mass, density);
  check(value.cdf, cdf);
  check(value.survival, survival);
  checkLog(value.log_density_or_mass, density);
  checkLog(value.log_tails.log_cdf, cdf);
  checkLog(value.log_tails.log_survival, survival);
}

Scalar normalDensity(Scalar z, Scalar scale) {
  return std::exp(-0.5 * z * z) / (scale * std::sqrt(2.0 * std::numbers::pi));
}
Scalar normalCdf(Scalar z) { return 0.5 * std::erfc(-z / std::numbers::sqrt2); }
Scalar normalSurvival(Scalar z) {
  return 0.5 * std::erfc(z / std::numbers::sqrt2);
}

void continuousMixture() {
  const auto left = normal(-2.0, 0.5);
  const auto right = normal(3.0, 2.0);
  const auto ignored = bernoulli(0.25);
  VSS_CHECK(left && right && ignored);
  if (!left || !right || !ignored) {
    return;
  }
  for (const Scalar weight : {0.0, 0.25, 1.0, 4.0}) {
    const std::array<WeightedLaw, 3> terms{
        {{.law = left.value(), .weight = 1.0},
         {.law = right.value(), .weight = weight},
         {.law = ignored.value(), .weight = 0.0}}};
    const auto law = mixture(terms, policy);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    const Scalar a = 1.0 / (1.0 + weight);
    const Scalar b = weight / (1.0 + weight);
    for (const Scalar x : {-8.0, -4.0, -2.0, 0.0, 3.0, 7.0, 12.0}) {
      const Scalar z1 = (x + 2.0) / 0.5;
      const Scalar z2 = (x - 3.0) / 2.0;
      checkValue(law.value(), x,
                 (a * normalDensity(z1, 0.5)) + (b * normalDensity(z2, 2.0)),
                 (a * normalCdf(z1)) + (b * normalCdf(z2)),
                 (a * normalSurvival(z1)) + (b * normalSurvival(z2)));
    }
    checkValue(law.value(), -infinity, 0.0, 0.0, 1.0);
    checkValue(law.value(), infinity, 0.0, 1.0, 0.0);
    const auto nan =
        evaluate(law.value(), std::numeric_limits<Scalar>::quiet_NaN(), policy);
    VSS_CHECK(!nan && nan.status().code() == ErrorCode::NonFiniteInput);
  }
  const std::array<WeightedLaw, 2> mixed{
      {{.law = left.value(), .weight = 1.0},
       {.law = ignored.value(), .weight = 1.0}}};
  const auto incompatible = mixture(mixed, policy);
  VSS_CHECK(!incompatible &&
            incompatible.status().code() == ErrorCode::InvalidDomain);
  for (const Scalar weight :
       {-1.0, infinity, std::numeric_limits<Scalar>::quiet_NaN()}) {
    auto invalid = mixed;
    invalid[1].weight = weight;
    const auto result = mixture(invalid, policy);
    VSS_CHECK(!result);
  }
  auto zero = mixed;
  zero[0].weight = 0.0;
  zero[1].weight = 0.0;
  const auto noMass = mixture(zero, policy);
  VSS_CHECK(!noMass && noMass.status().code() == ErrorCode::InvalidDomain);
}

void discreteMixture() {
  const auto left = bernoulli(0.25);
  const auto right = bernoulli(0.75);
  VSS_CHECK(left && right);
  if (!left || !right) {
    return;
  }
  for (const Scalar weight : {0.0, 0.25, 1.0, 4.0}) {
    const std::array<WeightedLaw, 2> terms{
        {{.law = left.value(), .weight = 1.0},
         {.law = right.value(), .weight = weight}}};
    const auto law = mixture(terms, policy);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    const Scalar p = (0.25 + 0.75 * weight) / (1.0 + weight);
    checkValue(law.value(), -1.0, 0.0, 0.0, 1.0);
    checkValue(law.value(), 0.0, 1.0 - p, 1.0 - p, p);
    checkValue(law.value(), 0.5, 0.0, 1.0 - p, p);
    checkValue(law.value(), 1.0, p, 1.0, 0.0);
  }
  const std::array<WeightedLaw, 2> terms{
      {{.law = left.value(), .weight = 1.0},
       {.law = right.value(), .weight = 1.0}}};
  const auto limited = mixture(
      terms, policy, {.elements = 1U, .bytes = 1024U, .evaluations = 100U});
  VSS_CHECK(!limited && limited.status().code() == ErrorCode::ResourceLimit);
  const std::array<Distribution, 2> components{left.value(), right.value()};
  const auto noWork = finiteConvolution(
      components, policy, {.elements = 16U, .bytes = 1024U, .evaluations = 0U});
  VSS_CHECK(!noWork && noWork.status().code() == ErrorCode::InvalidDomain);
}

void discreteConvolution() {
  for (const Scalar p : {0.0, 0.25, 0.75, 1.0}) {
    for (const Scalar q : {0.0, 0.25, 0.75, 1.0}) {
      const auto a = bernoulli(p);
      const auto b = bernoulli(q);
      VSS_CHECK(a && b);
      if (!a || !b) {
        continue;
      }
      const std::array<Distribution, 2> terms{a.value(), b.value()};
      const auto law = finiteConvolution(terms, policy);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      const Scalar m0 = (1.0 - p) * (1.0 - q);
      const Scalar m1 = (p * (1.0 - q)) + (q * (1.0 - p));
      const Scalar m2 = p * q;
      for (const Scalar x : {-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0}) {
        Scalar mass = 0.0;
        Scalar cdf = 0.0;
        Scalar survival = 1.0;
        if (x == 0.0) {
          mass = m0;
        } else if (x == 1.0) {
          mass = m1;
        } else if (x == 2.0) {
          mass = m2;
        }
        if (x >= 2.0) {
          cdf = 1.0;
          survival = 0.0;
        } else if (x >= 1.0) {
          cdf = m0 + m1;
          survival = m2;
        } else if (x >= 0.0) {
          cdf = m0;
          survival = m1 + m2;
        }
        checkValue(law.value(), x, mass, cdf, survival);
      }
    }
  }
}

void mixedConvolution() {
  const auto gaussian = normal(1.0, 0.5);
  const auto coin = bernoulli(0.25);
  VSS_CHECK(gaussian && coin);
  if (!gaussian || !coin) {
    return;
  }
  const std::array<Distribution, 2> terms{gaussian.value(), coin.value()};
  const auto law = finiteConvolution(terms, policy);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  for (const Scalar x : {-3.0, -1.0, 0.0, 1.0, 1.5, 2.0, 3.0, 6.0}) {
    const Scalar z0 = (x - 1.0) / 0.5;
    const Scalar z1 = (x - 2.0) / 0.5;
    checkValue(law.value(), x,
               (0.75 * normalDensity(z0, 0.5)) +
                   (0.25 * normalDensity(z1, 0.5)),
               (0.75 * normalCdf(z0)) + (0.25 * normalCdf(z1)),
               (0.75 * normalSurvival(z0)) + (0.25 * normalSurvival(z1)));
  }
  checkValue(law.value(), -infinity, 0.0, 0.0, 1.0);
  checkValue(law.value(), infinity, 0.0, 1.0, 0.0);
}
} // namespace

int main() {
  try {
    continuousMixture();
    discreteMixture();
    discreteConvolution();
    mixedConvolution();
  } catch (...) {
    return 1;
  }
}
