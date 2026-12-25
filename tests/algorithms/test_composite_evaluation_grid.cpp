#include "Test.hpp"

#include <algorithm>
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

constexpr ProbabilityPolicy policy{
    {1e-13, 1e-13, 1000U, 10000U, std::nullopt}, 10000U, 2e-9};

void check(const Distribution& law, Scalar x, Scalar massOrDensity, Scalar cdf,
           Scalar survival) {
  const auto result = evaluate(law, x, policy);
  VSS_CHECK(result);
  if (!result) {
    return;
  }
  const auto& value = result.value();
  VSS_CHECK(std::abs(value.density_or_mass - massOrDensity) <= 3e-11);
  VSS_CHECK(std::abs(value.cdf - cdf) <= 3e-11);
  VSS_CHECK(std::abs(value.survival - survival) <= 3e-11);
  const auto checkLog = [](Scalar actual, Scalar expected) {
    if (expected == -std::numeric_limits<Scalar>::infinity()) {
      VSS_CHECK(std::isinf(actual) && actual < 0.0);
    } else {
      VSS_CHECK(std::abs(actual - expected) <= 2e-9);
    }
  };
  const Scalar negativeInfinity = -std::numeric_limits<Scalar>::infinity();
  checkLog(value.log_density_or_mass,
           massOrDensity == 0.0 ? negativeInfinity : std::log(massOrDensity));
  // The independently computed smaller tail retains precision when the
  // complementary ordinary probability rounds to one.
  const auto logSmallTail = [negativeInfinity](Scalar probability) {
    return probability == 0.0 ? negativeInfinity : std::log(probability);
  };
  Scalar logCdf = 0.0;
  Scalar logSurvival = 0.0;
  if (cdf <= survival) {
    logCdf = logSmallTail(cdf);
    logSurvival = std::log1p(-cdf);
  } else {
    logCdf = std::log1p(-survival);
    logSurvival = logSmallTail(survival);
  }
  checkLog(value.log_tails.log_cdf, logCdf);
  checkLog(value.log_tails.log_survival, logSurvival);
}

Scalar normalCdf(Scalar x) { return 0.5 * std::erfc(-x / std::numbers::sqrt2); }
Scalar normalSurvival(Scalar x) {
  return 0.5 * std::erfc(x / std::numbers::sqrt2);
}
Scalar normalDensity(Scalar x) {
  return std::exp(-0.5 * x * x) / std::sqrt(2 * std::numbers::pi);
}

void mixtures() {
  for (const Scalar a : {0.0, 0.25, 0.75, 1.0}) {
    for (const Scalar b : {0.0, 0.25, 0.75, 1.0}) {
      for (const Scalar w : {0.0, 0.25, 0.75, 1.0}) {
        const auto left = bernoulli(a);
        const auto right = bernoulli(b);
        VSS_CHECK(left && right);
        if (!left || !right) {
          continue;
        }
        const std::array<WeightedLaw, 2> terms{
            {{.law = left.value(), .weight = w},
             {.law = right.value(), .weight = 1 - w}}};
        const auto law = mixture(terms, policy);
        VSS_CHECK(law);
        if (!law) {
          continue;
        }
        const Scalar p = w * a + (1 - w) * b;
        for (const Scalar x : {-1.0, 0.0, 0.5, 1.0, 2.0}) {
          Scalar mass = 0.0;
          if (x == 0.0) {
            mass = 1.0 - p;
          } else if (x == 1.0) {
            mass = p;
          }
          Scalar lower = 0.0;
          Scalar upper = 1.0;
          if (x >= 1.0) {
            lower = 1.0;
            upper = 0.0;
          } else if (x >= 0.0) {
            lower = 1.0 - p;
            upper = p;
          }
          check(law.value(), x, mass, lower, upper);
        }
      }
    }
  }
  for (const Scalar location : {-2.0, 0.0, 3.0}) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      for (const Scalar w : {0.0, 0.25, 0.5, 0.75, 1.0}) {
        const auto left = normal(location - 3 * scale, scale);
        const auto right = normal(location + 3 * scale, scale);
        const auto unused = normal(location + 100 * scale, scale);
        VSS_CHECK(left && right && unused);
        if (!left || !right || !unused) {
          continue;
        }
        const std::array<WeightedLaw, 3> terms{
            {{.law = left.value(), .weight = w},
             {.law = unused.value(), .weight = 0},
             {.law = right.value(), .weight = 1 - w}}};
        const auto law = mixture(terms, policy);
        VSS_CHECK(law);
        if (!law) {
          continue;
        }
        for (const Scalar z : {-8.0, -3.0, 0.0, 3.0, 8.0}) {
          const Scalar l = z + 3;
          const Scalar r = z - 3;
          check(law.value(), location + scale * z,
                (w * normalDensity(l) + (1 - w) * normalDensity(r)) / scale,
                w * normalCdf(l) + (1 - w) * normalCdf(r),
                w * normalSurvival(l) + (1 - w) * normalSurvival(r));
        }
      }
    }
  }
}

void convolutions() {
  for (const Scalar a : {0.0, 0.25, 0.5, 0.75, 1.0}) {
    for (const Scalar b : {0.0, 0.25, 0.5, 0.75, 1.0}) {
      const auto left = bernoulli(a);
      const auto right = bernoulli(b);
      VSS_CHECK(left && right);
      if (!left || !right) {
        continue;
      }
      const std::array<Distribution, 2> terms{left.value(), right.value()};
      const auto law = finiteConvolution(terms, policy);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      const std::array<Scalar, 3> mass{(1 - a) * (1 - b),
                                       a * (1 - b) + b * (1 - a), a * b};
      for (const Scalar x : {-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0}) {
        Scalar pmf = 0.0;
        if (x == 0.0) {
          pmf = mass[0];
        } else if (x == 1.0) {
          pmf = mass[1];
        } else if (x == 2.0) {
          pmf = mass[2];
        }
        Scalar lower = 0.0;
        Scalar upper = 1.0;
        if (x >= 2.0) {
          lower = 1.0;
          upper = 0.0;
        } else if (x >= 1.0) {
          lower = mass[0] + mass[1];
          upper = mass[2];
        } else if (x >= 0.0) {
          lower = mass[0];
          upper = mass[1] + mass[2];
        }
        check(law.value(), x, pmf, lower, upper);
      }
    }
  }
  for (const Scalar a : {0.25, 1.0, 4.0}) {
    for (const Scalar b : {0.25, 1.0, 4.0}) {
      const auto left = uniform(-a, 0);
      const auto right = uniform(0, b);
      VSS_CHECK(left && right);
      if (!left || !right) {
        continue;
      }
      const std::array<Distribution, 2> terms{left.value(), right.value()};
      const auto law = finiteConvolution(terms, policy);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      const auto square = [](Scalar x) {
        return std::max(0.0, x) * std::max(0.0, x);
      };
      for (const Scalar z : {0.0, 0.125, 0.25, 0.5, 0.75, 0.875, 1.0}) {
        const Scalar t = z * (a + b);
        const Scalar cdf =
            (square(t) - square(t - a) - square(t - b) + square(t - a - b)) /
            (2 * a * b);
        const auto ramp = [](Scalar x) { return std::max(0.0, x); };
        const Scalar density =
            (ramp(t) - ramp(t - a) - ramp(t - b) + ramp(t - a - b)) / (a * b);
        check(law.value(), t - a, density, cdf, 1 - cdf);
      }
    }
  }
  for (const Scalar weight : {0.25, 0.5, 0.75}) {
    const auto left = normal(0, 1);
    const auto right = bernoulli(weight);
    VSS_CHECK(left && right);
    if (!left || !right) {
      continue;
    }
    const std::array<Distribution, 2> terms{left.value(), right.value()};
    const auto law = finiteConvolution(terms, policy);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    for (const Scalar x : {-8.0, -3.0, 0.0, 0.5, 1.0, 3.0, 8.0}) {
      check(law.value(), x,
            (1 - weight) * normalDensity(x) + weight * normalDensity(x - 1),
            (1 - weight) * normalCdf(x) + weight * normalCdf(x - 1),
            (1 - weight) * normalSurvival(x) + weight * normalSurvival(x - 1));
    }
  }
}
} // namespace

int main() try {
  mixtures();
  convolutions();
} catch (...) {
  return 1;
}
