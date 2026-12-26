#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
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

// Compute the smaller Gaussian tail independently using the Mills-ratio
// expansion once erfc would lose the tail to underflow.
Scalar normalLogSmallTail(Scalar z) {
  if (z < 12.0) {
    return std::log(0.5 * std::erfc(z / std::numbers::sqrt2));
  }
  const Scalar inverseSquare = 1.0 / (z * z);
  Scalar term = 1.0;
  Scalar series = 1.0;
  for (int k = 1; k <= 16; ++k) {
    term *= (-(static_cast<Scalar>(2 * k) - 1.0)) * inverseSquare;
    series += term;
  }
  return (-0.5 * z * z) - std::log(z) -
         (0.5 * std::log(2.0 * std::numbers::pi)) + std::log(series);
}

Scalar normalLogCdf(Scalar z) {
  const Scalar small = normalLogSmallTail(std::abs(z));
  return z <= 0.0 ? small : std::log1p(-std::exp(small));
}

Scalar logSum(Scalar a, Scalar b) {
  const Scalar larger = std::max(a, b);
  return larger + std::log1p(std::exp(std::min(a, b) - larger));
}

void separatedMixtureLogTails() {
  for (const Scalar scale : {0.25, 1.0, 4.0}) {
    const auto left = normal(-40.0 * scale, scale);
    const auto right = normal(40.0 * scale, scale);
    VSS_CHECK(left && right);
    if (!left || !right) {
      continue;
    }
    const std::array<WeightedLaw, 2> terms{
        {{.law = left.value(), .weight = 1.0},
         {.law = right.value(), .weight = 3.0}}};
    const auto law = mixture(terms, policy);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    const Scalar leftWeight = std::log(0.25);
    const Scalar rightWeight = std::log(0.75);
    for (const Scalar z : {-80.0, -40.0, -20.0, 0.0, 20.0, 40.0, 80.0}) {
      const auto actual = evaluate(law.value(), z * scale, policy);
      VSS_CHECK(actual);
      if (!actual) {
        continue;
      }
      const Scalar a = z + 40.0;
      const Scalar b = z - 40.0;
      const Scalar logNormalConstant =
          -std::log(scale) - (0.5 * std::log(2.0 * std::numbers::pi));
      const Scalar logDensity =
          logSum(leftWeight - (0.5 * a * a), rightWeight - (0.5 * b * b)) +
          logNormalConstant;
      const Scalar logCdf =
          logSum(leftWeight + normalLogCdf(a), rightWeight + normalLogCdf(b));
      const Scalar logSurvival =
          logSum(leftWeight + normalLogCdf(-a), rightWeight + normalLogCdf(-b));
      const auto checkLog = [](Scalar observed, Scalar expected) {
        VSS_CHECK(std::abs(observed - expected) <= 2.0e-9);
      };
      checkLog(actual.value().log_density_or_mass, logDensity);
      checkLog(actual.value().log_tails.log_cdf, logCdf);
      checkLog(actual.value().log_tails.log_survival, logSurvival);
      const auto checkProbability = [](Scalar observed, Scalar logExpected) {
        const Scalar expected = std::exp(logExpected);
        VSS_CHECK(std::abs(observed - expected) <=
                  (3.0e-12 * expected) +
                      std::numeric_limits<Scalar>::denorm_min());
      };
      checkProbability(actual.value().density_or_mass, logDensity);
      checkProbability(actual.value().cdf, logCdf);
      checkProbability(actual.value().survival, logSurvival);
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
// Use the same parameter cells as the evaluation grids. Quantile references
// are independent finite masses or analytic/independently inverted CDFs.
constexpr std::array<Scalar, 9> probabilities{
    0.0, 1.0 / 4096.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 1.0 / 4096.0, 1.0};

void discreteQuantiles(const Distribution& law,
                       const std::array<Scalar, 3>& masses) {
  Index first = 0U;
  Index last = masses.size() - 1U;
  while (first < last && masses.at(first) == 0.0) {
    ++first;
  }
  while (last > first && masses.at(last) == 0.0) {
    --last;
  }
  for (const Scalar p : probabilities) {
    Index expected = first;
    Scalar cumulative = masses.at(first);
    while (expected < last && cumulative < p) {
      cumulative += masses.at(++expected);
    }
    const auto actual = quantile(law, p, policy);
    VSS_CHECK(actual);
    if (actual) {
      VSS_CHECK(actual.value() == static_cast<Scalar>(expected));
    }
  }
}

void discreteCompositeQuantiles() {
  for (const Scalar a : {0.0, 0.25, 0.5, 0.75, 1.0}) {
    for (const Scalar b : {0.0, 0.25, 0.5, 0.75, 1.0}) {
      const auto left = bernoulli(a);
      const auto right = bernoulli(b);
      VSS_CHECK(left && right);
      if (!left || !right) {
        continue;
      }
      for (const Scalar w : {0.0, 0.25, 0.5, 0.75, 1.0}) {
        const std::array<WeightedLaw, 2> terms{
            {{.law = left.value(), .weight = w},
             {.law = right.value(), .weight = 1.0 - w}}};
        const auto law = mixture(terms, policy);
        VSS_CHECK(law);
        if (law) {
          const Scalar massOne = w * a + (1.0 - w) * b;
          discreteQuantiles(law.value(), {1.0 - massOne, massOne, 0.0});
        }
      }
      const std::array<Distribution, 2> terms{left.value(), right.value()};
      const auto sum = finiteConvolution(terms, policy);
      VSS_CHECK(sum);
      if (sum) {
        discreteQuantiles(sum.value(), {(1.0 - a) * (1.0 - b),
                                        a * (1.0 - b) + b * (1.0 - a), a * b});
      }
    }
  }
}

void continuousCompositeQuantiles() {
  for (const Scalar location : {-2.0, 0.0, 3.0}) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      const auto left = normal(location - 3.0 * scale, scale);
      const auto right = normal(location + 3.0 * scale, scale);
      VSS_CHECK(left && right);
      if (!left || !right) {
        continue;
      }
      for (const Scalar w : {0.0, 0.25, 0.5, 0.75, 1.0}) {
        const std::array<WeightedLaw, 2> terms{
            {{.law = left.value(), .weight = w},
             {.law = right.value(), .weight = 1.0 - w}}};
        const auto law = mixture(terms, policy);
        VSS_CHECK(law);
        if (!law) {
          continue;
        }
        for (const Scalar p : probabilities) {
          const auto actual = quantile(law.value(), p, policy);
          VSS_CHECK(actual);
          if (!actual) {
            continue;
          }
          if (p == 0.0 || p == 1.0) {
            VSS_CHECK(std::isinf(actual.value()));
            VSS_CHECK(std::signbit(actual.value()) == (p == 0.0));
            continue;
          }
          Scalar low = -12.0;
          Scalar high = 12.0;
          for (int step = 0; step < 100; ++step) {
            const Scalar z = std::midpoint(low, high);
            const bool below =
                p <= 0.5
                    ? w * normalCdf(z + 3.0) + (1.0 - w) * normalCdf(z - 3.0) <
                          p
                    : w * normalSurvival(z + 3.0) +
                              (1.0 - w) * normalSurvival(z - 3.0) >
                          1.0 - p;
            if (below) {
              low = z;
            } else {
              high = z;
            }
          }
          const Scalar standardized = (actual.value() - location) / scale;
          VSS_CHECK(std::abs(standardized - std::midpoint(low, high)) <= 2e-8);
          const Scalar tail =
              p <= 0.5 ? w * normalCdf(standardized + 3.0) +
                             (1.0 - w) * normalCdf(standardized - 3.0)
                       : w * normalSurvival(standardized + 3.0) +
                             (1.0 - w) * normalSurvival(standardized - 3.0);
          VSS_CHECK(tail > 0.0);
          if (tail > 0.0) {
            VSS_CHECK(std::abs(std::log(tail) -
                               std::log(std::min(p, 1.0 - p))) <= 2e-9);
          }
        }
      }
    }
  }

  for (const Scalar a : {0.25, 1.0, 4.0}) {
    for (const Scalar b : {0.25, 1.0, 4.0}) {
      const auto left = uniform(-a, 0.0);
      const auto right = uniform(0.0, b);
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
      const Scalar threshold = std::min(a, b) / (2.0 * std::max(a, b));
      for (const Scalar p : probabilities) {
        const auto actual = quantile(law.value(), p, policy);
        VSS_CHECK(actual);
        if (!actual) {
          continue;
        }
        Scalar offset = 0.0;
        if (p < threshold) {
          offset = std::sqrt(2.0 * a * b * p);
        } else if (p > 1.0 - threshold) {
          offset = a + b - std::sqrt(2.0 * a * b * (1.0 - p));
        } else {
          offset = std::max(a, b) * p + std::min(a, b) / 2.0;
        }
        VSS_CHECK(std::abs(actual.value() - (offset - a)) <= 2e-9 * (a + b));
      }
    }
  }
}
// At a mixture weight, the two tiny opposing tails determine the quantile.
// Subtracting the rounded mixture CDF from the target loses both tails.
void separatedNormalMixtureQuantiles() {
  for (const Scalar scale : {0.25, 1.0, 4.0}) {
    const auto left = normal(-40.0 * scale, scale);
    const auto right = normal(40.0 * scale, scale);
    VSS_CHECK(left && right);
    if (!left || !right) {
      continue;
    }
    for (const Scalar weight : {0.25, 0.5, 0.75}) {
      const std::array<WeightedLaw, 2> terms{
          {{.law = left.value(), .weight = weight},
           {.law = right.value(), .weight = 1.0 - weight}}};
      const auto law = mixture(terms, policy);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      for (const Scalar probability : probabilities) {
        const auto actual = quantile(law.value(), probability, policy);
        VSS_CHECK(actual);
        if (!actual) {
          continue;
        }
        if (probability == 0.0 || probability == 1.0) {
          VSS_CHECK(std::isinf(actual.value()));
          VSS_CHECK(std::signbit(actual.value()) == (probability == 0.0));
          continue;
        }
        Scalar low = -60.0;
        Scalar high = 60.0;
        for (int step = 0; step < 100; ++step) {
          const Scalar z = std::midpoint(low, high);
          bool below = false;
          if (probability == weight) {
            const Scalar positive =
                std::log1p(-weight) + normalLogCdf(z - 40.0);
            const Scalar negative = std::log(weight) + normalLogCdf(-z - 40.0);
            below = positive < negative;
          } else if (probability <= 0.5) {
            below = weight * normalCdf(z + 40.0) +
                        (1.0 - weight) * normalCdf(z - 40.0) <
                    probability;
          } else {
            below = weight * normalSurvival(z + 40.0) +
                        (1.0 - weight) * normalSurvival(z - 40.0) >
                    1.0 - probability;
          }
          if (below) {
            low = z;
          } else {
            high = z;
          }
        }
        VSS_CHECK(std::abs(actual.value() / scale - std::midpoint(low, high)) <=
                  2e-8);
      }
    }
  }
}
void normalCoinConvolutionQuantiles() {
  const auto gaussian = normal(0.0, 1.0);
  VSS_CHECK(gaussian);
  if (!gaussian) {
    return;
  }
  for (const Scalar weight : {0.25, 0.5, 0.75}) {
    const auto coin = bernoulli(weight);
    VSS_CHECK(coin);
    if (!coin) {
      continue;
    }
    const std::array<Distribution, 2> terms{gaussian.value(), coin.value()};
    const auto law = finiteConvolution(terms, policy);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    for (const Scalar probability : probabilities) {
      const auto actual = quantile(law.value(), probability, policy);
      VSS_CHECK(actual);
      if (!actual) {
        continue;
      }
      if (probability == 0.0 || probability == 1.0) {
        VSS_CHECK(std::isinf(actual.value()));
        VSS_CHECK(std::signbit(actual.value()) == (probability == 0.0));
        continue;
      }
      Scalar low = -12.0;
      Scalar high = 13.0;
      for (int step = 0; step < 100; ++step) {
        const Scalar x = std::midpoint(low, high);
        const bool below =
            probability <= 0.5
                ? (1.0 - weight) * normalCdf(x) + weight * normalCdf(x - 1.0) <
                      probability
                : (1.0 - weight) * normalSurvival(x) +
                          weight * normalSurvival(x - 1.0) >
                      1.0 - probability;
        if (below) {
          low = x;
        } else {
          high = x;
        }
      }
      VSS_CHECK(std::abs(actual.value() - std::midpoint(low, high)) <= 2e-8);
    }
  }
}
} // namespace

int main() try {
  mixtures();
  separatedMixtureLogTails();
  convolutions();
  discreteCompositeQuantiles();
  continuousCompositeQuantiles();
  separatedNormalMixtureQuantiles();
  normalCoinConvolutionQuantiles();
} catch (...) {
  return 1;
}
