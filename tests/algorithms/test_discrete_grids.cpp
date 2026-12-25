#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/DistributionMoments.hpp>

using namespace vss::math;
using namespace vss::math::probability;

namespace {
constexpr std::array<Scalar, 9> probabilities{
    0.0, 1.0 / 4096.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 1.0 / 4096.0, 1.0};
ProbabilityPolicy policy() {
  return {{1.0e-13, 1.0e-13, 1000U, 10000U, std::nullopt}, 10000U, 2.0e-9};
}
} // namespace

namespace {
void checkDiscreteStepTails(const Distribution& law,
                            std::span<const long double> masses) {
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  // Infinite query endpoints carry exact tail and log-tail conventions,
  // including deterministic zero/one-probability laws.
  for (const Scalar x : {-infinity, infinity}) {
    const auto result = evaluate(law, x, policy());
    VSS_CHECK(result);
    if (!result) {
      continue;
    }
    const auto& value = result.value();
    VSS_CHECK(value.density_or_mass == 0.0);
    VSS_CHECK(value.log_density_or_mass == -infinity);
    VSS_CHECK(value.cdf == (x < 0 ? 0.0 : 1.0));
    VSS_CHECK(value.survival == (x < 0 ? 1.0 : 0.0));
    VSS_CHECK(value.log_tails.log_cdf == (x < 0 ? -infinity : 0.0));
    VSS_CHECK(value.log_tails.log_survival == (x < 0 ? 0.0 : -infinity));
  }
  const auto checkLog = [](Scalar actual, long double expected) {
    if (expected == -std::numeric_limits<long double>::infinity()) {
      VSS_CHECK(std::isinf(actual) && actual < 0.0);
    } else {
      VSS_CHECK(std::abs(static_cast<long double>(actual) - expected) <=
                2.0e-9L);
    }
  };
  for (std::size_t step = 0U; step < masses.size(); ++step) {
    const auto integer = static_cast<Scalar>(step);
    for (const Scalar x : {std::nextafter(integer, -infinity), integer,
                           std::nextafter(integer, infinity)}) {
      long double lower = 0.0L;
      long double upper = 0.0L;
      long double mass = 0.0L;
      for (std::size_t k = 0U; k < masses.size(); ++k) {
        const auto atom = static_cast<Scalar>(k);
        if (atom <= x) {
          lower += masses[k];
        } else {
          upper += masses[k];
        }
        if (atom == x) {
          mass = masses[k];
        }
      }
      const auto result = evaluate(law, x, policy());
      VSS_CHECK(result);
      if (!result) {
        continue;
      }
      const auto& value = result.value();
      const auto checkProbability = [](Scalar actual, long double expected) {
        VSS_CHECK(std::abs(static_cast<long double>(actual) - expected) <=
                  2.0e-11L * expected + 1.0e-300L);
      };
      checkProbability(value.density_or_mass, mass);
      checkProbability(value.cdf, lower);
      checkProbability(value.survival, upper);
      const long double negativeInfinity =
          -std::numeric_limits<long double>::infinity();
      checkLog(value.log_density_or_mass,
               mass == 0.0L ? negativeInfinity : std::log(mass));
      // Sum each tail independently and use the smaller one for log(1-q).
      const auto logSmallTail = [negativeInfinity](long double probability) {
        return probability == 0.0L ? negativeInfinity : std::log(probability);
      };
      long double logLower = 0.0L;
      long double logUpper = 0.0L;
      if (lower <= upper) {
        logLower = logSmallTail(lower);
        logUpper = std::log1p(-lower);
      } else {
        logLower = std::log1p(-upper);
        logUpper = logSmallTail(upper);
      }
      checkLog(value.log_tails.log_cdf, logLower);
      checkLog(value.log_tails.log_survival, logUpper);
    }
  }
}

void binomialGrid() {
  constexpr Limits limits{16U, 1024U, 100U};
  const auto invalid = ErrorCode::InvalidDomain;
  VSS_CHECK(bernoulli(-0.25).status().code() == invalid);
  VSS_CHECK(binomial(2U, 1.25).status().code() == invalid);
  for (const std::uint64_t n : {0ULL, 1ULL, 2ULL, 16ULL, 64ULL}) {
    for (const Scalar p : {0.0, 0.25, 0.5, 1.0}) {
      const auto law = binomial(n, p);
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      const auto m = mean(law.value(), policy(), limits);
      const auto v = variance(law.value(), policy(), limits);
      VSS_CHECK(m.hasValue() && v.hasValue());
      if (m && v) {
        VSS_CHECK(std::abs(m.value() - static_cast<Scalar>(n) * p) <= 1.0e-12);
        VSS_CHECK(std::abs(v.value() -
                           static_cast<Scalar>(n) * p * (1.0 - p)) <= 1.0e-12);
      }
      std::array<long double, 65> masses{};
      masses[0] = std::pow(1.0L - p, static_cast<int>(n));
      if (p == 1.0) {
        masses.at(static_cast<std::size_t>(n)) = 1.0L;
      } else {
        for (std::uint64_t k = 0; k < n; ++k) {
          masses.at(static_cast<std::size_t>(k + 1)) =
              masses.at(static_cast<std::size_t>(k)) * (n - k) / (k + 1) * p /
              (1.0L - p);
        }
      }
      checkDiscreteStepTails(
          law.value(),
          std::span{masses}.first(static_cast<std::size_t>(n + 1U)));
      long double cumulative = 0.0L;
      for (std::uint64_t k = 0; k <= n; ++k) {
        const auto mass = masses.at(static_cast<std::size_t>(k));
        cumulative += mass;
        for (const Scalar x :
             {static_cast<Scalar>(k), static_cast<Scalar>(k) + 0.5}) {
          const auto e = evaluate(law.value(), x, policy());
          VSS_CHECK(e.hasValue());
          if (e) {
            VSS_CHECK(std::abs(e.value().cdf -
                               static_cast<Scalar>(cumulative)) <= 2.0e-12);
            VSS_CHECK(std::abs(e.value().density_or_mass -
                               (x == static_cast<Scalar>(k)
                                    ? static_cast<Scalar>(mass)
                                    : 0.0)) <= 2.0e-12);
          }
        }
      }
      for (const Scalar target : probabilities) {
        const auto q = quantile(law.value(), target, policy());
        VSS_CHECK(q.hasValue());
        if (!q) {
          continue;
        }
        long double total = 0.0L;
        std::uint64_t expected = 0;
        if (target == 1.0) {
          expected = p == 0.0 ? 0U : n;
        } else if (target > 0.0) {
          for (std::uint64_t k = 0; k <= n; ++k) {
            total += masses.at(static_cast<std::size_t>(k));
            if (total >= static_cast<long double>(target)) {
              expected = k;
              break;
            }
          }
        } else {
          expected = p == 1.0 ? n : 0U;
        }
        VSS_CHECK(q.value() == static_cast<Scalar>(expected));
      }
      constexpr Index draws = 4096U;
      // Union bound for the declared family-grid experiments.
      const Scalar delta = std::sqrt(std::log(2.0 * 65536.0 / 0.001) /
                                     (2.0 * static_cast<Scalar>(draws))) +
                           1.0e-8;
      const auto seed = std::uint64_t{0x42494E4F4D000000ULL} + n * 4U +
                        static_cast<std::uint64_t>(p * 4.0);
      Rng rng(seed);
      Rng replay(seed);
      Rng expectedState(seed);
      std::array<Index, 65> counts{};
      for (Index i = 0U; i < draws; ++i) {
        const auto a = sample(law.value(), rng, policy());
        const auto b = sample(law.value(), replay, policy());
        VSS_CHECK(a.hasValue() && b.hasValue());
        if (!a || !b) {
          continue;
        }
        VSS_CHECK(a.value() == b.value());
        const Scalar x = a.value();
        VSS_CHECK(x >= 0.0 && x <= static_cast<Scalar>(n) &&
                  x == std::floor(x));
        if (x >= 0.0 && x <= static_cast<Scalar>(n) && x == std::floor(x)) {
          ++counts.at(static_cast<std::size_t>(x));
        }
      }
      long double observed = 0.0L;
      long double reference = 0.0L;
      for (std::uint64_t k = 0; k <= n; ++k) {
        observed +=
            static_cast<long double>(counts.at(static_cast<std::size_t>(k))) /
            draws;
        reference += masses.at(static_cast<std::size_t>(k));
        VSS_CHECK(std::abs(observed - reference) <= delta);
      }
      for (Index i = 0; i < draws; ++i) {
        static_cast<void>(expectedState.next());
      }
      const auto nextWord = expectedState.next();
      VSS_CHECK(rng.next() == nextWord && replay.next() == nextWord);
    }
  }
  for (const Scalar p : {0.0, 0.25, 0.5, 1.0}) {
    const auto law = bernoulli(p);
    VSS_CHECK(law.hasValue());
    if (law) {
      const std::array<long double, 2U> masses{1.0L - p, p};
      checkDiscreteStepTails(law.value(), masses);
      const auto m = mean(law.value(), policy(), limits);
      const auto v = variance(law.value(), policy(), limits);
      VSS_CHECK(m.hasValue() && v.hasValue());
      if (m && v) {
        VSS_CHECK(std::abs(m.value() - p) <= 1.0e-12);
        VSS_CHECK(std::abs(v.value() - p * (1.0 - p)) <= 1.0e-12);
      }
      for (const Scalar target : probabilities) {
        const auto q = quantile(law.value(), target, policy());
        VSS_CHECK(q.hasValue());
        if (q) {
          Scalar expected = 0.0;
          if (target == 0.0) {
            expected = p == 1.0 ? 1.0 : 0.0;
          } else if (target == 1.0) {
            expected = p == 0.0 ? 0.0 : 1.0;
          } else {
            expected = target <= 1.0 - p ? 0.0 : 1.0;
          }
          VSS_CHECK(q.value() == expected);
        }
      }
      constexpr Index draws = 4096U;
      const Scalar delta = std::sqrt(std::log(2.0 * 65536.0 / 0.001) /
                                     (2.0 * static_cast<Scalar>(draws))) +
                           1.0e-8;
      const auto seed = std::uint64_t{0x4245524E4F554C00ULL} +
                        static_cast<std::uint64_t>(p * 4.0);
      Rng rng(seed);
      Rng replay(seed);
      Rng expectedState(seed);
      Index zeros = 0U;
      for (Index i = 0; i < draws; ++i) {
        const auto a = sample(law.value(), rng, policy());
        const auto b = sample(law.value(), replay, policy());
        VSS_CHECK(a.hasValue() && b.hasValue());
        if (a && b) {
          VSS_CHECK(a.value() == b.value() &&
                    (a.value() == 0.0 || a.value() == 1.0));
          if (a.value() == 0.0) {
            ++zeros;
          }
        }
        static_cast<void>(expectedState.next());
      }
      VSS_CHECK(std::abs(static_cast<Scalar>(zeros) / draws - (1.0 - p)) <=
                delta);
      const auto nextWord = expectedState.next();
      VSS_CHECK(rng.next() == nextWord && replay.next() == nextWord);
      for (const Scalar x : {-0.5, 0.0, 0.5, 1.0, 1.5}) {
        const auto e = evaluate(law.value(), x, policy());
        VSS_CHECK(e.hasValue());
        if (e) {
          Scalar c = 1.0;
          if (x < 0.0) {
            c = 0.0;
          } else if (x < 1.0) {
            c = 1.0 - p;
          }
          Scalar expectedMass = 0.0;
          if (x == 0.0) {
            expectedMass = 1.0 - p;
          } else if (x == 1.0) {
            expectedMass = p;
          }
          VSS_CHECK(std::abs(e.value().cdf - c) <= 1.0e-12);
          VSS_CHECK(std::abs(e.value().density_or_mass - expectedMass) <=
                    1.0e-12);
        }
      }
    }
  }
}
void poissonLogMassGrid() {
  for (const Scalar rate : {0.0, 1.0, 2.0, 15.0, 1000.0}) {
    const auto law = poisson(rate);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    const auto atZero = evaluate(law.value(), 0.0, policy());
    const auto atOne = evaluate(law.value(), 1.0, policy());
    VSS_CHECK(atZero && atOne);
    if (!atZero || !atOne) {
      continue;
    }
    VSS_CHECK(std::abs(atZero.value().log_density_or_mass + rate) <= 1.0e-12);
    if (rate == 0.0) {
      VSS_CHECK(atOne.value().density_or_mass == 0.0);
      VSS_CHECK(std::isinf(atOne.value().log_density_or_mass));
      VSS_CHECK(atOne.value().log_density_or_mass < 0.0);
      continue;
    }
    // P(X=1) = rate * exp(-rate), evaluated in log space at large rates.
    const Scalar expectedLog = std::log(rate) - rate;
    VSS_CHECK(std::abs(atOne.value().log_density_or_mass - expectedLog) <=
              2.0e-12);
    VSS_CHECK(std::abs(atOne.value().density_or_mass - std::exp(expectedLog)) <=
              2.0e-15);
  }
}

} // namespace

int main() {
  try {
    binomialGrid();
    poissonLogMassGrid();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.bernoulli.construct
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.bernoulli.evaluate
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.bernoulli.quantile
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.bernoulli.sample
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.bernoulli.mean
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.bernoulli.variance
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.binomial.construct
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.binomial.evaluate
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.binomial.quantile
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.binomial.sample
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.binomial.mean
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.binomial.variance
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.poisson.evaluate
