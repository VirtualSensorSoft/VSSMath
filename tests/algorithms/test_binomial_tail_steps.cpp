#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/DistributionMoments.hpp>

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

void checkLog(Scalar actual, long double expected) {
  if (expected == 0.0L) {
    VSS_CHECK(std::isinf(actual) && actual < 0.0);
  } else {
    VSS_CHECK(std::abs(actual - static_cast<Scalar>(std::log(expected))) <=
              3e-10);
  }
}

// Repeated Bernoulli polynomial multiplication provides an independent
// finite-mass oracle, including both tails without subtracting from one.
void checkLaw(const Distribution& law, std::uint64_t trials, Scalar p) {
  std::array<long double, 65> mass{};
  mass[0] = 1.0L;
  for (std::uint64_t i = 0U; i < trials; ++i) {
    for (std::uint64_t k = i + 1U; k > 0U; --k) {
      mass.at(k) = mass.at(k) * (1.0L - p) + mass.at(k - 1U) * p;
    }
    mass[0] *= 1.0L - p;
  }
  for (std::uint64_t k = 0U; k <= trials; ++k) {
    long double lower = 0.0L;
    long double upper = 0.0L;
    for (std::uint64_t j = 0U; j <= trials; ++j) {
      if (j <= k) {
        lower += mass.at(j);
      } else {
        upper += mass.at(j);
      }
    }
    const auto at = static_cast<Scalar>(k);
    for (const Scalar x :
         {std::nextafter(at, -std::numeric_limits<Scalar>::infinity()), at,
          std::nextafter(at, std::numeric_limits<Scalar>::infinity())}) {
      const auto e = evaluate(law, x, policy);
      VSS_CHECK(e);
      if (!e) {
        continue;
      }
      const bool previous = x < at;
      const long double cdf = previous ? lower - mass.at(k) : lower;
      const long double sf = previous ? upper + mass.at(k) : upper;
      const long double pmf = x == at ? mass.at(k) : 0.0L;
      VSS_CHECK(std::abs(e.value().cdf - static_cast<Scalar>(cdf)) <= 3e-12);
      VSS_CHECK(std::abs(e.value().survival - static_cast<Scalar>(sf)) <=
                3e-12);
      VSS_CHECK(std::abs(e.value().density_or_mass -
                         static_cast<Scalar>(pmf)) <= 3e-12);
      checkLog(e.value().log_density_or_mass, pmf);
      checkLog(e.value().log_tails.log_cdf, cdf);
      checkLog(e.value().log_tails.log_survival, sf);
    }
    // For these small dyadic grids all CDF steps are exactly representable.
    if (trials <= 16U && p > 0.0 && p < 1.0 && k < trials) {
      const auto step = static_cast<Scalar>(lower);
      if (static_cast<long double>(step) == lower && step > 0.0 && step < 1.0) {
        for (const Scalar target :
             {std::nextafter(step, 0.0), step, std::nextafter(step, 1.0)}) {
          const auto q = quantile(law, target, policy);
          VSS_CHECK(q);
          if (q) {
            VSS_CHECK(q.value() ==
                      static_cast<Scalar>(target > step ? k + 1U : k));
          }
        }
      }
    }
  }
}

void checkCountMoments(const Distribution& law, std::uint64_t trials,
                       Scalar p) {
  constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 100U};
  const auto center = mean(law, policy, limits);
  const auto spread = variance(law, policy, limits);
  VSS_CHECK(center && spread);
  if (!center || !spread) {
    return;
  }
  // Sum of independent Bernoulli indicators, including degenerate endpoints.
  const long double expectedMean = static_cast<long double>(trials) * p;
  const long double expectedVariance = expectedMean * (1.0L - p);
  VSS_CHECK(std::abs(center.value() - expectedMean) <= 1.0e-13L);
  VSS_CHECK(std::abs(spread.value() - expectedVariance) <= 1.0e-13L);
}

void discreteTailAndStepGrid() {
  for (const Scalar p : {0.0, 0.25, 0.5, 1.0}) {
    const auto coin = bernoulli(p);
    VSS_CHECK(coin);
    if (coin) {
      checkLaw(coin.value(), 1U, p);
      checkCountMoments(coin.value(), 1U, p);
    }
    for (const std::uint64_t trials : {0U, 1U, 2U, 16U, 64U}) {
      const auto law = binomial(trials, p);
      VSS_CHECK(law);
      if (law) {
        checkLaw(law.value(), trials, p);
        checkCountMoments(law.value(), trials, p);
      }
    }
  }
}
} // namespace

int main() try {
  discreteTailAndStepGrid();
  return 0;
} catch (...) {
  return 1;
}
