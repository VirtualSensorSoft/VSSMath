#include "Test.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/DistributionMoments.hpp>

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
constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 100U};
constexpr Scalar infinity = std::numeric_limits<Scalar>::infinity();

long double logAdd(long double a, long double b) {
  if (a < b) {
    std::swap(a, b);
  }
  return a + std::log1p(std::exp(b - a));
}

void checkPositiveRate(const Distribution& law, Scalar rate, Scalar x) {
  const auto k = static_cast<Index>(std::floor(x));
  const auto logMass = [rate](Index count) {
    const auto n = static_cast<long double>(count);
    return -static_cast<long double>(rate) +
           (n * std::log(static_cast<long double>(rate))) - std::lgamma(n + 1);
  };
  long double lower = logMass(0U);
  for (Index i = 1U; i <= k; ++i) {
    lower = logAdd(lower, logMass(i));
  }
  long double upper = logMass(k + 1U);
  const auto limit =
      static_cast<Index>(std::ceil(rate + (20.0 * std::sqrt(rate)) + 100.0));
  for (Index i = k + 2U; i <= limit; ++i) {
    upper = logAdd(upper, logMass(i));
  }
  const auto result = evaluate(law, x, policy);
  VSS_CHECK(result.hasValue());
  if (!result) {
    return;
  }
  const auto& value = result.value();
  const bool integer = x == std::floor(x);
  VSS_CHECK(value.on_support == integer);
  if (integer) {
    VSS_CHECK(std::abs(value.log_density_or_mass - logMass(k)) <= 2.0e-9L);
    VSS_CHECK(std::abs(value.density_or_mass - std::exp(logMass(k))) <=
              2.0e-13L + (2.0e-11L * std::exp(logMass(k))));
  } else {
    VSS_CHECK(value.density_or_mass == 0.0);
    VSS_CHECK(value.log_density_or_mass == -infinity);
  }
  VSS_CHECK(std::abs(value.log_tails.log_cdf - lower) <= 2.0e-9L);
  VSS_CHECK(std::abs(value.log_tails.log_survival - upper) <= 2.0e-9L);
  const long double cdf = std::exp(lower);
  const long double survival = std::exp(upper);
  VSS_CHECK(std::abs(value.cdf - cdf) <= 2.0e-13L + (2.0e-11L * cdf));
  VSS_CHECK(std::abs(value.survival - survival) <=
            2.0e-13L + (2.0e-11L * survival));
  if (cdf >= 1.0e-280L && cdf <= 1.0e-8L) {
    VSS_CHECK(std::abs((value.cdf / cdf) - 1.0L) <= 2.0e-11L);
  }
  if (survival >= 1.0e-280L && survival <= 1.0e-8L) {
    VSS_CHECK(std::abs((value.survival / survival) - 1.0L) <= 2.0e-11L);
  }
}

void poissonSupportAndMoments() {
  for (const Scalar rate : {0.0, 1.0, 2.0, 15.0, 1000.0}) {
    const auto law = poisson(rate);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    const auto center = mean(law.value(), policy, limits);
    const auto spread = variance(law.value(), policy, limits);
    VSS_CHECK(center && spread);
    if (center && spread) {
      VSS_CHECK(center.value() == rate);
      VSS_CHECK(spread.value() == rate);
    }
    const auto negative = evaluate(law.value(), -1.0, policy);
    VSS_CHECK(negative);
    if (negative) {
      VSS_CHECK(!negative.value().on_support);
      VSS_CHECK(negative.value().density_or_mass == 0.0);
      VSS_CHECK(negative.value().log_density_or_mass == -infinity);
      VSS_CHECK(negative.value().cdf == 0.0 &&
                negative.value().survival == 1.0);
      VSS_CHECK(negative.value().log_tails.log_cdf == -infinity);
      VSS_CHECK(negative.value().log_tails.log_survival == 0.0);
    }
    if (rate == 0.0) {
      for (const Scalar x : {0.0, 0.5, 1.0, 1000.0}) {
        const auto result = evaluate(law.value(), x, policy);
        VSS_CHECK(result);
        if (result) {
          VSS_CHECK(result.value().on_support == (x == 0.0));
          VSS_CHECK(result.value().density_or_mass == (x == 0.0 ? 1.0 : 0.0));
          VSS_CHECK(result.value().log_density_or_mass ==
                    (x == 0.0 ? 0.0 : -infinity));
          VSS_CHECK(result.value().cdf == 1.0 &&
                    result.value().survival == 0.0);
          VSS_CHECK(result.value().log_tails.log_cdf == 0.0);
          VSS_CHECK(result.value().log_tails.log_survival == -infinity);
        }
      }
      continue;
    }
    for (const Scalar x : {0.0, 0.5, 1.0, 1.5, std::floor(rate),
                           rate + (3.0 * std::sqrt(rate))}) {
      checkPositiveRate(law.value(), rate, x);
    }
  }

  for (const Scalar rate : {-1.0, -std::numeric_limits<Scalar>::denorm_min()}) {
    const auto invalid = poisson(rate);
    VSS_CHECK(!invalid && invalid.status().code() == ErrorCode::InvalidDomain);
  }
  for (const Scalar rate :
       {infinity, -infinity, std::numeric_limits<Scalar>::quiet_NaN()}) {
    const auto invalid = poisson(rate);
    VSS_CHECK(!invalid && invalid.status().code() == ErrorCode::NonFiniteInput);
  }
  const auto largest = poisson(std::numeric_limits<Scalar>::max());
  VSS_CHECK(largest);
  if (largest) {
    const auto center = mean(largest.value(), policy, limits);
    const auto spread = variance(largest.value(), policy, limits);
    VSS_CHECK(center && spread);
    if (center && spread) {
      VSS_CHECK(center.value() == std::numeric_limits<Scalar>::max());
      VSS_CHECK(spread.value() == std::numeric_limits<Scalar>::max());
    }
  }
  const auto unit = poisson(1.0);
  VSS_CHECK(unit);
  if (unit) {
    constexpr Limits unavailable{
        .elements = 0U, .bytes = 0U, .evaluations = 0U};
    const auto center = mean(unit.value(), policy, unavailable);
    const auto spread = variance(unit.value(), policy, unavailable);
    VSS_CHECK(!center && center.status().code() == ErrorCode::ResourceLimit);
    VSS_CHECK(!spread && spread.status().code() == ErrorCode::ResourceLimit);
  }
}
} // namespace

int main() {
  try {
    poissonSupportAndMoments();
  } catch (...) {
    return 1;
  }
}
