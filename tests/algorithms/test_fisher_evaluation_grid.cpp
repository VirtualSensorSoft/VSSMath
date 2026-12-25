#include "Test.hpp"

#include <array>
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

void fisherEvaluation() {
  constexpr std::array<std::array<int, 2>, 4> degrees{
      {{{2, 2}}, {{2, 4}}, {{4, 2}}, {{8, 16}}}};
  for (const auto& pair : degrees) {
    const auto law = fisherF(pair[0], pair[1]);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    const int a = pair[0] / 2;
    const int b = pair[1] / 2;
    const int n = a + b - 1;
    const long double logBeta = std::lgamma(static_cast<long double>(a)) +
                                std::lgamma(static_cast<long double>(b)) -
                                std::lgamma(static_cast<long double>(a + b));
    for (const Scalar x : {0.01, 0.5, 1.0, 2.0, 100.0}) {
      const auto actual = evaluate(law.value(), x, policy);
      VSS_CHECK(actual);
      if (!actual) {
        continue;
      }
      const long double ratio = static_cast<long double>(pair[0]) * x / pair[1];
      const long double y = ratio / (1.0L + ratio);
      const long double complement = 1.0L / (1.0L + ratio);
      long double lower = 0.0L;
      long double upper = 0.0L;
      long double choose = 1.0L;
      for (int j = 0; j <= n; ++j) {
        const long double term =
            choose * std::pow(y, j) * std::pow(complement, n - j);
        if (j < a) {
          upper += term;
        } else {
          lower += term;
        }
        choose *= static_cast<long double>(n - j) / (j + 1);
      }
      const long double logDensity =
          (a * std::log(static_cast<long double>(pair[0]) / pair[1])) +
          ((a - 1) * std::log(static_cast<long double>(x))) -
          ((a + b) * std::log1p(ratio)) - logBeta;
      const auto& value = actual.value();
      VSS_CHECK(std::abs(value.log_density_or_mass - logDensity) <= 2.0e-9L);
      VSS_CHECK(std::abs(value.log_tails.log_cdf - std::log(lower)) <= 2.0e-9L);
      VSS_CHECK(std::abs(value.log_tails.log_survival - std::log(upper)) <=
                2.0e-9L);
      VSS_CHECK(std::abs(value.cdf - lower) <= 2.0e-13L + (2.0e-11L * lower));
      VSS_CHECK(std::abs(value.survival - upper) <=
                2.0e-13L + (2.0e-11L * upper));
      VSS_CHECK(std::abs(value.density_or_mass - std::exp(logDensity)) <=
                2.0e-13L + (2.0e-11L * std::exp(logDensity)));
      const auto reciprocal = fisherF(pair[1], pair[0]);
      VSS_CHECK(reciprocal);
      if (reciprocal) {
        const auto swapped = evaluate(reciprocal.value(), 1.0 / x, policy);
        VSS_CHECK(swapped);
        if (swapped) {
          VSS_CHECK(std::abs(value.log_tails.log_cdf -
                             swapped.value().log_tails.log_survival) <= 2.0e-9);
          VSS_CHECK(std::abs(value.log_tails.log_survival -
                             swapped.value().log_tails.log_cdf) <= 2.0e-9);
        }
      }
    }
    const auto zero = evaluate(law.value(), 0.0, policy);
    const auto negative = evaluate(law.value(), -1.0, policy);
    const auto infinite =
        evaluate(law.value(), std::numeric_limits<Scalar>::infinity(), policy);
    VSS_CHECK(zero && negative && infinite);
    if (zero && negative && infinite) {
      VSS_CHECK(zero.value().cdf == 0.0 && zero.value().survival == 1.0);
      VSS_CHECK(std::abs(zero.value().density_or_mass - (a == 1 ? 1.0 : 0.0)) <=
                2.0e-13);
      VSS_CHECK(negative.value().cdf == 0.0 &&
                negative.value().survival == 1.0);
      VSS_CHECK(infinite.value().cdf == 1.0 &&
                infinite.value().survival == 0.0);
      VSS_CHECK(infinite.value().log_tails.log_survival ==
                -std::numeric_limits<Scalar>::infinity());
    }
  }
}
void fisherMomentThresholds() {
  constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 100U};
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  for (const Scalar d1 : {2.0, 4.0, 8.0}) {
    for (const Scalar threshold : {2.0, 4.0}) {
      for (const Scalar d2 : {std::nextafter(threshold, 0.0), threshold,
                              std::nextafter(threshold, infinity)}) {
        const auto law = fisherF(d1, d2);
        VSS_CHECK(law);
        if (!law) {
          continue;
        }
        const auto m = mean(law.value(), policy, limits);
        const auto v = variance(law.value(), policy, limits);
        if (d2 <= 2.0) {
          VSS_CHECK(!m && m.status().code() == ErrorCode::InvalidDomain);
        } else {
          const long double expected =
              static_cast<long double>(d2) / (d2 - 2.0);
          VSS_CHECK(m && std::abs((m.value() / expected) - 1.0L) < 1.0e-12L);
        }
        if (d2 <= 4.0) {
          VSS_CHECK(!v && v.status().code() == ErrorCode::InvalidDomain);
        } else {
          const long double delta = static_cast<long double>(d2) - 2.0L;
          const long double expected =
              2.0L * d2 * d2 * (d1 + static_cast<long double>(d2) - 2.0L) /
              (d1 * delta * delta * (static_cast<long double>(d2) - 4.0L));
          VSS_CHECK(v && std::abs((v.value() / expected) - 1.0L) < 1.0e-12L);
        }
      }
    }
  }
}

} // namespace

int main() {
  try {
    fisherEvaluation();
    fisherMomentThresholds();
  } catch (...) {
    return 1;
  }
}
