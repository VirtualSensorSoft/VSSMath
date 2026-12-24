#include "Test.hpp"

#include <cmath>
#include <cstdint>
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

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1e-13,
                                                 .rel = 1e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2e-9};
constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 1000U};

void checkClose(Scalar actual, Scalar expected) {
  VSS_CHECK(std::abs(actual - expected) <= 2e-12 * (1.0 + std::abs(expected)));
}

void checkDiscrete() {
  for (const Scalar p : {0.0, 0.25, 0.5, 1.0}) {
    const auto law = bernoulli(p);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    for (const Scalar x : {-1.0, 0.0, 0.5, 1.0, 2.0}) {
      const auto v = evaluate(law.value(), x, policy);
      VSS_CHECK(v);
      if (!v) {
        continue;
      }
      Scalar mass = 0.0;
      if (x == 0.0) {
        mass = 1.0 - p;
      } else if (x == 1.0) {
        mass = p;
      }
      Scalar cdf = 0.0;
      if (x >= 1.0) {
        cdf = 1.0;
      } else if (x >= 0.0) {
        cdf = 1.0 - p;
      }
      checkClose(v.value().density_or_mass, mass);
      checkClose(v.value().cdf, cdf);
      checkClose(v.value().survival, 1.0 - cdf);
    }
    const auto m = mean(law.value(), policy, limits);
    VSS_CHECK(m);
    if (m) {
      checkClose(m.value(), p);
    }
    for (const std::uint64_t n : {0U, 1U, 2U, 16U, 64U}) {
      const auto bin = binomial(n, p);
      VSS_CHECK(bin);
      if (!bin) {
        continue;
      }
      long double coefficient = 1.0L;
      long double cumulative = 0.0L;
      for (std::uint64_t k = 0; k <= n; ++k) {
        const long double mass =
            coefficient *
            std::pow(static_cast<long double>(p), static_cast<int>(k)) *
            std::pow(static_cast<long double>(1.0 - p),
                     static_cast<int>(n - k));
        cumulative += mass;
        const auto v = evaluate(bin.value(), static_cast<Scalar>(k), policy);
        VSS_CHECK(v);
        if (v) {
          checkClose(v.value().density_or_mass, static_cast<Scalar>(mass));
          checkClose(v.value().cdf, static_cast<Scalar>(cumulative));
        }
        if (k < n) {
          coefficient *=
              static_cast<long double>(n - k) / static_cast<long double>(k + 1);
        }
      }
      const auto m2 = mean(bin.value(), policy, limits);
      VSS_CHECK(m2);
      if (m2) {
        checkClose(m2.value(), static_cast<Scalar>(n) * p);
      }
    }
  }
  VSS_CHECK(bernoulli(-0.25).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(binomial(2U, 1.25).status().code() == ErrorCode::InvalidDomain);
}

void checkPositive() {
  const auto uniform = beta(1.0, 1.0);
  const auto quadratic = beta(2.0, 1.0);
  VSS_CHECK(uniform && quadratic);
  if (uniform && quadratic) {
    for (const Scalar x : {0.0, 0.25, 0.5, 0.75, 1.0}) {
      const auto u = evaluate(uniform.value(), x, policy);
      const auto q = evaluate(quadratic.value(), x, policy);
      VSS_CHECK(u && q);
      if (u && q) {
        checkClose(u.value().cdf, x);
        checkClose(u.value().density_or_mass, 1.0);
        checkClose(q.value().cdf, x * x);
      }
    }
  }
  const auto exponential = gamma(1.0, 2.0);
  const auto gammaTwo = gamma(2.0, 1.0);
  const auto chi = chiSquare(2.0);
  const auto fisher = fisherF(2.0, 2.0);
  VSS_CHECK(exponential && gammaTwo && chi && fisher);
  if (exponential && gammaTwo && chi && fisher) {
    for (const Scalar x : {0.25, 1.0, 2.0, 4.0, 16.0}) {
      const auto e = evaluate(exponential.value(), x, policy);
      const auto g = evaluate(gammaTwo.value(), x, policy);
      const auto c = evaluate(chi.value(), x, policy);
      const auto f = evaluate(fisher.value(), x, policy);
      VSS_CHECK(e && g && c && f);
      if (e && g && c && f) {
        checkClose(e.value().survival, std::exp(-x / 2.0));
        checkClose(g.value().survival, (1.0 + x) * std::exp(-x));
        checkClose(c.value().survival, std::exp(-x / 2.0));
        checkClose(c.value().log_tails.log_survival, -x / 2.0);
        checkClose(f.value().cdf, x / (1.0 + x));
      }
    }
    const auto m = mean(exponential.value(), policy, limits);
    VSS_CHECK(m);
    if (m) {
      checkClose(m.value(), 2.0);
    }
    VSS_CHECK(rawMoment(fisher.value(), 1U, policy).status().code() ==
              ErrorCode::InvalidDomain);
  }
  VSS_CHECK(beta(0.0, 1.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(gamma(0.0, 1.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(chiSquare(0.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(fisherF(0.0, 2.0).status().code() == ErrorCode::InvalidDomain);
}
void checkFisherMoments() {
  for (const Scalar numerator : {2.0, 4.0, 8.0}) {
    for (const Scalar denominator : {1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 16.0}) {
      const auto law = fisherF(numerator, denominator);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      const auto m = mean(law.value(), policy, limits);
      if (denominator > 2.0) {
        VSS_CHECK(m);
        if (m) {
          checkClose(m.value(), denominator / (denominator - 2.0));
        }
      } else {
        VSS_CHECK(!m && m.status().code() == ErrorCode::InvalidDomain);
      }
      const auto v = variance(law.value(), policy, limits);
      if (denominator > 4.0) {
        VSS_CHECK(v);
        if (v) {
          const Scalar d = denominator - 2.0;
          checkClose(v.value(), 2.0 * denominator * denominator *
                                    (numerator + denominator - 2.0) /
                                    (numerator * d * d * (denominator - 4.0)));
        }
      } else {
        VSS_CHECK(!v && v.status().code() == ErrorCode::InvalidDomain);
      }
    }
  }
}

} // namespace

int main() {
  checkDiscrete();
  checkPositive();
  checkFisherMoments();
}
