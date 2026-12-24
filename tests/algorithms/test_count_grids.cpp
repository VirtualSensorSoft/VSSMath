#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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

ProbabilityPolicy policy() {
  return {.iteration = {.abs = 1.0e-13,
                        .rel = 1.0e-13,
                        .max_iterations = 1000U,
                        .max_evaluations = 10000U,
                        .bracket = std::nullopt},
          .max_draws = 10000U,
          .abs_log_error = 2.0e-9};
}

void checkCountLaw(const Distribution& law,
                   const std::array<long double, 4097>& masses,
                   Scalar expectedMean, Scalar expectedVariance,
                   std::uint64_t seed) {
  constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 100U};
  const auto m = mean(law, policy(), limits);
  const auto v = variance(law, policy(), limits);
  VSS_CHECK(m.hasValue() && v.hasValue());
  if (m && v) {
    VSS_CHECK(std::abs(m.value() - expectedMean) <=
              1.0e-10 * std::max(1.0, expectedMean));
    VSS_CHECK(std::abs(v.value() - expectedVariance) <=
              1.0e-10 * std::max(1.0, expectedVariance));
  }
  std::array<long double, 4097> cumulative{};
  long double total = 0.0L;
  for (std::size_t k = 0; k < masses.size(); ++k) {
    total += masses.at(k);
    cumulative.at(k) = total;
  }
  for (const Scalar x : {-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 8.0, 32.0, 100.0, 500.0,
                         1000.0, 2000.0}) {
    const auto e = evaluate(law, x, policy());
    VSS_CHECK(e.hasValue());
    if (!e) {
      continue;
    }
    const auto k = x < 0.0 ? 0U : static_cast<std::size_t>(x);
    const Scalar cdf = x < 0.0 ? 0.0 : static_cast<Scalar>(cumulative.at(k));
    const Scalar mass = x >= 0.0 && x == std::floor(x)
                            ? static_cast<Scalar>(masses.at(k))
                            : 0.0;
    VSS_CHECK(std::abs(e.value().cdf - cdf) <= 3.0e-11);
    VSS_CHECK(std::abs(e.value().density_or_mass - mass) <= 3.0e-11);
  }
  for (const Scalar target :
       {0.000244140625, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999755859375}) {
    const auto q = quantile(law, target, policy());
    VSS_CHECK(q.hasValue());
    if (!q) {
      continue;
    }
    auto* const it = std::lower_bound(cumulative.begin(), cumulative.end(),
                                      static_cast<long double>(target));
    VSS_CHECK(it != cumulative.end());
    if (it != cumulative.end()) {
      VSS_CHECK(q.value() == static_cast<Scalar>(it - cumulative.begin()));
    }
  }
  constexpr Index draws = 4096U;
  const Scalar delta =
      std::sqrt(std::log(2.0 * 65536.0 / 0.001) / (2.0 * draws)) + 1.0e-8;
  Rng rng(seed);
  Rng replay(seed);
  Rng expected(seed);
  std::array<Index, 4097> counts{};
  for (Index i = 0; i < draws; ++i) {
    const auto a = sample(law, rng, policy());
    const auto b = sample(law, replay, policy());
    VSS_CHECK(a.hasValue() && b.hasValue());
    if (!a || !b) {
      continue;
    }
    const Scalar x = a.value();
    VSS_CHECK(x == b.value() && x >= 0.0 && x <= 4096.0 && x == std::floor(x));
    if (x >= 0.0 && x <= 4096.0 && x == std::floor(x)) {
      ++counts.at(static_cast<std::size_t>(x));
    }
    static_cast<void>(expected.next());
  }
  Index observed = 0;
  for (std::size_t k = 0; k < counts.size(); ++k) {
    observed += counts.at(k);
    VSS_CHECK(std::abs((static_cast<Scalar>(observed) / draws) -
                       static_cast<Scalar>(cumulative.at(k))) <= delta);
  }
  const auto next = expected.next();
  VSS_CHECK(rng.next() == next && replay.next() == next);
}

void negativeBinomialQuantileBoundaries() {
  // At p=1 the law is the singleton zero. Otherwise its support is
  // unbounded, including for noninteger success parameters.
  for (const Scalar r : {0.5, 1.0, 2.0, 8.0}) {
    for (const Scalar p : {0.1, 0.25, 0.5, 1.0}) {
      const auto law = negativeBinomial(r, p);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      const auto lower = quantile(law.value(), 0.0, policy());
      const auto upper = quantile(law.value(), 1.0, policy());
      VSS_CHECK(lower && upper);
      if (lower && upper) {
        VSS_CHECK(lower.value() == 0.0);
        VSS_CHECK(p == 1.0 ? upper.value() == 0.0
                           : std::isinf(upper.value()) && upper.value() > 0.0);
      }
    }
  }

  // Integer r and p=1/2 give exactly representable dyadic CDF steps.
  // Compute them by the independent negative-binomial mass recurrence.
  for (const Scalar r : {1.0, 2.0, 8.0}) {
    const auto law = negativeBinomial(r, 0.5);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    Scalar mass = std::exp2(-r);
    Scalar cumulative = mass;
    for (Index k = 0U; k < 5U; ++k) {
      const auto at = evaluate(law.value(), static_cast<Scalar>(k), policy());
      VSS_CHECK(at);
      if (at) {
        VSS_CHECK(std::abs(at.value().cdf - cumulative) <= 2.0e-16);
        VSS_CHECK(std::abs(at.value().survival - (1.0 - cumulative)) <=
                  2.0e-16);
      }
      const Scalar below = std::nextafter(cumulative, 0.0);
      const Scalar above = std::nextafter(cumulative, 1.0);
      const auto qBelow = quantile(law.value(), below, policy());
      const auto qAt = quantile(law.value(), cumulative, policy());
      const auto qAbove = quantile(law.value(), above, policy());
      VSS_CHECK(qBelow && qAt && qAbove);
      if (qBelow && qAt && qAbove) {
        VSS_CHECK(qBelow.value() == static_cast<Scalar>(k));
        VSS_CHECK(qAt.value() == static_cast<Scalar>(k));
        VSS_CHECK(qAbove.value() == static_cast<Scalar>(k + 1U));
      }
      mass *=
          (r + static_cast<Scalar>(k)) / (2.0 * static_cast<Scalar>(k + 1U));
      cumulative += mass;
    }
  }
}

void countGrids() {
  VSS_CHECK(poisson(-1.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(negativeBinomial(1.0, 0.0).status().code() ==
            ErrorCode::InvalidDomain);
  for (const Scalar rate : {0.0, 1.0, 2.0, 15.0, 1000.0}) {
    const auto law = poisson(rate);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    // At k=1, log P(X=1) = log(lambda) - lambda. The log remains
    // representable even when the mass itself underflows.
    if (rate > 0.0) {
      const auto atOne = evaluate(law.value(), 1.0, policy());
      VSS_CHECK(atOne.hasValue());
      if (atOne) {
        const long double logMass = std::log(static_cast<long double>(rate)) -
                                    static_cast<long double>(rate);
        VSS_CHECK(
            std::abs(
                static_cast<long double>(atOne.value().log_density_or_mass) -
                logMass) <= 1.0e-12L * std::max(1.0L, std::abs(logMass)));
        VSS_CHECK(std::abs(atOne.value().density_or_mass -
                           static_cast<Scalar>(std::exp(logMass))) <= 1.0e-12);
      }
    }
    std::array<long double, 4097> masses{};
    if (rate == 0.0) {
      masses[0] = 1.0L;
    } else {
      for (std::size_t k = 0; k < masses.size(); ++k) {
        const auto n = static_cast<long double>(k);
        masses.at(k) = std::exp(-static_cast<long double>(rate) +
                                n * std::log(static_cast<long double>(rate)) -
                                std::lgamma(n + 1.0L));
      }
    }
    checkCountLaw(law.value(), masses, rate, rate,
                  1000U + static_cast<std::uint64_t>(rate));
  }
  for (const Scalar r : {0.5, 1.0, 2.0, 8.0}) {
    for (const Scalar p : {0.1, 0.25, 0.5, 1.0}) {
      const auto law = negativeBinomial(r, p);
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      std::array<long double, 4097> masses{};
      masses[0] =
          std::pow(static_cast<long double>(p), static_cast<long double>(r));
      for (std::size_t k = 0; k + 1 < masses.size(); ++k) {
        const auto n = static_cast<long double>(k);
        masses.at(k + 1) = masses.at(k) * (n + r) / (n + 1.0L) * (1.0L - p);
      }
      checkCountLaw(law.value(), masses, r * (1.0 - p) / p,
                    r * (1.0 - p) / (p * p),
                    2000U + static_cast<std::uint64_t>((r * 16.0) + (p * 8.0)));
    }
  }
}
} // namespace

int main() {
  try {
    countGrids();
    negativeBinomialQuantileBoundaries();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
