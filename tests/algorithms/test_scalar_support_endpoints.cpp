#include "Test.hpp"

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
constexpr ProbabilityPolicy policy{.iteration = {.abs = 1e-13,
                                                 .rel = 1e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2e-9};
constexpr Scalar inf = std::numeric_limits<Scalar>::infinity();

void check(const Distribution& law, Scalar x, Scalar density, Scalar cdf,
           bool support) {
  const auto value = evaluate(law, x, policy);
  VSS_CHECK(value);
  if (!value) {
    return;
  }
  const auto& v = value.value();
  const auto close = [](Scalar actual, Scalar expected) {
    if (std::isinf(expected) || expected == 0.0) {
      return actual == expected;
    }
    return std::abs(actual - expected) <= 2e-12 * std::abs(expected);
  };
  VSS_CHECK(close(v.density_or_mass, density));
  VSS_CHECK(close(v.cdf, cdf));
  VSS_CHECK(close(v.survival, 1.0 - cdf));
  VSS_CHECK(v.on_support == support);
  const Scalar logDensity = density == 0.0 ? -inf : std::log(density);
  VSS_CHECK(v.log_density_or_mass == logDensity ||
            std::abs(v.log_density_or_mass - logDensity) < 2e-9);
  const Scalar logCdf = cdf == 0.0 ? -inf : std::log(cdf);
  const Scalar logSf = cdf == 1.0 ? -inf : std::log1p(-cdf);
  VSS_CHECK(v.log_tails.log_cdf == logCdf ||
            std::abs(v.log_tails.log_cdf - logCdf) < 2e-9);
  VSS_CHECK(v.log_tails.log_survival == logSf ||
            std::abs(v.log_tails.log_survival - logSf) < 2e-9);
}

void bounded() {
  const auto u = uniform(-1.0, 3.0);
  VSS_CHECK(u);
  if (u) {
    check(u.value(), std::nextafter(-1.0, -inf), 0.0, 0.0, false);
    check(u.value(), -1.0, 0.25, 0.0, true);
    check(u.value(), std::nextafter(-1.0, 3.0), 0.25,
          (std::nextafter(-1.0, 3.0) + 1.0) / 4.0, true);
    check(u.value(), 1.0, 0.25, 0.5, true);
    check(u.value(), 3.0, 0.25, 1.0, true);
    check(u.value(), std::nextafter(3.0, inf), 0.0, 1.0, false);
  }
  for (const Scalar mode : {0.0, 1.0, 2.0}) {
    const auto t = triangular(0.0, mode, 2.0);
    VSS_CHECK(t);
    if (t) {
      check(t.value(), -1.0, 0.0, 0.0, false);
      check(t.value(), 0.0, mode == 0.0 ? 1.0 : 0.0, 0.0, true);
      check(t.value(), 2.0, mode == 2.0 ? 1.0 : 0.0, 1.0, true);
      check(t.value(), 3.0, 0.0, 1.0, false);
    }
  }
  const auto b = beta(0.5, 2.0);
  VSS_CHECK(b);
  if (b) {
    check(b.value(), -1.0, 0.0, 0.0, false);
    check(b.value(), 0.0, inf, 0.0, true);
    check(b.value(), 1.0, 0.0, 1.0, true);
    check(b.value(), 2.0, 0.0, 1.0, false);
    check(b.value(), std::nextafter(0.0, -inf), 0.0, 0.0, false);
    check(b.value(), std::nextafter(1.0, inf), 0.0, 1.0, false);
  }
}

void positiveAndDiscrete() {
  const auto g = gamma(0.5, 1.0);
  const auto w = weibull(1.0, 2.0);
  const auto l = lognormal(0.0, 1.0);
  VSS_CHECK(g && w && l);
  if (g && w && l) {
    check(g.value(), -1.0, 0.0, 0.0, false);
    check(g.value(), 0.0, inf, 0.0, true);
    check(w.value(), 0.0, 0.5, 0.0, true);
    check(l.value(), 0.0, 0.0, 0.0, true);
  }
  const auto coin = bernoulli(0.25);
  VSS_CHECK(coin);
  if (coin) {
    check(coin.value(), -1.0, 0.0, 0.0, false);
    check(coin.value(), 0.0, 0.75, 0.75, true);
    check(coin.value(), 0.5, 0.0, 0.75, false);
    check(coin.value(), 1.0, 0.25, 1.0, true);
    check(coin.value(), 2.0, 0.0, 1.0, false);
  }
}

void remainingFamilies() {
  const auto chi = chiSquare(2.0);
  const auto fisher = fisherF(2.0, 4.0);
  const auto trunc = truncatedNormal(0.0, 1.0, -1.0, 1.0);
  const auto nb = negativeBinomial(1.0, 0.5);
  const auto pois = poisson(2.0);
  const auto bin = binomial(2U, 0.5);
  VSS_CHECK(chi && fisher && trunc && nb && pois && bin);
  if (chi && fisher && trunc && nb && pois && bin) {
    check(chi.value(), -1.0, 0.0, 0.0, false);
    check(chi.value(), 0.0, 0.5, 0.0, true);
    check(fisher.value(), 0.0, 1.0, 0.0, true);
    check(fisher.value(), -1.0, 0.0, 0.0, false);
    check(nb.value(), 0.0, 0.5, 0.5, true);
    check(nb.value(), 0.5, 0.0, 0.5, false);
    check(pois.value(), 0.0, std::exp(-2.0), std::exp(-2.0), true);
    check(pois.value(), 0.5, 0.0, std::exp(-2.0), false);
    check(bin.value(), 0.0, 0.25, 0.25, true);
    check(bin.value(), 1.0, 0.5, 0.75, true);
    check(bin.value(), 2.0, 0.25, 1.0, true);
    check(bin.value(), 2.5, 0.0, 1.0, false);
    const Scalar norm = std::erf(1.0 / std::numbers::sqrt2);
    const Scalar endpoint =
        std::exp(-0.5) /
        (std::numbers::sqrt2 * std::sqrt(std::numbers::pi) * norm);
    check(trunc.value(), -1.0, endpoint, 0.0, true);
    check(trunc.value(), 1.0, endpoint, 1.0, true);
  }
  for (const auto& law : {studentT(3.0, 0.0, 1.0), laplace(0.0, 1.0),
                          logistic(0.0, 1.0), skewNormal(0.0, 1.0, 1.0)}) {
    VSS_CHECK(law);
    if (law) {
      check(law.value(), -inf, 0.0, 0.0, false);
      check(law.value(), inf, 0.0, 1.0, false);
    }
  }
}

void infiniteLimits() {
  const auto n = normal(0.0, 1.0);
  VSS_CHECK(n);
  if (n) {
    check(n.value(), -inf, 0.0, 0.0, false);
    check(n.value(), inf, 0.0, 1.0, false);
    const auto tail = evaluate(n.value(), 40.0, policy);
    VSS_CHECK(tail && tail.value().survival == 0.0);
    VSS_CHECK(tail && std::abs(tail.value().log_tails.log_survival +
                               804.6084420137539) < 2e-9);
    const auto invalid =
        evaluate(n.value(), std::numeric_limits<Scalar>::quiet_NaN(), policy);
    VSS_CHECK(!invalid);
  }
}
} // namespace

int main() {
  try {
    bounded();
    positiveAndDiscrete();
    infiniteLimits();
    remainingFamilies();
  } catch (...) {
    return 1;
  }
}
