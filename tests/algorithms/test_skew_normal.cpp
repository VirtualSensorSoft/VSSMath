#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numbers>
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
// Independent SciPy 1.16.3 skew-normal CDFs at z = -2,-1,0,1,2.
constexpr std::array<std::array<Scalar, 5>, 5> reference{{
    {{0.045500263896358431, (2.0 * 0.15865525393145707), 0.96041657583943452, 1,
      1}},
    {{0.044982695392698863, 0.29213901826285904, 0.75, 0.97482851039994489,
      0.99948243149634042}},
    {{0.022750131948179219, 0.15865525393145707, 0.5, 0.84134474606854293,
      0.97724986805182079}},
    {{0.00051756850365957535, 0.025171489600055136, 0.25, 0.70786098173714096,
      0.95501730460730117}},
    {{5.2668222720077688e-61, 4.4990470689198051e-18, 0.039583424160565539,
      0.68268949213708585, 0.95449973610364158}},

}};
// Independent composite Simpson integral of the standardized skew density.
long double skewIntegral(long double alpha, long double z) {
  constexpr int steps = 131072;
  constexpr long double lower = -14.0L;
  const long double h = (z - lower) / steps;
  const auto pdf = [alpha](long double x) {
    return std::exp(-x * x / 2.0L) *
           std::erfc(-alpha * x / std::numbers::sqrt2_v<long double>) /
           std::sqrt(2.0L * std::numbers::pi_v<long double>);
  };
  long double sum = pdf(lower) + pdf(z);
  for (int i = 1; i < steps; ++i) {
    sum += (i % 2 == 0 ? 2.0L : 4.0L) * pdf(lower + (i * h));
  }
  return sum * h / 3.0L;
}

void independentQuantiles() {
  for (const Scalar alpha : {-8.0, -1.0, 0.0, 1.0, 8.0}) {
    for (const Scalar scale : {0.5, 1.0, 2.0}) {
      const auto law = skewNormal(0.0, scale, alpha);
      const auto reflected = skewNormal(0.0, scale, -alpha);
      VSS_CHECK(law && reflected);
      if (!law || !reflected) {
        continue;
      }
      const auto lower = quantile(law.value(), 0.0, policy());
      const auto upper = quantile(law.value(), 1.0, policy());
      constexpr auto infinity = std::numeric_limits<Scalar>::infinity();
      VSS_CHECK(lower && lower.value() == -infinity);
      VSS_CHECK(upper && upper.value() == infinity);
      for (const Scalar p :
           {0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12}) {
        const auto q = quantile(law.value(), p, policy());
        const auto mirror = quantile(reflected.value(), 1.0 - p, policy());
        VSS_CHECK(q && mirror);
        if (!q || !mirror) {
          continue;
        }
        const long double z = q.value() / scale;
        // Integrate the smaller tail directly, using reflection for survival.
        const long double tail =
            p <= 0.5 ? skewIntegral(alpha, z) : skewIntegral(-alpha, -z);
        const long double target = p <= 0.5 ? p : 1.0 - p;
        VSS_CHECK(tail > 0.0L);
        if (tail > 0.0L) {
          VSS_CHECK(std::abs(std::log(tail) - std::log(target)) <= 2.0e-9L);
        }
        // Bracket in standardized coordinates, with width scaled to |z|.
        const long double h = 2.0e-8L * std::max(1.0L, std::abs(z));
        const auto lo = skewIntegral(alpha, z - h);
        const auto hi = skewIntegral(alpha, z + h);
        VSS_CHECK(lo <= p && hi >= p);
        VSS_CHECK(std::abs(q.value() + mirror.value()) <= 2.0e-9 * scale);
      }
    }
  }
}

void skewLogEvaluationGrid() {
  for (const Scalar alpha : {-8.0, -1.0, 0.0, 1.0, 8.0}) {
    for (const Scalar scale : {0.5, 1.0, 2.0}) {
      const auto law = skewNormal(0.0, scale, alpha);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      for (const Scalar z : {-2.0, -1.0, 0.0, 1.0, 2.0}) {
        const auto value = evaluate(law.value(), scale * z, policy());
        VSS_CHECK(value);
        if (!value) {
          continue;
        }
        const long double lower = skewIntegral(alpha, z);
        const long double upper = skewIntegral(-alpha, -z);
        const long double logDensity =
            (-0.5L * z * z) +
            std::log(std::erfc(-static_cast<long double>(alpha) * z /
                               std::numbers::sqrt2_v<long double>)) -
            std::log(static_cast<long double>(scale) *
                     std::sqrt(2.0L * std::numbers::pi_v<long double>));
        VSS_CHECK(std::abs(value.value().log_density_or_mass - logDensity) <=
                  2.0e-9L);
        VSS_CHECK(std::abs(value.value().log_tails.log_cdf - std::log(lower)) <=
                  2.0e-9L);
        VSS_CHECK(std::abs(value.value().log_tails.log_survival -
                           std::log(upper)) <= 2.0e-9L);
      }
    }
  }
}

void skewGrid() {
  constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 100U};
  constexpr std::array<Scalar, 5> shapes{-8.0, -1.0, 0.0, 1.0, 8.0};
  constexpr std::array<Scalar, 5> coordinates{-2.0, -1.0, 0.0, 1.0, 2.0};
  VSS_CHECK(skewNormal(0.0, 0.0, 1.0).status().code() ==
            ErrorCode::InvalidDomain);
  for (Index i = 0; i < shapes.size(); ++i) {
    const Scalar alpha = shapes.at(i);
    for (const Scalar scale : {0.5, 1.0, 2.0}) {
      const auto law = skewNormal(0.0, scale, alpha);
      const auto reflected = skewNormal(0.0, scale, -alpha);
      VSS_CHECK(law.hasValue() && reflected.hasValue());
      if (!law || !reflected) {
        continue;
      }
      const Scalar delta = alpha / std::hypot(1.0, alpha);
      const auto m = mean(law.value(), policy(), limits);
      const auto v = variance(law.value(), policy(), limits);
      VSS_CHECK(m.hasValue() && v.hasValue());
      if (m && v) {
        VSS_CHECK(std::abs(m.value() - (scale * delta *
                                        std::sqrt(2.0 / std::numbers::pi))) <=
                  1.0e-12);
        VSS_CHECK(std::abs(v.value() - (scale * scale *
                                        (1.0 - (2.0 * delta * delta /
                                                std::numbers::pi)))) <=
                  1.0e-12);
      }
      for (Index j = 0; j < coordinates.size(); ++j) {
        const Scalar z = coordinates.at(j);
        const auto e = evaluate(law.value(), scale * z, policy());
        const auto r = evaluate(reflected.value(), -scale * z, policy());
        VSS_CHECK(e.hasValue() && r.hasValue());
        if (e && r) {
          const Scalar cdf = reference.at(i).at(j);
          const Scalar pdf = std::exp(-0.5 * z * z) *
                             std::erfc(-alpha * z / std::numbers::sqrt2) /
                             (scale * std::sqrt(2.0 * std::numbers::pi));
          VSS_CHECK(std::abs(e.value().cdf - cdf) <= 3.0e-12);
          VSS_CHECK(std::abs(e.value().survival - r.value().cdf) <= 3.0e-12);
          VSS_CHECK(std::abs(e.value().density_or_mass - pdf) <= 3.0e-12);
        }
      }
      for (const Scalar p : {0.01, 0.25, 0.5, 0.75, 0.99}) {
        const auto q = quantile(law.value(), p, policy());
        VSS_CHECK(q.hasValue());
        if (q) {
          const auto e = evaluate(law.value(), q.value(), policy());
          VSS_CHECK(e.hasValue());
          if (e) {
            VSS_CHECK(std::abs(e.value().cdf - p) <= 3.0e-10);
          }
        }
      }
      Rng rng(12345U);
      Rng replay(12345U);
      for (Index draw = 0; draw < 16U; ++draw) {
        const auto a = sample(law.value(), rng, policy());
        const auto b = sample(law.value(), replay, policy());
        VSS_CHECK(a.hasValue() && b.hasValue());
        if (a && b) {
          VSS_CHECK(a.value() == b.value() && std::isfinite(a.value()));
        }
      }
      VSS_CHECK(rng.next() == replay.next());
    }
  }
}
} // namespace

int main() {
  try {
    skewGrid();
    skewLogEvaluationGrid();
    independentQuantiles();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
