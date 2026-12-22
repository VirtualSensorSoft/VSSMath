#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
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
  return {{1.0e-13, 1.0e-13, 1000U, 10000U, std::nullopt}, 10000U, 2.0e-9};
}

long double survival(long double x) {
  return 0.5L * std::erfc(x / std::numbers::sqrt2_v<long double>);
}

long double intervalMass(long double a, long double b) {
  if (a >= 0.0L) {
    return survival(a) - survival(b);
  }
  if (b <= 0.0L) {
    return survival(-b) - survival(-a);
  }
  return 1.0L - survival(-a) - survival(b);
}

long double density(long double x) {
  return std::exp(-0.5L * x * x) /
         std::sqrt(2.0L * std::numbers::pi_v<long double>);
}

long double xDensity(long double x) {
  return std::isfinite(x) ? x * density(x) : 0.0L;
}

void truncatedLogTails() {
  constexpr Scalar inf = std::numeric_limits<Scalar>::infinity();
  constexpr std::array<std::array<Scalar, 2>, 5> intervals{{{{-1.0, 1.0}},
                                                            {{0.0, inf}},
                                                            {{8.0, 9.0}},
                                                            {{-9.0, -8.0}},
                                                            {{8.0, 8.001}}}};
  for (const auto& bounds : intervals) {
    const auto [a, b] = bounds;
    const auto law = truncatedNormal(0.0, 1.0, a, b);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    const long double normalizer = intervalMass(a, b);
    const Scalar end = std::isfinite(b) ? b : a + 8.0;
    for (const Scalar fraction : {0.0, 0.125, 0.5, 0.875, 1.0}) {
      const Scalar x = a + (end - a) * fraction;
      const auto result = evaluate(law.value(), x, policy());
      VSS_CHECK(result.hasValue());
      if (!result) {
        continue;
      }
      const long double lower = intervalMass(a, x) / normalizer;
      const long double upper = intervalMass(x, b) / normalizer;
      const long double logDensity =
          -0.5L * x * x -
          0.5L * std::log(2.0L * std::numbers::pi_v<long double>) -
          std::log(normalizer);
      const auto checkLog = [](Scalar actual, long double probability) {
        if (probability == 0.0L) {
          VSS_CHECK(actual == -std::numeric_limits<Scalar>::infinity());
        } else {
          VSS_CHECK(std::abs(actual - std::log(probability)) <= 2.0e-9L);
        }
      };
      checkLog(result.value().log_tails.log_cdf, lower);
      checkLog(result.value().log_tails.log_survival, upper);
      VSS_CHECK(std::abs(result.value().log_density_or_mass - logDensity) <=
                2.0e-9L);
    }
  }
}

void truncatedGrid() {
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  constexpr Limits limits{16U, 4096U, 10000U};
  const std::array<std::array<Scalar, 2>, 5> intervals{
      {{-1.0, 1.0}, {0.0, infinity}, {8.0, 9.0}, {-9.0, -8.0}, {8.0, 8.001}}};
  VSS_CHECK(truncatedNormal(0.0, 1.0, 1.0, 1.0).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(truncatedNormal(0.0, 1.0, 2.0, 1.0).status().code() ==
            ErrorCode::InvalidDomain);
  for (const auto& bounds : intervals) {
    const Scalar a = bounds[0];
    const Scalar b = bounds[1];
    const auto law = truncatedNormal(0.0, 1.0, a, b);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    const long double z = intervalMass(a, b);
    const long double expectedMean = (density(a) - density(b)) / z;
    const long double expectedVariance =
        1.0L + (xDensity(a) - xDensity(b)) / z - expectedMean * expectedMean;
    const auto m = mean(law.value(), policy(), limits);
    const auto v = variance(law.value(), policy(), limits);
    VSS_CHECK(m.hasValue() && v.hasValue());
    if (m && v) {
      VSS_CHECK(std::abs(m.value() - expectedMean) <= 2.0e-8L);
      VSS_CHECK(std::abs(v.value() - expectedVariance) <= 2.0e-8L);
    }
    const Scalar finiteUpper = std::isfinite(b) ? b : a + 8.0;
    for (const Scalar fraction : {0.0, 0.25, 0.5, 0.75, 1.0}) {
      const Scalar x = a + (finiteUpper - a) * fraction;
      const auto e = evaluate(law.value(), x, policy());
      VSS_CHECK(e.hasValue());
      if (e) {
        const long double cdf = intervalMass(a, x) / z;
        const long double pdf = density(x) / z;
        VSS_CHECK(std::abs(e.value().cdf - cdf) <= 2.0e-10L);
        VSS_CHECK(std::abs(e.value().density_or_mass - pdf) <=
                  2.0e-10L * std::max(1.0L, pdf));
      }
    }
    for (const Scalar p : {0.01, 0.25, 0.5, 0.75, 0.99}) {
      const auto q = quantile(law.value(), p, policy());
      VSS_CHECK(q.hasValue());
      if (q) {
        VSS_CHECK(std::abs(intervalMass(a, q.value()) / z - p) <= 2.0e-9L);
      }
    }
    constexpr Index draws = 4096U;
    const Scalar delta = std::sqrt(std::log(2.0 * 65536.0 / 0.001) /
                                   (2.0 * static_cast<Scalar>(draws))) +
                         1.0e-8;
    const auto seed = std::uint64_t{0x5452554E434E0000ULL} +
                      static_cast<std::uint64_t>((a + 9.0) * 1000.0);
    Rng rng(seed);
    Rng replay(seed);
    Rng expected(seed);
    std::array<Index, 16> bins{};
    for (Index i = 0; i < draws; ++i) {
      const auto x = sample(law.value(), rng, policy());
      const auto y = sample(law.value(), replay, policy());
      VSS_CHECK(x.hasValue() && y.hasValue());
      if (x && y) {
        VSS_CHECK(x.value() == y.value() && x.value() >= a && x.value() <= b);
        const long double u = intervalMass(a, x.value()) / z;
        const auto bin = std::min<Index>(
            15U, static_cast<Index>(16.0L * std::clamp(u, 0.0L, 1.0L)));
        ++bins.at(bin);
      }
      static_cast<void>(expected.next());
    }
    Index cumulative = 0U;
    for (Index i = 0; i < bins.size(); ++i) {
      cumulative += bins.at(i);
      VSS_CHECK(std::abs(static_cast<Scalar>(cumulative) / draws -
                         static_cast<Scalar>(i + 1U) / 16.0) <= delta);
    }
    const auto next = expected.next();
    VSS_CHECK(rng.next() == next && replay.next() == next);
  }
}
} // namespace

int main() {
  try {
    truncatedGrid();
    truncatedLogTails();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
