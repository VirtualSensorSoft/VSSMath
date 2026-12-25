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

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};
constexpr Limits limits{
    .elements = 256U, .bytes = 16384U, .evaluations = 10000U};

long double normalSurvival(long double z) {
  return 0.5L * std::erfc(z / std::numbers::sqrt2_v<long double>);
}

long double mass(long double a, long double b) {
  if (a >= 0.0L) {
    return normalSurvival(a) - normalSurvival(b);
  }
  if (b <= 0.0L) {
    return normalSurvival(-b) - normalSurvival(-a);
  }
  return 1.0L - normalSurvival(-a) - normalSurvival(b);
}

struct Moments {
  long double mean;
  long double variance;
};

// Integrate in coordinates relative to the closest endpoint to zero.
// Centering avoids cancellation for narrow intervals.
Moments referenceMoments(long double a, long double b) {
  if (!std::isfinite(b)) {
    const long double mean = std::sqrt(2.0L / std::numbers::pi_v<long double>);
    return {.mean = mean, .variance = 1.0L - (mean * mean)};
  }
  long double anchor = 0.0L;
  if (a > 0.0L) {
    anchor = a;
  } else if (b < 0.0L) {
    anchor = b;
  }
  constexpr int panels = 4096;
  const long double step = (b - a) / panels;
  std::array<long double, 3> sums{};
  for (int i = 0; i <= panels; ++i) {
    const long double z = a + (step * i);
    const long double d = z - anchor;
    const long double weight = std::exp(-0.5L * d * (z + anchor));
    long double factor = 1.0L;
    if (i != 0 && i != panels) {
      factor = i % 2 == 0 ? 2.0L : 4.0L;
    }
    sums[0] += factor * weight;
    sums[1] += factor * weight * d;
    sums[2] += factor * weight * d * d;
  }
  const long double centered = sums[1] / sums[0];
  return {.mean = anchor + centered,
          .variance = (sums[2] / sums[0]) - (centered * centered)};
}

void boundedQuantile() {
  const auto law = truncatedNormal(0.0, 1.0, -1.0, 1.0);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  ProbabilityPolicy limited = policy;
  limited.iteration.max_evaluations = 30U;
  const auto q = quantile(law.value(), 0.123456789, limited);
  VSS_CHECK(!q);
  VSS_CHECK(q.status().code() == ErrorCode::ResourceLimit);
}

void transformedTruncatedNormal() {
  constexpr Scalar inf = std::numeric_limits<Scalar>::infinity();
  constexpr std::array<std::array<Scalar, 2>, 5> intervals{
      {{-1.0, 1.0}, {0.0, inf}, {8.0, 9.0}, {-9.0, -8.0}, {8.0, 8.001}}};
  for (const Scalar location : {-2.0, 0.0, 3.0}) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      for (const auto& interval : intervals) {
        const Scalar lower = location + (scale * interval[0]);
        const Scalar upper = location + (scale * interval[1]);
        const long double a =
            (static_cast<long double>(lower) - location) / scale;
        const long double b =
            (static_cast<long double>(upper) - location) / scale;
        const long double normalizer = mass(a, b);
        const auto law = truncatedNormal(location, scale, lower, upper);
        VSS_CHECK(law);
        if (!law) {
          continue;
        }
        const auto expected = referenceMoments(a, b);
        const auto m = mean(law.value(), policy, limits);
        const auto v = variance(law.value(), policy, limits);
        VSS_CHECK(m && v);
        if (m && v) {
          const long double expectedMean = location + (scale * expected.mean);
          const long double expectedVariance =
              scale * scale * expected.variance;
          VSS_CHECK(std::abs(m.value() - expectedMean) <= 2.0e-9L);
          VSS_CHECK(std::abs(v.value() - expectedVariance) <=
                    2.0e-8L * expectedVariance);
        }
        const Scalar finiteUpper =
            std::isfinite(upper) ? upper : location + (8.0 * scale);
        for (const Scalar fraction : {0.0, 0.25, 0.5, 0.75, 1.0}) {
          const Scalar x = std::lerp(lower, finiteUpper, fraction);
          const long double z =
              (static_cast<long double>(x) - location) / scale;
          const long double cdf = mass(a, z) / normalizer;
          const long double survival = mass(z, b) / normalizer;
          const long double logDensity =
              (-0.5L * z * z) -
              (0.5L * std::log(2.0L * std::numbers::pi_v<long double>)) -
              std::log(static_cast<long double>(scale) * normalizer);
          const auto value = evaluate(law.value(), x, policy);
          VSS_CHECK(value);
          if (!value) {
            continue;
          }
          VSS_CHECK(std::abs(value.value().cdf - cdf) <= 2.0e-9L);
          VSS_CHECK(std::abs(value.value().survival - survival) <= 2.0e-9L);
          VSS_CHECK(std::abs(value.value().log_density_or_mass - logDensity) <=
                    2.0e-9L);
          if (cdf > 0.0L) {
            VSS_CHECK(std::abs(value.value().log_tails.log_cdf -
                               std::log(cdf)) <= 2.0e-8L);
          }
          if (survival > 0.0L) {
            VSS_CHECK(std::abs(value.value().log_tails.log_survival -
                               std::log(survival)) <= 2.0e-8L);
          }
        }
        for (const Scalar p :
             {0.0, 0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12, 1.0}) {
          const auto q = quantile(law.value(), p, policy);
          VSS_CHECK(q);
          if (!q) {
            continue;
          }
          if (p == 0.0 || p == 1.0) {
            VSS_CHECK(q.value() == (p == 0.0 ? lower : upper));
            continue;
          }
          const long double z =
              (static_cast<long double>(q.value()) - location) / scale;
          const long double tail =
              p <= 0.5 ? mass(a, z) / normalizer : mass(z, b) / normalizer;
          const long double target = p <= 0.5 ? p : 1.0L - p;
          VSS_CHECK(tail > 0.0L);
          if (tail > 0.0L) {
            VSS_CHECK(std::abs(std::log(tail) - std::log(target)) <= 2.0e-8L);
          }
          // Independently enclose the quantile in standardized coordinates.
          // Convert the log-tail error allowance to a local coordinate bound.
          const long double density =
              std::exp(-0.5L * z * z) /
              (std::sqrt(2.0L * std::numbers::pi_v<long double>) * normalizer);
          const long double radius =
              std::max(1.0e-10L, 4.0e-8L * target / density);
          const long double lo = std::max(a, z - radius);
          const long double hi = std::min(b, z + radius);
          if (p <= 0.5) {
            VSS_CHECK(mass(a, lo) / normalizer <= p);
            VSS_CHECK(mass(a, hi) / normalizer >= p);
          } else {
            VSS_CHECK(mass(lo, b) / normalizer >= target);
            VSS_CHECK(mass(hi, b) / normalizer <= target);
          }
        }
      }
    }
  }
}
} // namespace

int main() {
  try {
    transformedTruncatedNormal();
    boundedQuantile();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
