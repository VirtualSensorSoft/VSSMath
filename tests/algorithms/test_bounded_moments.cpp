#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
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

constexpr ProbabilityPolicy policy{
    {1.0e-13, 1.0e-13, 1000U, 10000U, std::nullopt}, 10000U, 2.0e-9};
constexpr Limits limits{4096U, 65536U, 10000U};

void near(Scalar actual, Scalar expected) {
  VSS_CHECK(std::abs(actual - expected) <=
            2.0e-12 * std::max(1.0, std::abs(expected)));
}

void boundedReferences() {
  constexpr std::array<Scalar, 9> probabilities{
      0.0, 0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12, 1.0};
  for (const Scalar lower : {-2.0, 0.0, 3.0}) {
    for (const Scalar width : {0.25, 1.0, 4.0}) {
      const Scalar upper = lower + width;
      const auto uniformLaw = uniform(lower, upper);
      VSS_CHECK(uniformLaw);
      if (!uniformLaw) {
        continue;
      }
      const auto uniformMean = mean(uniformLaw.value(), policy, limits);
      const auto uniformVariance = variance(uniformLaw.value(), policy, limits);
      VSS_CHECK(uniformMean && uniformVariance);
      if (uniformMean && uniformVariance) {
        near(uniformMean.value(), lower + width / 2.0);
        near(uniformVariance.value(), width * width / 12.0);
      }
      for (const Scalar fraction : {0.0, 0.25, 0.5, 0.75, 1.0}) {
        const auto evaluated =
            evaluate(uniformLaw.value(), lower + width * fraction, policy);
        VSS_CHECK(evaluated);
        if (evaluated) {
          near(evaluated.value().cdf, fraction);
          near(evaluated.value().survival, 1.0 - fraction);
          near(evaluated.value().density_or_mass, 1.0 / width);
        }
      }
      for (const Scalar p : probabilities) {
        const auto q = quantile(uniformLaw.value(), p, policy);
        VSS_CHECK(q);
        if (q) {
          near(q.value(), lower + width * p);
          if (p == 0.0 || p == 1.0) {
            VSS_CHECK(q.value() == (p == 0.0 ? lower : upper));
            continue;
          }
          const Scalar z = (q.value() - lower) / width;
          VSS_CHECK(std::abs(z - p) <= 2.0e-12);
          const Scalar logTail = p <= 0.5 ? std::log(z) : std::log1p(-z);
          const Scalar expected = p <= 0.5 ? std::log(p) : std::log1p(-p);
          VSS_CHECK(std::abs(logTail - expected) <= 2.0e-9);
          const auto evaluated =
              evaluate(uniformLaw.value(), q.value(), policy);
          VSS_CHECK(evaluated);
          if (evaluated) {
            const Scalar actual =
                p <= 0.5 ? evaluated.value().log_tails.log_cdf
                         : evaluated.value().log_tails.log_survival;
            VSS_CHECK(std::abs(actual - expected) <= 2.0e-9);
          }
        }
      }
      for (const Scalar fraction : {0.0, 0.25, 0.5, 1.0}) {
        const Scalar mode = lower + width * fraction;
        const auto law = triangular(lower, mode, upper);
        VSS_CHECK(law);
        if (!law) {
          continue;
        }
        for (const Scalar z : {0.0, 0.25, 0.5, 0.75, 1.0}) {
          const auto evaluated =
              evaluate(law.value(), lower + width * z, policy);
          VSS_CHECK(evaluated);
          if (!evaluated) {
            continue;
          }
          Scalar cdf = 0.0;
          Scalar survival = 0.0;
          Scalar density = 0.0;
          if (z <= fraction && fraction > 0.0) {
            cdf = z * z / fraction;
            survival = 1.0 - cdf;
            density = 2.0 * z / (width * fraction);
          } else {
            const Scalar remaining = 1.0 - z;
            survival = remaining * remaining / (1.0 - fraction);
            cdf = 1.0 - survival;
            density = 2.0 * remaining / (width * (1.0 - fraction));
          }
          near(evaluated.value().cdf, cdf);
          near(evaluated.value().survival, survival);
          near(evaluated.value().density_or_mass, density);
        }
        const auto m = mean(law.value(), policy, limits);
        const auto v = variance(law.value(), policy, limits);
        VSS_CHECK(m && v);
        if (m && v) {
          near(m.value(), (lower + mode + upper) / 3.0);
          // Translation-invariant form avoids cancellation of squared offsets.
          near(v.value(),
               width * width * (1.0 + fraction * fraction - fraction) / 18.0);
        }
        for (const Scalar p : probabilities) {
          const Scalar z = p < fraction
                               ? std::sqrt(p * fraction)
                               : 1.0 - std::sqrt((1.0 - p) * (1.0 - fraction));
          const auto q = quantile(law.value(), p, policy);
          VSS_CHECK(q);
          if (q) {
            near(q.value(), lower + width * z);
            if (p == 0.0 || p == 1.0) {
              VSS_CHECK(q.value() == (p == 0.0 ? lower : upper));
              continue;
            }
            const Scalar actualZ = (q.value() - lower) / width;
            VSS_CHECK(std::abs(actualZ - z) <= 2.0e-12);
            // Integrate the triangular density on the appropriate side of
            // the mode, using log1p for the complementary tail.
            Scalar logCdf = 0.0;
            Scalar logSurvival = 0.0;
            if (actualZ <= fraction && fraction > 0.0) {
              logCdf = 2.0 * std::log(actualZ) - std::log(fraction);
              logSurvival = std::log1p(-std::exp(logCdf));
            } else {
              logSurvival = 2.0 * std::log1p(-actualZ) - std::log1p(-fraction);
              logCdf = std::log1p(-std::exp(logSurvival));
            }
            const Scalar expected = p <= 0.5 ? std::log(p) : std::log1p(-p);
            VSS_CHECK(std::abs((p <= 0.5 ? logCdf : logSurvival) - expected) <=
                      2.0e-9);
            const auto evaluated = evaluate(law.value(), q.value(), policy);
            VSS_CHECK(evaluated);
            if (evaluated) {
              const Scalar actual =
                  p <= 0.5 ? evaluated.value().log_tails.log_cdf
                           : evaluated.value().log_tails.log_survival;
              VSS_CHECK(std::abs(actual - expected) <= 2.0e-9);
            }
          }
        }
      }
    }
  }
}

void invalidBounds() {
  const Scalar nan = std::numeric_limits<Scalar>::quiet_NaN();
  const Scalar inf = std::numeric_limits<Scalar>::infinity();
  for (const auto& bounds :
       {std::array<Scalar, 2>{1.0, 1.0}, std::array<Scalar, 2>{2.0, 1.0}}) {
    const auto law = uniform(bounds[0], bounds[1]);
    VSS_CHECK(!law && law.status().code() == ErrorCode::InvalidDomain);
  }
  VSS_CHECK(!uniform(nan, 1.0) && !uniform(0.0, inf));
  VSS_CHECK(!triangular(0.0, -1.0, 1.0));
  VSS_CHECK(!triangular(0.0, 2.0, 1.0));
  VSS_CHECK(!triangular(1.0, 1.0, 1.0));
  VSS_CHECK(!triangular(0.0, nan, 1.0));
}
} // namespace

int main() {
  try {
    boundedReferences();
    invalidBounds();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
