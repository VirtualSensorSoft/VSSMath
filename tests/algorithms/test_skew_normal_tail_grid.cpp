#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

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

struct TailReference {
  Scalar logDensity;
  Scalar logCdf;
};

// 50-digit quadrature of 2 phi(z) Phi(alpha*z), integrated over (-inf,z].
constexpr std::array<std::array<TailReference, 4>, 2> references{
    {{{{.logDensity = -67.23922851255927733, .logCdf = -70.02687431982909979},
       {.logDensity = -18.58589283917201826, .logCdf = -20.72020297305458166},
       {.logDensity = -6.008975686326759381, .logCdf = -7.566368667364063898},
       {.logDensity = -0.9189385332046727418,
        .logCdf = -1.386294361119890619}}},
     {{{.logDensity = -2085.303856961001621, .logCdf = -2091.558166078516257},
       {.logDensity = -524.6114399783701016, .logCdf = -530.1740373113234475},
       {.logDensity = -133.9211874264044137, .logCdf = -138.7962985162650495},
       {.logDensity = -0.9189385332046727418,
        .logCdf = -3.229344830155420274}}}}};
constexpr std::array<Scalar, 2> shapes{1.0, 8.0};
constexpr std::array<Scalar, 4> points{-8.0, -4.0, -2.0, 0.0};

void skewNormalLimits() {
  const auto law = skewNormal(0.0, 1.0, 8.0);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  ProbabilityPolicy limited = policy;
  limited.iteration.max_evaluations = 30U;
  const auto result = evaluate(law.value(), -4.0, limited);
  VSS_CHECK(!result && (result.status().code() == ErrorCode::ResourceLimit ||
                        result.status().code() == ErrorCode::NoConvergence));
}

void skewNormalTails() {
  for (Index i = 0U; i < shapes.size(); ++i) {
    for (const Scalar scale : {0.5, 1.0, 2.0}) {
      const auto law = skewNormal(0.0, scale, shapes.at(i));
      const auto reflected = skewNormal(0.0, scale, -shapes.at(i));
      VSS_CHECK(law && reflected);
      if (!law || !reflected) {
        continue;
      }
      for (Index j = 0U; j < points.size(); ++j) {
        const Scalar x = scale * points.at(j);
        const auto lower = evaluate(law.value(), x, policy);
        const auto upper = evaluate(reflected.value(), -x, policy);
        VSS_CHECK(lower && upper);
        if (!lower || !upper) {
          continue;
        }
        const auto& ref = references.at(i).at(j);
        const Scalar expectedDensity = ref.logDensity - std::log(scale);
        // The reference log tails remain informative after the scalar
        // probability underflows. Check both representations independently.
        const Scalar expectedCdf = std::exp(ref.logCdf);
        const Scalar expectedSurvival = 1.0 - expectedCdf;
        const Scalar expectedLogSurvival = std::log1p(-expectedCdf);
        const auto matches = [](Scalar actual, Scalar expected) {
          return std::abs(actual - expected) <=
                 (3.0e-9 * expected) +
                     (4.0 * std::numeric_limits<Scalar>::denorm_min());
        };
        VSS_CHECK(lower.value().on_support && upper.value().on_support);
        VSS_CHECK(
            matches(lower.value().density_or_mass, std::exp(expectedDensity)));
        VSS_CHECK(
            matches(upper.value().density_or_mass, std::exp(expectedDensity)));
        VSS_CHECK(matches(lower.value().cdf, expectedCdf));
        VSS_CHECK(matches(lower.value().survival, expectedSurvival));
        VSS_CHECK(matches(upper.value().cdf, expectedSurvival));
        VSS_CHECK(matches(upper.value().survival, expectedCdf));
        VSS_CHECK(std::abs(lower.value().log_tails.log_survival -
                           expectedLogSurvival) <= 2.0e-9);
        VSS_CHECK(std::abs(upper.value().log_tails.log_cdf -
                           expectedLogSurvival) <= 2.0e-9);
        VSS_CHECK(std::abs(lower.value().log_density_or_mass -
                           expectedDensity) <= 2.0e-9);
        VSS_CHECK(std::abs(lower.value().log_tails.log_cdf - ref.logCdf) <=
                  2.0e-9);
        VSS_CHECK(std::abs(upper.value().log_density_or_mass -
                           expectedDensity) <= 2.0e-9);
        VSS_CHECK(std::abs(upper.value().log_tails.log_survival - ref.logCdf) <=
                  2.0e-9);
        const auto favored = evaluate(reflected.value(), x, policy);
        VSS_CHECK(favored);
        if (favored) {
          const Scalar twiceNormal =
              std::erfc(-points.at(j) / std::numbers::sqrt2);
          const Scalar expectedLogCdf =
              std::log(twiceNormal - std::exp(ref.logCdf));
          VSS_CHECK(std::abs(favored.value().log_tails.log_cdf -
                             expectedLogCdf) <= 2.0e-9);
          const Scalar favoredCdf = std::exp(expectedLogCdf);
          VSS_CHECK(matches(favored.value().cdf, favoredCdf));
          VSS_CHECK(matches(favored.value().survival, 1.0 - favoredCdf));
          VSS_CHECK(std::abs(favored.value().log_tails.log_survival -
                             std::log1p(-favoredCdf)) <= 2.0e-9);
        }
      }
    }
  }
}
} // namespace

int main() {
  try {
    skewNormalTails();
    skewNormalLimits();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
