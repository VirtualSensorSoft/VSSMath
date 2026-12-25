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

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1e-13,
                                                 .rel = 1e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2e-9};
constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 10000U};
constexpr Scalar inf = std::numeric_limits<Scalar>::infinity();

struct Reference {
  Scalar lower;
  Scalar upper;
  Scalar center;
  Scalar spread;
};

// Integrals of exp(-(x*x-c*c)/2) on [a,b], with c the point nearest
// zero. Variance integrates (x-center)^2 directly. Values computed at
// 70 decimal digits by independent quadrature.
constexpr std::array<Reference, 8> references{{
    {-1, 1, 0, 0.291125094772793211191},
    {0, inf, 0.797884560802865355880, 0.363380227632418656925},
    {8, 9, 8.12118899297979712256, 0.014148542782748111039},
    {-9, -8, -8.12118899297979712256, 0.014148542782748111039},
    {8, 8.001, 8.00049933329240013358, 8.33330638562573633429e-8},
    {-inf, 0, -0.797884560802865355880, 0.363380227632418656925},
    {-inf, inf, 0, 1},
    {-2, 3, 0.050782989674878974280, 0.873148639975405679546},
}};

void checkGrid() {
  for (const auto& reference : references) {
    for (const Scalar location : {-2.0, 0.0, 3.0}) {
      // Dyadic scales and integer shifts exercise location and scale
      // transformations of the standardized conditional moments.
      for (const Scalar scale : {0.5, 1.0, 2.0}) {
        const auto law =
            truncatedNormal(location, scale, location + scale * reference.lower,
                            location + scale * reference.upper);
        VSS_CHECK(law);
        if (!law) {
          continue;
        }
        const auto center = mean(law.value(), policy, limits);
        const auto spread = variance(law.value(), policy, limits);
        VSS_CHECK(center && spread);
        if (center) {
          const Scalar expected = location + scale * reference.center;
          VSS_CHECK(std::abs(center.value() - expected) <=
                    2e-10 * scale * (1 + std::abs(reference.center)));
        }
        if (spread) {
          const Scalar expected = scale * scale * reference.spread;
          VSS_CHECK(std::abs(spread.value() - expected) <=
                    2e-7 * expected + 1e-14 * scale * scale);
        }
      }
    }
  }
}
void checkMomentFailures() {
  const auto law = truncatedNormal(0.0, 1.0, 8.0, 8.001);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  for (const Limits denied :
       {Limits{.elements = 0U, .bytes = 1024U, .evaluations = 10000U},
        Limits{.elements = 16U,
               .bytes = sizeof(Scalar) - 1U,
               .evaluations = 10000U},
        Limits{.elements = 16U, .bytes = 1024U, .evaluations = 0U}}) {
    const auto center = mean(law.value(), policy, denied);
    const auto spread = variance(law.value(), policy, denied);
    VSS_CHECK(!center && center.status().code() == ErrorCode::ResourceLimit);
    VSS_CHECK(!spread && spread.status().code() == ErrorCode::ResourceLimit);
  }
  ProbabilityPolicy invalid = policy;
  invalid.iteration.abs = 0.0;
  const auto center = mean(law.value(), invalid, limits);
  const auto spread = variance(law.value(), invalid, limits);
  VSS_CHECK(!center && center.status().code() == ErrorCode::InvalidTolerance);
  VSS_CHECK(!spread && spread.status().code() == ErrorCode::InvalidTolerance);

  const auto huge = truncatedNormal(0.0, 1e200, -1e200, 1e200);
  VSS_CHECK(huge);
  if (huge) {
    const auto unrepresentable = variance(huge.value(), policy, limits);
    VSS_CHECK(!unrepresentable &&
              unrepresentable.status().code() == ErrorCode::NonFiniteResult);
  }
}
} // namespace

int main() {
  checkGrid();
  checkMomentFailures();
}
