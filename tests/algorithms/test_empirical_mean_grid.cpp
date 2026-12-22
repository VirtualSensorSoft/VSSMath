#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/VectorView.hpp>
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

void empiricalMeanGrid() {
  constexpr std::array<Scalar, 4> weights{1.0, 2.0, 3.0, 4.0};
  const auto masses = ConstVectorView::create(weights, weights.size());
  VSS_CHECK(masses);
  if (!masses) {
    return;
  }
  for (const Scalar scale : {0.25, 1.0, 4.0}) {
    for (const Scalar offset : {-2.0, 0.0, 1.0e12}) {
      const std::array<Scalar, 4> atoms{offset - (2.0 * scale),
                                        offset - (2.0 * scale), offset + scale,
                                        offset + (5.0 * scale)};
      const auto values = ConstVectorView::create(atoms, atoms.size());
      VSS_CHECK(values);
      if (!values) {
        continue;
      }
      const auto law =
          empirical(values.value(), masses.value(),
                    {.elements = 16U, .bytes = 1024U, .evaluations = 100U});
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      const auto center =
          mean(law.value(), policy,
               {.elements = 16U, .bytes = 1024U, .evaluations = 100U});
      VSS_CHECK(center);
      if (center) {
        // Weighted offsets are (-2*3 + 1*3 + 5*4)/10 = 1.7.
        const Scalar expected = offset + (1.7 * scale);
        const Scalar tolerance =
            std::max(1.0e-12, 2.0 * std::numeric_limits<Scalar>::epsilon() *
                                  std::abs(expected));
        VSS_CHECK(std::abs(center.value() - expected) <= tolerance);
      }
      const auto limited =
          mean(law.value(), policy,
               {.elements = 1U, .bytes = 1U, .evaluations = 100U});
      VSS_CHECK(!limited &&
                limited.status().code() == ErrorCode::ResourceLimit);
    }
  }
}
} // namespace

int main() {
  try {
    empiricalMeanGrid();
  } catch (...) {
    return 1;
  }
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.mean
