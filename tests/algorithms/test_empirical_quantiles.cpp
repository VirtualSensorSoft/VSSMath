#include "Test.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <vss/math/Core.hpp>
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

void empiricalGrid() {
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
      // Duplicate atoms retain their combined weight in the independent mean.
      const long double expectedMean =
          static_cast<long double>(offset) + (1.7L * scale);
      const auto center =
          mean(law.value(), policy,
               {.elements = 16U, .bytes = 1024U, .evaluations = 100U});
      VSS_CHECK(center);
      if (center) {
        const Scalar rounded = static_cast<Scalar>(expectedMean);
        const long double ulp =
            std::nextafter(rounded, std::numeric_limits<Scalar>::infinity()) -
            static_cast<long double>(rounded);
        const long double tolerance = (2.0L * ulp) + (1.0e-12L * scale);
        VSS_CHECK(std::abs(center.value() - expectedMean) <= tolerance);
      }
      const std::array<Scalar, 3> support{atoms.at(0), atoms.at(2),
                                          atoms.at(3)};
      constexpr std::array<Scalar, 3> mass{0.3, 0.3, 0.4};
      constexpr std::array<Scalar, 3> cumulative{0.3, 0.6, 1.0};
      for (Index i = 0U; i < support.size(); ++i) {
        const auto value = evaluate(law.value(), support.at(i), policy);
        VSS_CHECK(value);
        if (value) {
          VSS_CHECK(std::abs(value.value().density_or_mass - mass.at(i)) <
                    1.0e-14);
          VSS_CHECK(std::abs(value.value().cdf - cumulative.at(i)) < 1.0e-14);
        }
      }
      for (const Scalar p :
           {0.0, 0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12, 1.0, 0.3,
            0.6, std::nextafter(0.3, 1.0), std::nextafter(0.6, 1.0)}) {
        Index expected = 0U;
        while (expected + 1U < support.size() && cumulative.at(expected) < p) {
          ++expected;
        }
        const auto q = quantile(law.value(), p, policy);
        VSS_CHECK(q);
        if (q) {
          VSS_CHECK(q.value() == support.at(expected));
        }
      }
    }
  }
}
} // namespace

int main() {
  try {
    empiricalGrid();
  } catch (...) {
    return 1;
  }
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.evaluate
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.quantile
