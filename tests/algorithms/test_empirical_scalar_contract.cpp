#include "Test.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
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
constexpr Limits limits{.elements = 128U, .bytes = 8192U, .evaluations = 1000U};

void checkLogProbability(Scalar actual, Scalar probability) {
  if (probability == 0.0) {
    VSS_CHECK(actual == -std::numeric_limits<Scalar>::infinity());
  } else {
    VSS_CHECK(std::abs(actual - std::log(probability)) <= 1.0e-13);
  }
}

void empiricalScalarContract() {
  for (const Scalar scale : {0.25, 1.0, 4.0}) {
    for (const Scalar offset : {-2.0, 0.0, 1.0e12}) {
      std::array<Scalar, 5> atoms{
          offset + (2.0 * scale), offset + (9.0 * scale),
          offset - (2.0 * scale), offset + (2.0 * scale),
          offset + (5.0 * scale)};
      std::array<Scalar, 5> weights{1.0, 0.0, 2.0, 1.0, 4.0};
      const auto values = ConstVectorView::create(atoms, atoms.size());
      const auto masses = ConstVectorView::create(weights, weights.size());
      VSS_CHECK(values && masses);
      if (!values || !masses) {
        continue;
      }
      const auto law = empirical(values.value(), masses.value(), limits);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      // Construction retains its own normalized atoms and masses.
      atoms.fill(100.0);
      weights.fill(0.0);
      const std::array<Scalar, 3> support{offset - (2.0 * scale),
                                          offset + (2.0 * scale),
                                          offset + (5.0 * scale)};
      constexpr std::array<Scalar, 3> mass{0.25, 0.25, 0.5};
      constexpr std::array<Scalar, 3> cumulative{0.25, 0.5, 1.0};
      const Scalar infinity = std::numeric_limits<Scalar>::infinity();
      for (Index i = 0; i < support.size(); ++i) {
        for (const bool atAtom : {false, true}) {
          const Scalar x =
              atAtom ? support.at(i) : std::nextafter(support.at(i), -infinity);
          const auto result = evaluate(law.value(), x, policy);
          VSS_CHECK(result);
          if (!result) {
            continue;
          }
          const Scalar expectedMass = atAtom ? mass.at(i) : 0.0;
          Scalar cdf = 0.0;
          if (atAtom) {
            cdf = cumulative.at(i);
          } else if (i > 0U) {
            cdf = cumulative.at(i - 1U);
          }
          const Scalar survival = 1.0 - cdf;
          VSS_CHECK(std::abs(result.value().density_or_mass - expectedMass) <=
                    1.0e-14);
          VSS_CHECK(std::abs(result.value().cdf - cdf) <= 1.0e-14);
          VSS_CHECK(std::abs(result.value().survival - survival) <= 1.0e-14);
          checkLogProbability(result.value().log_density_or_mass, expectedMass);
          checkLogProbability(result.value().log_tails.log_cdf, cdf);
          checkLogProbability(result.value().log_tails.log_survival, survival);
        }
      }
      const Scalar zeroAtom = offset + (9.0 * scale);
      const auto absent = evaluate(law.value(), zeroAtom, policy);
      VSS_CHECK(absent);
      if (absent) {
        VSS_CHECK(absent.value().density_or_mass == 0.0);
        VSS_CHECK(absent.value().cdf == 1.0);
      }
      for (const Scalar p :
           {0.0, 0x1p-12, 0.01, 0.25, std::nextafter(0.25, 1.0), 0.5,
            std::nextafter(0.5, 1.0), 0.75, 0.99, 1.0 - 0x1p-12, 1.0}) {
        Index i = 0U;
        while (i + 1U < support.size() && cumulative.at(i) < p) {
          ++i;
        }
        const auto q = quantile(law.value(), p, policy);
        VSS_CHECK(q);
        if (q) {
          VSS_CHECK(q.value() == support.at(i));
        }
      }
      const auto center = mean(law.value(), policy, limits);
      VSS_CHECK(center);
      if (center) {
        const Scalar expected = offset + (2.5 * scale);
        VSS_CHECK(std::abs(center.value() - expected) <=
                  (2.0 * std::numeric_limits<Scalar>::epsilon() *
                   std::abs(expected)) +
                      1.0e-12);
      }
    }
  }
}
} // namespace

int main() {
  try {
    empiricalScalarContract();
  } catch (...) {
    return 1;
  }
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.construct
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.evaluate
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.quantile
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.mean
