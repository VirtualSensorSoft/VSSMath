#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/Vector.hpp>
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
constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 100U};

void empiricalVarianceRegimes() {
  constexpr std::array<Scalar, 4> base{-2.0, -2.0, 1.0, 5.0};
  constexpr std::array<std::array<Scalar, 4>, 4> weights{
      {{1.0, 2.0, 3.0, 4.0},
       {0.0, 1.0, 0.0, 0.0},
       {4.0, 0.0, 2.0, 1.0},
       {1.0, 1.0, 1.0, 1.0}}};
  for (const auto& masses : weights) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      for (const Scalar offset : {-7.0, 0.0, 16.0}) {
        std::array<Scalar, 4> values{};
        long double total = 0.0L;
        long double weighted = 0.0L;
        for (Index i = 0; i < values.size(); ++i) {
          values.at(i) = offset + (scale * base.at(i));
          total += masses.at(i);
          weighted += static_cast<long double>(masses.at(i)) * values.at(i);
        }
        const long double center = weighted / total;
        long double sum = 0.0L;
        for (Index i = 0; i < values.size(); ++i) {
          const long double d = values.at(i) - center;
          sum += masses.at(i) * d * d;
        }
        const auto x = ConstVectorView::create(values, values.size());
        const auto w = ConstVectorView::create(masses, masses.size());
        VSS_CHECK(x.hasValue() && w.hasValue());
        if (!x || !w) {
          continue;
        }
        const auto law = empirical(x.value(), w.value(), limits);
        VSS_CHECK(law.hasValue());
        if (!law) {
          continue;
        }
        const auto meanResult = mean(law.value(), policy, limits);
        VSS_CHECK(meanResult.hasValue());
        if (meanResult) {
          const auto reference = static_cast<Scalar>(weighted / total);
          VSS_CHECK(std::abs(meanResult.value() - reference) <=
                    1e-12 * (1.0 + std::abs(reference)));
        }
        const auto actual = variance(law.value(), policy, limits);
        VSS_CHECK(actual.hasValue());
        if (actual) {
          const auto reference = static_cast<Scalar>(sum / total);
          VSS_CHECK(std::abs(actual.value() - reference) <=
                    1e-12 * (1.0 + std::abs(reference)));
        }
        const auto capped = variance(law.value(), policy,
                                     {.elements = 16U,
                                      .bytes = sizeof(Scalar) - 1U,
                                      .evaluations = 100U});
        VSS_CHECK(!capped &&
                  capped.status().code() == ErrorCode::ResourceLimit);
      }
    }
  }
  constexpr std::array<Scalar, 2> adjacent{1e16, 1e16 + 2.0};
  constexpr std::array<Scalar, 2> equal{1.0, 1.0};
  const auto x = ConstVectorView::create(adjacent, adjacent.size());
  const auto w = ConstVectorView::create(equal, equal.size());
  VSS_CHECK(x && w);
  if (x && w) {
    const auto law = empirical(x.value(), w.value(), limits);
    VSS_CHECK(law.hasValue());
    if (law) {
      const auto actual = variance(law.value(), policy, limits);
      VSS_CHECK(actual && std::abs(actual.value() - 1.0) <= 1e-14);
    }
  }
}
void empiricalTranslatedMomentsAndFailures() {
  constexpr std::array<Scalar, 3> masses{1.0, 2.0, 1.0};
  const auto weights = ConstVectorView::create(masses, masses.size());
  VSS_CHECK(weights);
  if (!weights) {
    return;
  }
  for (const Scalar origin : {-1.0e16, 1.0e12, 1.0e16}) {
    for (const Scalar scale : {4.0, 16.0}) {
      const std::array<Scalar, 3> atoms{origin, origin + scale,
                                        origin + (3.0 * scale)};
      const auto values = ConstVectorView::create(atoms, atoms.size());
      VSS_CHECK(values);
      if (!values) {
        continue;
      }
      const auto law = empirical(values.value(), weights.value(), limits);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      // Offsets 0,1,3 with masses 1,2,1 have mean 5/4 and
      // centered second moment 19/16. Compute in shifted coordinates.
      const auto center = mean(law.value(), policy, limits);
      const auto spread = variance(law.value(), policy, limits);
      VSS_CHECK(center && spread);
      if (center && spread) {
        const auto expectedMean = static_cast<Scalar>(
            static_cast<long double>(origin) + (1.25L * scale));
        const Scalar expectedVariance = 19.0 * scale * scale / 16.0;
        VSS_CHECK(center.value() == expectedMean);
        VSS_CHECK(std::abs(spread.value() - expectedVariance) <=
                  (1.0e-13 * expectedVariance));
      }
      auto invalid = policy;
      invalid.iteration.abs = 0.0;
      const auto invalidMean = mean(law.value(), invalid, limits);
      const auto invalidVariance = variance(law.value(), invalid, limits);
      VSS_CHECK(!invalidMean &&
                invalidMean.status().code() == ErrorCode::InvalidTolerance);
      VSS_CHECK(!invalidVariance &&
                invalidVariance.status().code() == ErrorCode::InvalidTolerance);
      constexpr Limits noWork{
          .elements = 16U, .bytes = 1024U, .evaluations = 0U};
      const auto limitedMean = mean(law.value(), policy, noWork);
      const auto limitedVariance = variance(law.value(), policy, noWork);
      VSS_CHECK(!limitedMean &&
                limitedMean.status().code() == ErrorCode::ResourceLimit);
      VSS_CHECK(!limitedVariance &&
                limitedVariance.status().code() == ErrorCode::ResourceLimit);
    }
  }
  constexpr std::array<Scalar, 2> huge{-1.0e200, 1.0e200};
  constexpr std::array<Scalar, 2> equal{1.0, 1.0};
  const auto values = ConstVectorView::create(huge, huge.size());
  const auto equalWeights = ConstVectorView::create(equal, equal.size());
  VSS_CHECK(values && equalWeights);
  if (values && equalWeights) {
    const auto law = empirical(values.value(), equalWeights.value(), limits);
    VSS_CHECK(law);
    if (law) {
      const auto center = mean(law.value(), policy, limits);
      const auto spread = variance(law.value(), policy, limits);
      VSS_CHECK(center && center.value() == 0.0);
      VSS_CHECK(!spread &&
                spread.status().code() == ErrorCode::NonFiniteResult);
    }
  }
}
} // namespace

int main() {
  try {
    empiricalVarianceRegimes();
    empiricalTranslatedMomentsAndFailures();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
