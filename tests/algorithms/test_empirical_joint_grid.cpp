#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/SampleView.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/covariance/PropagationResult.hpp>
#include <vss/math/probability/DistributionMoments.hpp>
#include <vss/math/probability/Gaussian.hpp>
#include <vss/math/probability/Likelihood.hpp>
#include <vss/math/statistics/Weighted.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

void empiricalJointGrid() {
  const ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                               .rel = 1.0e-13,
                                               .max_iterations = 1000U,
                                               .max_evaluations = 10000U,
                                               .bracket = std::nullopt},
                                 .max_draws = 10000U,
                                 .abs_log_error = 2.0e-9};
  constexpr Limits limits{
      .elements = 256U, .bytes = 16384U, .evaluations = 1000U};
  for (const Index dimension : {1U, 2U, 4U}) {
    for (const bool deficient : {false, true}) {
      for (const bool rotated : {false, true}) {
        if (rotated && dimension == 1U) {
          continue;
        }
        const Index count = 2U * dimension;
        Matrix rows(count, dimension, 0.0);
        Vector masses(count, 0.0);
        Scalar total = 0.0;
        for (Index i = 0; i < count; ++i) {
          const Index axis = i / 2U;
          const Scalar amplitude = deficient && axis + 1U == dimension
                                       ? 0.0
                                       : static_cast<Scalar>(axis + 1U);
          rows.at(i, axis) = i % 2U == 0U ? amplitude : -amplitude;
          if (rotated) {
            const Scalar a = rows.at(i, 0U);
            const Scalar b = rows.at(i, 1U);
            rows.at(i, 0U) = (0.6 * a) - (0.8 * b);
            rows.at(i, 1U) = (0.8 * a) + (0.6 * b);
          }
          masses.at(i) = static_cast<Scalar>(i + 1U);
          total += masses.at(i);
        }
        const std::array<Index, 1> shape{dimension};
        const SampleView observations{
            .rows = rows.view(), .observation_shape = shape, .valid = {}};
        const ConstVectorView massView = masses.view();
        const statistics::WeightSpec weights{.rule = WeightRule::empirical,
                                             .rowWeights = massView,
                                             .componentWeights = std::nullopt,
                                             .frequencyCounts = {}};
        const auto law = empiricalJoint(observations, weights, limits);
        VSS_CHECK(law.hasValue());
        if (!law) {
          continue;
        }
        Vector referenceMean(dimension, 0.0);
        for (Index i = 0; i < count; ++i) {
          for (Index j = 0; j < dimension; ++j) {
            referenceMean.at(j) += masses.at(i) * rows.at(i, j) / total;
          }
        }
        const auto actualMean = mean(law.value(), policy, limits);
        const auto actualCovariance =
            probability::covariance(law.value(), policy, limits);
        VSS_CHECK(actualMean.hasValue() && actualCovariance.hasValue());
        if (actualMean && actualCovariance) {
          for (Index j = 0; j < dimension; ++j) {
            VSS_CHECK(std::abs(actualMean.value().at(j) - referenceMean.at(j)) <
                      1.0e-12);
            for (Index k = 0; k < dimension; ++k) {
              Scalar reference = 0.0;
              for (Index i = 0; i < count; ++i) {
                reference += masses.at(i) *
                             (rows.at(i, j) - referenceMean.at(j)) *
                             (rows.at(i, k) - referenceMean.at(k)) / total;
              }
              VSS_CHECK(std::abs(actualCovariance.value().at(j, k) -
                                 reference) < 1.0e-12);
            }
          }
        }
        for (Index i = 0; i < count; ++i) {
          Vector atom(dimension, 0.0);
          Scalar atomMass = 0.0;
          for (Index j = 0; j < dimension; ++j) {
            atom.at(j) = rows.at(i, j);
          }
          for (Index k = 0; k < count; ++k) {
            bool equal = true;
            for (Index j = 0; j < dimension; ++j) {
              equal = equal && rows.at(k, j) == atom.at(j);
            }
            if (equal) {
              atomMass += masses.at(k) / total;
            }
          }
          const auto logMass = logLikelihood(law.value(), atom.view(), policy);
          VSS_CHECK(logMass.hasValue());
          if (logMass) {
            VSS_CHECK(std::abs(logMass.value() - std::log(atomMass)) < 1.0e-12);
          }
        }
        Vector absent(dimension, 100.0);
        const auto offSupport =
            logLikelihood(law.value(), absent.view(), policy);
        VSS_CHECK(offSupport.hasValue());
        if (offSupport) {
          VSS_CHECK(offSupport.value() ==
                    -std::numeric_limits<Scalar>::infinity());
        }
      }
    }
  }
}
} // namespace

int main() {
  try {
    empiricalJointGrid();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
