#include "Test.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/DistributionMoments.hpp>
#include <vss/math/probability/Gaussian.hpp>
#include <vss/math/probability/Likelihood.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

SolvePolicy solvePolicy(RankPolicy rank = RankPolicy::supported_subspace) {
  return {.iteration = {.abs = 1.0e-12,
                        .rel = 1.0e-12,
                        .max_iterations = 100U,
                        .max_evaluations = 1000U,
                        .bracket = std::nullopt},
          .rank_abs = 1.0e-14,
          .rank_rel = 1.0e-12,
          .reciprocal_condition_floor = 0.0,
          .rank = rank,
          .restart = 0U};
}

ProbabilityPolicy probabilityPolicy() {
  return {{1.0e-13, 1.0e-13, 1000U, 10000U, std::nullopt}, 10000U, 2.0e-9};
}

void likelihoodAtGaussianCenter() {
  const std::array<Scalar, 2> locationValues{0.0, 0.0};
  const auto location = ConstVectorView::create(locationValues, 2U);
  Matrix covarianceMatrix(2U, 2U, 0.0);
  covarianceMatrix.at(0U, 0U) = 1.0;
  covarianceMatrix.at(1U, 1U) = 4.0;
  const auto law = multivariateNormal(location.value(), covarianceMatrix.view(),
                                      solvePolicy(), {128U, 4096U, 10000U});
  VSS_CHECK(law.hasValue());
  if (law) {
    const auto result =
        logLikelihood(law.value(), location.value(), probabilityPolicy());
    VSS_CHECK(result.hasValue());
    if (result) {
      VSS_CHECK(std::abs(result.value() + std::log(4.0 * std::numbers::pi)) <
                1.0e-12);
    }
    auto invalidPolicy = probabilityPolicy();
    invalidPolicy.abs_log_error = 0.0;
    VSS_CHECK(logLikelihood(law.value(), location.value(), invalidPolicy)
                  .status()
                  .code() == ErrorCode::InvalidTolerance);
  }
}

void acceptedMultivariateNormalFactoryFixtures() {
  const std::array<Scalar, 2> center{0.0, 0.0};
  const auto location = ConstVectorView::create(center, 2U);
  Matrix diagonal(2U, 2U, 0.0);
  diagonal.at(0U, 0U) = 1.0;
  diagonal.at(1U, 1U) = 4.0;
  const auto fullRank = multivariateNormal(location.value(), diagonal.view(),
                                           solvePolicy(), {32U, 1024U, 1000U});
  VSS_CHECK(fullRank.hasValue());
  if (fullRank) {
    VSS_CHECK(fullRank.value().supportRank() == 2U);
    const auto logAtCenter =
        logLikelihood(fullRank.value(), location.value(), probabilityPolicy());
    VSS_CHECK(logAtCenter.hasValue());
    if (logAtCenter) {
      VSS_CHECK(std::abs(std::exp(logAtCenter.value()) -
                         1.0 / (4.0 * std::numbers::pi)) < 1.0e-13);
    }
  }

  Matrix rankOne(2U, 2U, 0.0);
  rankOne.at(0U, 0U) = 1.0;
  const auto singular = multivariateNormal(location.value(), rankOne.view(),
                                           solvePolicy(), {32U, 1024U, 1000U});
  VSS_CHECK(singular.hasValue());
  if (singular) {
    VSS_CHECK(singular.value().supportRank() == 1U);
    const auto onSupport =
        logLikelihood(singular.value(), location.value(), probabilityPolicy());
    const std::array<Scalar, 2> offSupportValues{0.0, 1.0};
    const auto offSupport = ConstVectorView::create(offSupportValues, 2U);
    const auto logOffSupport = logLikelihood(
        singular.value(), offSupport.value(), probabilityPolicy());
    VSS_CHECK(onSupport.hasValue() && logOffSupport.hasValue());
    if (onSupport && logOffSupport) {
      VSS_CHECK(std::abs(std::exp(onSupport.value()) -
                         1.0 / std::sqrt(2.0 * std::numbers::pi)) < 1.0e-13);
      VSS_CHECK(std::exp(logOffSupport.value()) == 0.0);
    }
  }

  Matrix indefinite(2U, 2U, 0.0);
  indefinite.at(0U, 0U) = 1.0;
  indefinite.at(0U, 1U) = 2.0;
  indefinite.at(1U, 0U) = 2.0;
  indefinite.at(1U, 1U) = 1.0;
  VSS_CHECK(multivariateNormal(location.value(), indefinite.view(),
                               solvePolicy(), {32U, 1024U, 1000U})
                .status()
                .code() == ErrorCode::NotPositiveSemidefinite);
}

void acceptedMultivariateStudentTFactoryFixtures() {
  constexpr Scalar tolerance = 2.0e-9;
  const std::array<Scalar, 1> scalarCenter{0.0};
  const auto scalarLocation = ConstVectorView::create(scalarCenter, 1U);
  Matrix scalarScale(1U, 1U, 1.0);
  const auto oneDimensional =
      multivariateStudentT(scalarLocation.value(), scalarScale.view(), 3.0,
                           solvePolicy(), {32U, 1024U, 1000U});
  const auto scalarStudent = studentT(3.0, 0.0, 1.0);
  VSS_CHECK(oneDimensional.hasValue() && scalarStudent.hasValue());
  if (oneDimensional && scalarStudent) {
    const auto jointCenter = logLikelihood(
        oneDimensional.value(), scalarLocation.value(), probabilityPolicy());
    const auto scalarCenterEvaluation =
        evaluate(scalarStudent.value(), 0.0, probabilityPolicy());
    const std::array<Scalar, 1> tailValue{2.0};
    const auto tailView = ConstVectorView::create(tailValue, 1U);
    const auto jointTail = logLikelihood(oneDimensional.value(),
                                         tailView.value(), probabilityPolicy());
    const auto scalarTail =
        evaluate(scalarStudent.value(), 2.0, probabilityPolicy());
    VSS_CHECK(jointCenter.hasValue() && scalarCenterEvaluation.hasValue());
    VSS_CHECK(jointTail.hasValue() && scalarTail.hasValue());
    if (jointCenter && scalarCenterEvaluation) {
      const Scalar independentCenterDensity =
          2.0 / (std::numbers::pi * std::numbers::sqrt3);
      VSS_CHECK(std::abs(std::exp(jointCenter.value()) -
                         independentCenterDensity) < tolerance);
      VSS_CHECK(std::abs(std::exp(jointCenter.value()) -
                         scalarCenterEvaluation.value().density_or_mass) <
                tolerance);
      VSS_CHECK(scalarCenterEvaluation.value().cdf == 0.5);
    }
    if (jointTail && scalarTail) {
      const Scalar independentTailDensity =
          (2.0 / (std::numbers::pi * std::numbers::sqrt3)) *
          std::pow(1.0 + 4.0 / 3.0, -2.0);
      VSS_CHECK(std::abs(jointTail.value() -
                         scalarTail.value().log_density_or_mass) < tolerance);
      VSS_CHECK(std::abs(std::exp(jointTail.value()) - independentTailDensity) <
                tolerance);
      const Scalar independentCdf =
          0.5 + (std::atan(2.0 / std::numbers::sqrt3) +
                 2.0 * std::numbers::sqrt3 / 7.0) /
                    std::numbers::pi;
      VSS_CHECK(std::abs(scalarTail.value().cdf - independentCdf) < tolerance);
    }
    const auto oneDimensionalCovariance = probability::covariance(
        oneDimensional.value(), probabilityPolicy(), {8U, 128U, 100U});
    VSS_CHECK(oneDimensionalCovariance.hasValue());
    if (oneDimensionalCovariance) {
      VSS_CHECK(std::abs(oneDimensionalCovariance.value().at(0U, 0U) - 3.0) <
                tolerance);
    }
    const auto secondMoment =
        rawMoment(scalarStudent.value(), 2U, probabilityPolicy());
    VSS_CHECK(secondMoment.hasValue());
    if (secondMoment) {
      VSS_CHECK(std::abs(secondMoment.value() - 3.0) < tolerance);
    }
  }

  const std::array<Scalar, 2> center{0.0, 0.0};
  const auto location = ConstVectorView::create(center, 2U);
  Matrix diagonalScale(2U, 2U, 0.0);
  diagonalScale.at(0U, 0U) = 1.0;
  diagonalScale.at(1U, 1U) = 4.0;
  const auto fullRank =
      multivariateStudentT(location.value(), diagonalScale.view(), 4.0,
                           solvePolicy(), {32U, 1024U, 1000U});
  VSS_CHECK(fullRank.hasValue());
  if (fullRank) {
    const auto centerDensity =
        logLikelihood(fullRank.value(), location.value(), probabilityPolicy());
    const auto covarianceMatrix = probability::covariance(
        fullRank.value(), probabilityPolicy(), {16U, 512U, 1000U});
    VSS_CHECK(centerDensity.hasValue() && covarianceMatrix.hasValue());
    if (centerDensity) {
      VSS_CHECK(std::abs(std::exp(centerDensity.value()) -
                         1.0 / (4.0 * std::numbers::pi)) < tolerance);
    }
    if (covarianceMatrix) {
      VSS_CHECK(std::abs(covarianceMatrix.value().at(0U, 0U) - 2.0) <
                tolerance);
      VSS_CHECK(std::abs(covarianceMatrix.value().at(1U, 1U) - 8.0) <
                tolerance);
      VSS_CHECK(std::abs(covarianceMatrix.value().at(0U, 1U)) < tolerance);
    }
  }

  const auto covarianceBoundary =
      multivariateStudentT(scalarLocation.value(), scalarScale.view(), 2.0,
                           solvePolicy(), {32U, 1024U, 1000U});
  const auto scalarBoundary = studentT(2.0, 0.0, 1.0);
  VSS_CHECK(covarianceBoundary.hasValue() && scalarBoundary.hasValue());
  if (covarianceBoundary) {
    const auto stillEvaluable =
        logLikelihood(covarianceBoundary.value(), scalarLocation.value(),
                      probabilityPolicy());
    VSS_CHECK(stillEvaluable.hasValue());
    const auto undefinedCovariance = probability::covariance(
        covarianceBoundary.value(), probabilityPolicy(), {8U, 128U, 100U});
    VSS_CHECK(!undefinedCovariance.hasValue());
    VSS_CHECK(undefinedCovariance.status().code() == ErrorCode::InvalidDomain);
  }
  if (scalarBoundary) {
    VSS_CHECK(
        evaluate(scalarBoundary.value(), 0.0, probabilityPolicy()).hasValue());
    const auto undefinedSecondMoment =
        rawMoment(scalarBoundary.value(), 2U, probabilityPolicy());
    VSS_CHECK(!undefinedSecondMoment.hasValue());
    VSS_CHECK(undefinedSecondMoment.status().code() ==
              ErrorCode::InvalidDomain);
  }

  Matrix indefiniteScale(1U, 1U, -1.0);
  const auto rejected =
      multivariateStudentT(scalarLocation.value(), indefiniteScale.view(), 4.0,
                           solvePolicy(), {32U, 1024U, 1000U});
  VSS_CHECK(!rejected.hasValue());
  VSS_CHECK(rejected.status().code() == ErrorCode::NotPositiveSemidefinite);
}

// Known eigensystems provide independent density and moment references.
void multivariateNormalScaleGrid() {
  constexpr Limits limits{128U, 4096U, 1000U};
  constexpr Scalar tolerance = 3.0e-9;
  for (const Index dimension : {1U, 2U, 4U}) {
    for (const bool rotated : {false, true}) {
      if (dimension == 1U && rotated) {
        continue;
      }
      for (const bool singular : {false, true}) {
        const Index rank = singular ? dimension - 1U : dimension;
        Matrix scale(dimension, dimension, 0.0);
        Matrix basis(dimension, dimension, 0.0);
        for (Index i = 0U; i < dimension; ++i) {
          basis.at(i, i) = 1.0;
        }
        if (rotated) {
          constexpr Scalar halfRoot = std::numbers::sqrt2 / 2.0;
          basis.at(0U, 0U) = halfRoot;
          basis.at(1U, 0U) = halfRoot;
          basis.at(0U, 1U) = -halfRoot;
          basis.at(1U, 1U) = halfRoot;
        }
        Scalar logDet = 0.0;
        for (Index k = 0U; k < rank; ++k) {
          const auto eigenvalue = static_cast<Scalar>(k + 1U);
          logDet += std::log(eigenvalue);
          for (Index i = 0U; i < dimension; ++i) {
            for (Index j = 0U; j < dimension; ++j) {
              scale.at(i, j) += eigenvalue * basis.at(i, k) * basis.at(j, k);
            }
          }
        }
        Vector location(dimension, 0.0);
        for (Index i = 0U; i < dimension; ++i) {
          location.at(i) = static_cast<Scalar>(i) - 2.0;
        }
        const auto law = multivariateNormal(location.view(), scale.view(),
                                            solvePolicy(), limits);
        VSS_CHECK(law.hasValue());
        if (!law) {
          continue;
        }
        VSS_CHECK(law.value().supportRank() == rank);
        const auto m = mean(law.value(), probabilityPolicy(), limits);
        const auto c =
            probability::covariance(law.value(), probabilityPolicy(), limits);
        VSS_CHECK(m.hasValue() && c.hasValue());
        if (m && c) {
          for (Index i = 0U; i < dimension; ++i) {
            VSS_CHECK(m.value().at(i) == location.at(i));
            for (Index j = 0U; j < dimension; ++j) {
              VSS_CHECK(std::abs(c.value().at(i, j) - scale.at(i, j)) <
                        tolerance);
            }
          }
        }
        for (const Scalar radius : {0.0, 1.0, 4.0}) {
          Vector point(dimension, 0.0);
          Scalar q = 0.0;
          for (Index i = 0U; i < dimension; ++i) {
            point.at(i) = location.at(i);
            for (Index k = 0U; k < rank; ++k) {
              const Scalar coordinate = radius * static_cast<Scalar>(k + 1U);
              point.at(i) += basis.at(i, k) * coordinate;
              if (i == 0U) {
                q += coordinate * coordinate / static_cast<Scalar>(k + 1U);
              }
            }
          }
          const auto actual =
              logLikelihood(law.value(), point.view(), probabilityPolicy());
          VSS_CHECK(actual.hasValue());
          const Scalar expected = -0.5 * (static_cast<Scalar>(rank) *
                                              std::log(2.0 * std::numbers::pi) +
                                          logDet + q);
          if (actual) {
            VSS_CHECK(std::abs(actual.value() - expected) < tolerance);
          }
        }
        if (singular) {
          Vector outside(dimension, 0.0);
          for (Index i = 0U; i < dimension; ++i) {
            outside.at(i) = location.at(i) + basis.at(i, rank);
          }
          const auto actual =
              logLikelihood(law.value(), outside.view(), probabilityPolicy());
          VSS_CHECK(actual.hasValue());
          if (actual) {
            VSS_CHECK(actual.value() ==
                      -std::numeric_limits<Scalar>::infinity());
          }
        }
      }
    }
  }
}

void jointNormalMomentAnchor() {
  const std::array<Scalar, 2> coordinates{1.0, -2.0};
  const auto location =
      ConstVectorView::create(coordinates, coordinates.size());
  VSS_CHECK(location);
  if (!location) {
    return;
  }
  Matrix scale(2U, 2U, 0.0);
  scale.at(0U, 0U) = 4.0;
  scale.at(0U, 1U) = 1.0;
  scale.at(1U, 0U) = 1.0;
  scale.at(1U, 1U) = 9.0;
  constexpr Limits limits{32U, 1024U, 1000U};
  const auto law =
      multivariateNormal(location.value(), scale.view(), solvePolicy(), limits);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  const auto center = mean(law.value(), probabilityPolicy(), limits);
  const auto covarianceMatrix =
      probability::covariance(law.value(), probabilityPolicy(), limits);
  VSS_CHECK(center && covarianceMatrix);
  if (center && covarianceMatrix) {
    VSS_CHECK(center.value().size() == 2U);
    for (Index i = 0U; i < 2U; ++i) {
      VSS_CHECK(std::abs(center.value().at(i) - coordinates.at(i)) < 1e-12);
      for (Index j = 0U; j < 2U; ++j) {
        VSS_CHECK(std::abs(covarianceMatrix.value().at(i, j) - scale.at(i, j)) <
                  1e-12);
      }
    }
  }
}

void gaussianMomentReductionAndSingularAnchor() {
  constexpr Limits limits{
      .elements = 64U, .bytes = 2048U, .evaluations = 1000U};
  const std::array<Scalar, 1> scalarCenter{2.0};
  const auto scalarLocation = ConstVectorView::create(scalarCenter, 1U);
  VSS_CHECK(scalarLocation);
  if (!scalarLocation) {
    return;
  }
  Matrix scalarScale(1U, 1U, 4.0);
  const auto scalarLaw = multivariateNormal(
      scalarLocation.value(), scalarScale.view(), solvePolicy(), limits);
  VSS_CHECK(scalarLaw);
  if (scalarLaw) {
    const auto m = mean(scalarLaw.value(), probabilityPolicy(), limits);
    const auto c =
        probability::covariance(scalarLaw.value(), probabilityPolicy(), limits);
    VSS_CHECK(m && c);
    if (m && c) {
      VSS_CHECK(m.value().size() == 1U);
      VSS_CHECK(c.value().rows() == 1U && c.value().columns() == 1U);
      VSS_CHECK(m.value().at(0U) == 2.0);
      VSS_CHECK(c.value().at(0U, 0U) == 4.0);
    }
  }

  const std::array<Scalar, 2> singularCenter{1.0, -2.0};
  const auto singularLocation = ConstVectorView::create(singularCenter, 2U);
  VSS_CHECK(singularLocation);
  if (!singularLocation) {
    return;
  }
  const Matrix singularScale(2U, 2U, 1.0);
  const auto singularLaw = multivariateNormal(
      singularLocation.value(), singularScale.view(), solvePolicy(), limits);
  VSS_CHECK(singularLaw);
  if (singularLaw) {
    VSS_CHECK(singularLaw.value().supportRank() == 1U);
    const auto m = mean(singularLaw.value(), probabilityPolicy(), limits);
    const auto c = probability::covariance(singularLaw.value(),
                                           probabilityPolicy(), limits);
    VSS_CHECK(m && c);
    if (m && c) {
      VSS_CHECK(m.value().size() == 2U);
      VSS_CHECK(c.value().rows() == 2U && c.value().columns() == 2U);
      for (Index i = 0U; i < 2U; ++i) {
        VSS_CHECK(m.value().at(i) == singularCenter.at(i));
        for (Index j = 0U; j < 2U; ++j) {
          VSS_CHECK(std::abs(c.value().at(i, j) - 1.0) < 1.0e-12);
        }
      }
    }
  }
}

void jointMomentOutputLimitsAndOrder() {
  const std::array<Scalar, 4> coordinates{4.0, -3.0, 2.0, 1.0};
  const auto location =
      ConstVectorView::create(coordinates, coordinates.size());
  VSS_CHECK(location.hasValue());
  if (!location) {
    return;
  }
  Matrix scale(4U, 4U, 0.0);
  for (Index i = 0U; i < 4U; ++i) {
    scale.at(i, i) = 1.0;
  }
  constexpr Limits ample{128U, 4096U, 1000U};
  const auto law =
      multivariateNormal(location.value(), scale.view(), solvePolicy(), ample);
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  const auto ordered = mean(law.value(), probabilityPolicy(), ample);
  VSS_CHECK(ordered.hasValue());
  if (ordered) {
    VSS_CHECK(ordered.value().size() == coordinates.size());
    for (Index i = 0U; i < coordinates.size(); ++i) {
      VSS_CHECK(ordered.value().at(i) == coordinates.at(i));
    }
  }
  const auto smallMean =
      mean(law.value(), probabilityPolicy(), {3U, 4096U, 1000U});
  const auto smallCov = probability::covariance(
      law.value(), probabilityPolicy(), {15U, 4096U, 1000U});
  VSS_CHECK(!smallMean &&
            smallMean.status().code() == ErrorCode::ResourceLimit);
  VSS_CHECK(!smallCov && smallCov.status().code() == ErrorCode::ResourceLimit);
  const auto byteMean =
      mean(law.value(), probabilityPolicy(), {4U, 31U, 1000U});
  const auto byteCov = probability::covariance(law.value(), probabilityPolicy(),
                                               {16U, 127U, 1000U});
  VSS_CHECK(!byteMean && byteMean.status().code() == ErrorCode::ResourceLimit);
  VSS_CHECK(!byteCov && byteCov.status().code() == ErrorCode::ResourceLimit);
}

// Exercise known eigensystems without using the library eigensolver as oracle.
void multivariateStudentScaleGrid() {
  constexpr Limits limits{128U, 4096U, 1000U};
  constexpr Scalar tolerance = 3.0e-9;
  for (const Index dimension : {1U, 2U, 4U}) {
    for (const bool rotated : {false, true}) {
      if (dimension == 1U && rotated) {
        continue;
      }
      for (const bool singular : {false, true}) {
        const Index rank = singular ? dimension - 1U : dimension;
        Matrix scale(dimension, dimension, 0.0);
        Matrix basis(dimension, dimension, 0.0);
        for (Index i = 0U; i < dimension; ++i) {
          basis.at(i, i) = 1.0;
        }
        if (rotated) {
          constexpr Scalar halfRoot = std::numbers::sqrt2 / 2.0;
          basis.at(0U, 0U) = halfRoot;
          basis.at(1U, 0U) = halfRoot;
          basis.at(0U, 1U) = -halfRoot;
          basis.at(1U, 1U) = halfRoot;
        }
        Scalar logDet = 0.0;
        for (Index k = 0U; k < rank; ++k) {
          const auto eigenvalue = static_cast<Scalar>(k + 1U);
          logDet += std::log(eigenvalue);
          for (Index i = 0U; i < dimension; ++i) {
            for (Index j = 0U; j < dimension; ++j) {
              scale.at(i, j) += eigenvalue * basis.at(i, k) * basis.at(j, k);
            }
          }
        }
        Vector location(dimension, 0.0);
        for (Index i = 0U; i < dimension; ++i) {
          location.at(i) = static_cast<Scalar>(i) - 2.0;
        }
        for (const Scalar nu : {1.0, 2.0, 3.0, 4.0, 30.0}) {
          const auto law = multivariateStudentT(location.view(), scale.view(),
                                                nu, solvePolicy(), limits);
          VSS_CHECK(law.hasValue());
          if (!law) {
            continue;
          }
          VSS_CHECK(law.value().supportRank() == rank);
          for (const Scalar radius : {0.0, 1.0, 4.0}) {
            Vector point(dimension, 0.0);
            Scalar q = 0.0;
            for (Index i = 0U; i < dimension; ++i) {
              point.at(i) = location.at(i);
              for (Index k = 0U; k < rank; ++k) {
                const Scalar coordinate = radius * static_cast<Scalar>(k + 1U);
                point.at(i) += basis.at(i, k) * coordinate;
                if (i == 0U) {
                  q += coordinate * coordinate / static_cast<Scalar>(k + 1U);
                }
              }
            }
            const auto actual =
                logLikelihood(law.value(), point.view(), probabilityPolicy());
            VSS_CHECK(actual.hasValue());
            const auto r = static_cast<Scalar>(rank);
            const Scalar expected =
                rank == 0U
                    ? 0.0
                    : std::lgamma((nu + r) / 2.0) - std::lgamma(nu / 2.0) -
                          0.5 * (r * std::log(nu * std::numbers::pi) + logDet) -
                          0.5 * (nu + r) * std::log1p(q / nu);
            if (actual) {
              VSS_CHECK(std::abs(actual.value() - expected) < tolerance);
            }
          }
          if (singular) {
            Vector outside(dimension, 0.0);
            for (Index i = 0U; i < dimension; ++i) {
              outside.at(i) = location.at(i) + basis.at(i, rank);
            }
            const auto actual =
                logLikelihood(law.value(), outside.view(), probabilityPolicy());
            VSS_CHECK(actual.hasValue());
            if (actual) {
              VSS_CHECK(actual.value() ==
                        -std::numeric_limits<Scalar>::infinity());
            }
          }
          const auto meanResult =
              mean(law.value(), probabilityPolicy(), limits);
          const auto covarianceResult =
              probability::covariance(law.value(), probabilityPolicy(), limits);
          if (rank == 0U || nu > 1.0) {
            VSS_CHECK(meanResult.hasValue());
            if (meanResult) {
              for (Index i = 0U; i < dimension; ++i) {
                VSS_CHECK(meanResult.value().at(i) == location.at(i));
              }
            }
          } else {
            VSS_CHECK(!meanResult &&
                      meanResult.status().code() == ErrorCode::InvalidDomain);
          }
          if (rank == 0U || nu > 2.0) {
            VSS_CHECK(covarianceResult.hasValue());
            if (covarianceResult) {
              const Scalar factor = rank == 0U ? 0.0 : nu / (nu - 2.0);
              for (Index i = 0U; i < dimension; ++i) {
                for (Index j = 0U; j < dimension; ++j) {
                  VSS_CHECK(std::abs(covarianceResult.value().at(i, j) -
                                     factor * scale.at(i, j)) < tolerance);
                }
              }
            }
          } else {
            VSS_CHECK(!covarianceResult && covarianceResult.status().code() ==
                                               ErrorCode::InvalidDomain);
          }
        }
      }
    }
  }
}

void gaussianConditioningAndReplay() {
  const std::array<Scalar, 2> locationValues{0.0, 0.0};
  const auto location = ConstVectorView::create(locationValues, 2U);
  Matrix scale(2U, 2U, 0.0);
  scale.at(0U, 0U) = 4.0;
  scale.at(0U, 1U) = 2.0;
  scale.at(1U, 0U) = 2.0;
  scale.at(1U, 1U) = 4.0;
  auto law = multivariateNormal(location.value(), scale.view(), solvePolicy(),
                                {128U, 4096U, 10000U});
  VSS_CHECK(law.hasValue());
  if (law) {
    const std::array<Index, 1> keep{0U};
    const std::array<Index, 1> observed{1U};
    const std::array<Scalar, 1> observedValues{2.0};
    const auto values = ConstVectorView::create(observedValues, 1U);
    auto conditional =
        conditionalGaussian(law.value(), keep, observed, values.value(),
                            solvePolicy(), {128U, 4096U, 10000U});
    VSS_CHECK(conditional.hasValue());
    if (conditional) {
      VSS_CHECK(std::abs(conditional.value().location().at(0U) - 1.0) <
                1.0e-12);
      VSS_CHECK(std::abs(conditional.value().scale().at(0U, 0U) - 3.0) <
                1.0e-12);
    }
    Rng first(9876U);
    Rng replay(9876U);
    auto a = multivariateNormalSample(law.value(), first, probabilityPolicy(),
                                      {32U, 1024U, 1000U});
    auto b = multivariateNormalSample(law.value(), replay, probabilityPolicy(),
                                      {32U, 1024U, 1000U});
    VSS_CHECK(a.hasValue() && b.hasValue());
    const Extent expectedDimension = law.value().dimension();
    VSS_CHECK(a.value().size() == expectedDimension);
    VSS_CHECK(b.value().size() == expectedDimension);
    for (Index i = 0U; i < expectedDimension; ++i) {
      VSS_CHECK(a.value().at(i) == b.value().at(i));
      VSS_CHECK(std::isfinite(a.value().at(i)));
      VSS_CHECK(std::isfinite(b.value().at(i)));
    }
  }
}

void singularSupportIsPreserved() {
  const std::array<Scalar, 2> center{0.0, 0.0};
  const auto location = ConstVectorView::create(center, 2U);
  Matrix scale(2U, 2U, 1.0);
  auto law = multivariateNormal(location.value(), scale.view(), solvePolicy(),
                                {128U, 4096U, 10000U});
  VSS_CHECK(law.hasValue());
  if (law) {
    const std::array<Scalar, 2> onSupport{1.0, 1.0};
    const std::array<Scalar, 2> offSupport{1.0, 2.0};
    const auto onView = ConstVectorView::create(onSupport, 2U);
    const auto offView = ConstVectorView::create(offSupport, 2U);
    VSS_CHECK(std::isfinite(
        logLikelihood(law.value(), onView.value(), probabilityPolicy())
            .value()));
    VSS_CHECK(logLikelihood(law.value(), offView.value(), probabilityPolicy())
                  .value() == -std::numeric_limits<Scalar>::infinity());
  }
}

void normalSamplingUsesOneWordPerRetainedCoordinate() {
  const std::array<Scalar, 1> center{3.0};
  const auto location = ConstVectorView::create(center, 1U);
  Matrix scale(1U, 1U, 4.0);
  const auto law = multivariateNormal(location.value(), scale.view(),
                                      solvePolicy(), {32U, 1024U, 1000U});
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  Rng actual(444U);
  Rng expected(444U);
  const auto draw = multivariateNormalSample(
      law.value(), actual, probabilityPolicy(), {32U, 1024U, 1000U});
  VSS_CHECK(draw.hasValue());
  (void)expected.next();
  VSS_CHECK(actual.next() == expected.next());
}

void jointMomentsAndRankPolicy() {
  const std::array<Scalar, 2> center{1.0, -2.0};
  const auto location = ConstVectorView::create(center, 2U);
  Matrix scale(2U, 2U, 0.0);
  scale.at(0U, 0U) = 2.0;
  scale.at(0U, 1U) = 0.5;
  scale.at(1U, 0U) = 0.5;
  scale.at(1U, 1U) = 4.0;
  const auto student = multivariateStudentT(location.value(), scale.view(), 3.0,
                                            solvePolicy(), {64U, 2048U, 1000U});
  VSS_CHECK(student.hasValue());
  if (student) {
    const auto studentMean =
        mean(student.value(), probabilityPolicy(), {16U, 512U, 1000U});
    const auto studentCovariance = probability::covariance(
        student.value(), probabilityPolicy(), {32U, 1024U, 1000U});
    VSS_CHECK(studentMean.hasValue() && studentCovariance.hasValue());
    if (studentMean && studentCovariance) {
      VSS_CHECK(studentMean.value().at(0U) == 1.0);
      VSS_CHECK(studentMean.value().at(1U) == -2.0);
      VSS_CHECK(std::abs(studentCovariance.value().at(0U, 0U) - 6.0) < 1.0e-12);
      VSS_CHECK(std::abs(studentCovariance.value().at(0U, 1U) - 1.5) < 1.0e-12);
      VSS_CHECK(std::abs(studentCovariance.value().at(1U, 0U) - 1.5) < 1.0e-12);
      VSS_CHECK(std::abs(studentCovariance.value().at(1U, 1U) - 12.0) <
                1.0e-12);
    }
  }

  const std::array<Scalar, 3> singularCenter{0.0, 0.0, 0.0};
  const auto singularLocation = ConstVectorView::create(singularCenter, 3U);
  Matrix singular(3U, 3U, 0.0);
  singular.at(0U, 0U) = 1.0;
  singular.at(0U, 1U) = 1.0;
  singular.at(1U, 0U) = 1.0;
  singular.at(1U, 1U) = 1.0;
  singular.at(2U, 2U) = 1.0;
  const auto rankOne =
      multivariateNormal(singularLocation.value(), singular.view(),
                         solvePolicy(), {64U, 2048U, 1000U});
  VSS_CHECK(rankOne.hasValue());
  if (rankOne) {
    const std::array<Index, 1> keep{2U};
    const std::array<Index, 2> observed{0U, 1U};
    const std::array<Scalar, 2> observedValue{0.0, 0.0};
    const auto values = ConstVectorView::create(observedValue, 2U);
    const auto strict = conditionalGaussian(
        rankOne.value(), keep, observed, values.value(),
        solvePolicy(RankPolicy::reject), {64U, 2048U, 1000U});
    VSS_CHECK(strict.status().code() == ErrorCode::RankDeficient);
  }
}

void studentTMomentExistenceAndZeroRank() {
  const std::array<Scalar, 2> center{1.0, -2.0};
  const auto location = ConstVectorView::create(center, 2U);
  Matrix positiveRankScale(2U, 2U, 0.0);
  positiveRankScale.at(0U, 0U) = 2.0;
  positiveRankScale.at(0U, 1U) = 0.5;
  positiveRankScale.at(1U, 0U) = 0.5;
  positiveRankScale.at(1U, 1U) = 4.0;

  const auto infiniteMean =
      multivariateStudentT(location.value(), positiveRankScale.view(), 1.0,
                           solvePolicy(), {64U, 2048U, 1000U});
  VSS_CHECK(infiniteMean.hasValue());
  if (infiniteMean) {
    const auto result =
        mean(infiniteMean.value(), probabilityPolicy(), {16U, 512U, 1000U});
    VSS_CHECK(!result.hasValue());
    VSS_CHECK(result.status().code() == ErrorCode::InvalidDomain);
  }

  const auto infiniteCovariance =
      multivariateStudentT(location.value(), positiveRankScale.view(), 2.0,
                           solvePolicy(), {64U, 2048U, 1000U});
  VSS_CHECK(infiniteCovariance.hasValue());
  if (infiniteCovariance) {
    const auto result = probability::covariance(
        infiniteCovariance.value(), probabilityPolicy(), {32U, 1024U, 1000U});
    VSS_CHECK(!result.hasValue());
    VSS_CHECK(result.status().code() == ErrorCode::InvalidDomain);
  }

  Matrix zeroScale(2U, 2U, 0.0);
  const auto deterministic =
      multivariateStudentT(location.value(), zeroScale.view(), 1.0,
                           solvePolicy(), {64U, 2048U, 1000U});
  VSS_CHECK(deterministic.hasValue());
  if (deterministic) {
    VSS_CHECK(deterministic.value().supportRank() == 0U);
    const auto deterministicMean =
        mean(deterministic.value(), probabilityPolicy(), {16U, 512U, 1000U});
    VSS_CHECK(deterministicMean.hasValue());
    if (deterministicMean) {
      VSS_CHECK(deterministicMean.value().at(0U) == 1.0);
      VSS_CHECK(deterministicMean.value().at(1U) == -2.0);
    }
    const auto deterministicCovariance = probability::covariance(
        deterministic.value(), probabilityPolicy(), {32U, 1024U, 1000U});
    VSS_CHECK(deterministicCovariance.hasValue());
    if (deterministicCovariance) {
      VSS_CHECK(deterministicCovariance.value().rows() == 2U);
      VSS_CHECK(deterministicCovariance.value().columns() == 2U);
      for (Index row = 0U; row < 2U; ++row) {
        for (Index column = 0U; column < 2U; ++column) {
          VSS_CHECK(deterministicCovariance.value().at(row, column) == 0.0);
        }
      }
    }
    const auto elementLimitedCovariance = probability::covariance(
        deterministic.value(), probabilityPolicy(), {3U, 1024U, 1000U});
    VSS_CHECK(!elementLimitedCovariance.hasValue());
    VSS_CHECK(elementLimitedCovariance.status().code() ==
              ErrorCode::ResourceLimit);

    const auto byteLimitedCovariance = probability::covariance(
        deterministic.value(), probabilityPolicy(), {4U, 31U, 1000U});
    VSS_CHECK(!byteLimitedCovariance.hasValue());
    VSS_CHECK(byteLimitedCovariance.status().code() ==
              ErrorCode::ResourceLimit);
  }
}

void singularConditioningAndEmptyMarginal() {
  const std::array<Scalar, 2> center{0.0, 0.0};
  const auto location = ConstVectorView::create(center, 2U);
  Matrix scale(2U, 2U, 1.0);
  const auto law = multivariateNormal(location.value(), scale.view(),
                                      solvePolicy(), {64U, 2048U, 1000U});
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  const std::array<Index, 1> keepFirst{0U};
  const std::array<Index, 1> observeSecond{1U};
  const std::array<Scalar, 1> observedValue{1.0};
  const auto valueView = ConstVectorView::create(observedValue, 1U);
  const auto conditional = conditionalGaussian(
      law.value(), keepFirst, observeSecond, valueView.value(), solvePolicy(),
      {64U, 2048U, 1000U});
  VSS_CHECK(conditional.hasValue());
  if (conditional) {
    VSS_CHECK(std::abs(conditional.value().location().at(0U) - 1.0) < 1.0e-12);
    VSS_CHECK(std::abs(conditional.value().scale().at(0U, 0U)) < 1.0e-12);
  }

  const std::array<Index, 2> observeBoth{0U, 1U};
  const std::array<Scalar, 2> incompatible{0.0, 1.0};
  const auto incompatibleView = ConstVectorView::create(incompatible, 2U);
  const std::array<Index, 0> keepNone{};
  const auto rejected = conditionalGaussian(law.value(), keepNone, observeBoth,
                                            incompatibleView.value(),
                                            solvePolicy(), {64U, 2048U, 1000U});
  VSS_CHECK(rejected.status().code() == ErrorCode::InvalidDomain);

  const std::array<Index, 0> observeNone{};
  const std::array<Scalar, 0> noValues{};
  const auto emptyView = ConstVectorView::create(noValues, 0U);
  const auto marginal = conditionalGaussian(law.value(), keepFirst, observeNone,
                                            emptyView.value(), solvePolicy(),
                                            {64U, 2048U, 1000U});
  VSS_CHECK(marginal.hasValue());
  if (marginal) {
    VSS_CHECK(marginal.value().dimension() == 1U);
    VSS_CHECK(marginal.value().scale().at(0U, 0U) == 1.0);
  }
}

void singularConditionalGaussianIsInvariantToObservedBasis() {
  const std::array<Scalar, 3> center{0.0, 0.0, 0.0};
  const auto location = ConstVectorView::create(center, 3U);
  Matrix covariance(3U, 3U, 0.0);
  covariance.at(0U, 0U) = 1.0;
  covariance.at(0U, 1U) = 2.0;
  covariance.at(0U, 2U) = 3.0;
  covariance.at(1U, 0U) = 2.0;
  covariance.at(1U, 1U) = 4.0;
  covariance.at(1U, 2U) = 6.0;
  covariance.at(2U, 0U) = 3.0;
  covariance.at(2U, 1U) = 6.0;
  covariance.at(2U, 2U) = 10.0;
  const auto law = multivariateNormal(location.value(), covariance.view(),
                                      solvePolicy(), {64U, 2048U, 1000U});
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  VSS_CHECK(law.value().supportRank() == 2U);

  const std::array<Index, 1> keepZ{2U};
  const std::array<Index, 2> observeXY{0U, 1U};
  const std::array<Scalar, 2> onSupport{1.0, 2.0};
  const auto onSupportView = ConstVectorView::create(onSupport, 2U);
  const auto conditional =
      conditionalGaussian(law.value(), keepZ, observeXY, onSupportView.value(),
                          solvePolicy(), {64U, 2048U, 1000U});
  VSS_CHECK(conditional.hasValue());
  if (conditional) {
    VSS_CHECK(conditional.value().dimension() == 1U);
    VSS_CHECK(conditional.value().supportRank() == 1U);
    VSS_CHECK(std::abs(conditional.value().location().at(0U) - 3.0) < 1.0e-12);
    VSS_CHECK(std::abs(conditional.value().scale().at(0U, 0U) - 1.0) < 1.0e-12);
  }

  const std::array<Scalar, 2> offSupport{1.0, 3.0};
  const auto offSupportView = ConstVectorView::create(offSupport, 2U);
  VSS_CHECK(conditionalGaussian(law.value(), keepZ, observeXY,
                                offSupportView.value(), solvePolicy(),
                                {64U, 2048U, 1000U})
                .status()
                .code() == ErrorCode::InvalidDomain);

  const Scalar inverseRootTwo = 1.0 / std::numbers::sqrt2_v<Scalar>;
  Matrix rotatedCovariance(3U, 3U, 0.0);
  rotatedCovariance.at(0U, 0U) = 4.5;
  rotatedCovariance.at(0U, 1U) = 1.5;
  rotatedCovariance.at(0U, 2U) = 9.0 * inverseRootTwo;
  rotatedCovariance.at(1U, 0U) = 1.5;
  rotatedCovariance.at(1U, 1U) = 0.5;
  rotatedCovariance.at(1U, 2U) = 3.0 * inverseRootTwo;
  rotatedCovariance.at(2U, 0U) = 9.0 * inverseRootTwo;
  rotatedCovariance.at(2U, 1U) = 3.0 * inverseRootTwo;
  rotatedCovariance.at(2U, 2U) = 10.0;
  const auto rotatedLaw =
      multivariateNormal(location.value(), rotatedCovariance.view(),
                         solvePolicy(), {64U, 2048U, 1000U});
  VSS_CHECK(rotatedLaw.hasValue());
  if (!rotatedLaw) {
    return;
  }
  VSS_CHECK(rotatedLaw.value().supportRank() == 2U);
  const std::array<Scalar, 2> rotatedOnSupport{3.0 * inverseRootTwo,
                                               inverseRootTwo};
  const auto rotatedOnView = ConstVectorView::create(rotatedOnSupport, 2U);
  const auto rotatedConditional = conditionalGaussian(
      rotatedLaw.value(), keepZ, observeXY, rotatedOnView.value(),
      solvePolicy(), {64U, 2048U, 1000U});
  VSS_CHECK(rotatedConditional.hasValue());
  if (rotatedConditional) {
    VSS_CHECK(rotatedConditional.value().supportRank() == 1U);
    VSS_CHECK(std::abs(rotatedConditional.value().location().at(0U) - 3.0) <
              1.0e-12);
    VSS_CHECK(std::abs(rotatedConditional.value().scale().at(0U, 0U) - 1.0) <
              1.0e-12);
  }
  const std::array<Scalar, 2> rotatedOffSupport{4.0 * inverseRootTwo,
                                                2.0 * inverseRootTwo};
  const auto rotatedOffView = ConstVectorView::create(rotatedOffSupport, 2U);
  VSS_CHECK(conditionalGaussian(rotatedLaw.value(), keepZ, observeXY,
                                rotatedOffView.value(), solvePolicy(),
                                {64U, 2048U, 1000U})
                .status()
                .code() == ErrorCode::InvalidDomain);
}

void conditionalMomentContract() {
  const std::array<Scalar, 2> center{0.0, 0.0};
  const auto location = ConstVectorView::create(center, 2U);
  Matrix covarianceMatrix(2U, 2U, 1.0);
  covarianceMatrix.at(0U, 1U) = 0.5;
  covarianceMatrix.at(1U, 0U) = 0.5;
  constexpr Limits limits{
      .elements = 32U, .bytes = 1024U, .evaluations = 1000U};
  const auto law = multivariateNormal(location.value(), covarianceMatrix.view(),
                                      solvePolicy(), limits);
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  const std::array<Index, 1> keep{0U};
  const std::array<Index, 1> observed{1U};
  const std::array<Scalar, 1> value{2.0};
  const auto observation = ConstVectorView::create(value, 1U);
  const auto conditional = conditionalGaussian(
      law.value(), keep, observed, observation.value(), solvePolicy(), limits);
  VSS_CHECK(conditional.hasValue());
  if (!conditional) {
    return;
  }
  const auto m = mean(conditional.value(), probabilityPolicy(), limits);
  const auto c =
      probability::covariance(conditional.value(), probabilityPolicy(), limits);
  VSS_CHECK(m.hasValue() && c.hasValue());
  if (m && c) {
    VSS_CHECK(m.value().size() == 1U);
    VSS_CHECK(c.value().rows() == 1U && c.value().columns() == 1U);
    VSS_CHECK(std::abs(m.value().at(0U) - 1.0) < 1.0e-12);
    VSS_CHECK(std::abs(c.value().at(0U, 0U) - 0.75) < 1.0e-12);
  }
}

} // namespace

int main() {
  conditionalMomentContract();
  likelihoodAtGaussianCenter();
  acceptedMultivariateNormalFactoryFixtures();
  multivariateNormalScaleGrid();
  jointNormalMomentAnchor();
  gaussianMomentReductionAndSingularAnchor();
  jointMomentOutputLimitsAndOrder();
  acceptedMultivariateStudentTFactoryFixtures();
  multivariateStudentScaleGrid();
  gaussianConditioningAndReplay();
  singularSupportIsPreserved();
  normalSamplingUsesOneWordPerRetainedCoordinate();
  jointMomentsAndRankPolicy();
  studentTMomentExistenceAndZeroRank();
  singularConditioningAndEmptyMarginal();
  singularConditionalGaussianIsInvariantToObservedBasis();
}

// VSS-MATH-TRACEABILITY: C060 CASE-C060.normal.factor
// VSS-MATH-TRACEABILITY: C061 CASE-C061.conditional-gaussian
// VSS-MATH-TRACEABILITY: C061 CASE-C061.multivariate-sample-replay
// VSS-MATH-TRACEABILITY: C059 CASE-C059.singular-conditional-correlated
// VSS-MATH-TRACEABILITY: C059 CASE-C059.multivariate-normal.factory
// VSS-MATH-TRACEABILITY: C059 CASE-C059.multivariate-normal.factory.endpoint
// VSS-MATH-TRACEABILITY: C059 CASE-C059.multivariate-normal.factory.invalid
// clang-format off
// VSS-MATH-TRACEABILITY: C059 CASE-C059.moments.joint-mean.multivariate-student-t
// VSS-MATH-TRACEABILITY: C059 CASE-C059.moments.joint-covariance.multivariate-student-t
// VSS-MATH-TRACEABILITY: C059 CASE-C059.moments.joint-mean.multivariate-student-t-zero-rank
// VSS-MATH-TRACEABILITY: C059 CASE-C059.moments.joint-covariance.multivariate-student-t-zero-rank
// VSS-MATH-TRACEABILITY: C059 CASE-C059.moments.joint-mean.multivariate-student-t-threshold
// VSS-MATH-TRACEABILITY: C059 CASE-C059.moments.joint-covariance.multivariate-student-t-threshold
// VSS-MATH-TRACEABILITY: C059 CASE-C059.multivariate-student-t.factory
// VSS-MATH-TRACEABILITY: C059 CASE-C059.multivariate-student-t.factory.endpoint
// VSS-MATH-TRACEABILITY: C059 CASE-C059.multivariate-student-t.factory.invalid
// clang-format on
