#include "Test.hpp"

#include <cmath>
#include <cstddef>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <numbers>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/linear/RankAware.hpp>
#include <vss/math/linear/SolvePolicy.hpp>

namespace {

using namespace vss::math;

Matrix matrix(std::initializer_list<std::initializer_list<Scalar>> rows) {
  const Index rowCount = rows.size();
  const Index columnCount = rowCount == 0U ? 0U : rows.begin()->size();
  Matrix result(rowCount, columnCount, 0.0);
  Index rowIndex = 0U;
  for (const auto& row : rows) {
    VSS_CHECK(row.size() == columnCount);
    Index columnIndex = 0U;
    for (const Scalar value : row) {
      result.at(rowIndex, columnIndex++) = value;
    }
    ++rowIndex;
  }
  return result;
}

SolvePolicy policy() {
  SolvePolicy result{};
  result.iteration.max_iterations = 256U;
  result.rank_abs = 0.0;
  result.rank_rel = 1.0e-12;
  result.rank = RankPolicy::reject;
  return result;
}

Limits generousLimits() {
  return {.elements = 1'000'000U,
          .bytes = std::size_t{64} * 1024U * 1024U,
          .evaluations = 0U};
}

template <class T> void checkFailure(const T& result, ErrorCode expected) {
  if (result.hasValue()) {
    std::cerr << "expected failure code " << static_cast<int>(expected)
              << " but received success\n";
  }
  VSS_CHECK(!result.hasValue());
  VSS_CHECK(result.status().code() == expected);
}

void checkNear(Scalar actual, Scalar expected, Scalar tolerance = 1.0e-9) {
  if (std::abs(actual - expected) > tolerance) {
    std::cerr << "actual=" << actual << " expected=" << expected
              << " tolerance=" << tolerance << '\n';
    VSS_CHECK(false);
  }
}

void exactAffineGraphIsInvariantUnderJointOrthogonalRotation() {
  // The first predictor is the constant feature. The second feature and
  // response are rotated together by an exact 90-degree orthogonal map.
  const Matrix design =
      matrix({{1.0, -2.0}, {1.0, -1.0}, {1.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}});
  const Matrix observations = matrix({{-3.0}, {-1.0}, {1.0}, {3.0}, {5.0}});
  const auto ordinary = linear::totalLeastSquares(
      design.view(), observations.view(), policy(), generousLimits());
  VSS_CHECK(ordinary.hasValue());
  const auto& fit = ordinary.value();
  VSS_CHECK(fit.parameters.rows() == 2U && fit.parameters.columns() == 1U);
  checkNear(fit.parameters.at(0U, 0U), 1.0);
  checkNear(fit.parameters.at(1U, 0U), 2.0);
  VSS_CHECK(fit.rank == 2U);
  VSS_CHECK(fit.identified_basis.has_value());
  const Matrix identifiedBasis = fit.identified_basis.value_or(Matrix());
  VSS_CHECK(identifiedBasis.rows() == 2U);
  VSS_CHECK(identifiedBasis.columns() == 2U);
  VSS_CHECK(!fit.covariance.has_value());

  Matrix rotatedDesign(5U, 2U, 0.0);
  Matrix rotatedObservations(5U, 1U, 0.0);
  for (Index row = 0U; row < 5U; ++row) {
    rotatedDesign.at(row, 0U) = 1.0;
    rotatedDesign.at(row, 1U) = -observations.at(row, 0U);
    rotatedObservations.at(row, 0U) = design.at(row, 1U);
  }
  const auto rotated = linear::totalLeastSquares(rotatedDesign.view(),
                                                 rotatedObservations.view(),
                                                 policy(), generousLimits());
  VSS_CHECK(rotated.hasValue());
  // In rotated coordinates y'=-0.5-0.5*x'. Mapping that graph back gives
  // exactly y=1+2*x; the hand-derived transformed coefficients are checked.
  checkNear(rotated.value().parameters.at(0U, 0U), -0.5);
  checkNear(rotated.value().parameters.at(1U, 0U), -0.5);
  const Scalar mappedSlope = -1.0 / rotated.value().parameters.at(1U, 0U);
  const Scalar mappedIntercept = rotated.value().parameters.at(0U, 0U) /
                                 rotated.value().parameters.at(1U, 0U);
  checkNear(mappedSlope, 2.0);
  checkNear(mappedIntercept, 1.0);
}

void wideAugmentedMatrixUsesCompletedRightSingularBasis() {
  const auto result =
      linear::totalLeastSquares(matrix({{1.0}}).view(), matrix({{2.0}}).view(),
                                policy(), generousLimits());
  VSS_CHECK(result.hasValue());
  checkNear(result.value().parameters.at(0U, 0U), 2.0);
  VSS_CHECK(result.value().rank == 1U);
}

void multipleResponsesUseOneJointSmallestSubspace() {
  const Matrix design =
      matrix({{1.0, -2.0}, {1.0, -1.0}, {1.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}});
  const Matrix observations =
      matrix({{-3.0, -7.0}, {-1.0, -4.0}, {1.0, -1.0}, {3.0, 2.0}, {5.0, 5.0}});
  const auto result = linear::totalLeastSquares(
      design.view(), observations.view(), policy(), generousLimits());
  VSS_CHECK(result.hasValue());
  VSS_CHECK(result.value().parameters.rows() == 2U &&
            result.value().parameters.columns() == 2U);
  checkNear(result.value().parameters.at(0U, 0U), 1.0);
  checkNear(result.value().parameters.at(1U, 0U), 2.0);
  checkNear(result.value().parameters.at(0U, 1U), -1.0);
  checkNear(result.value().parameters.at(1U, 1U), 3.0);
  checkNear(result.value().residual_norms.at(0U), 0.0);
  checkNear(result.value().residual_norms.at(1U), 0.0);
}

void noisyTwoCoordinateTlsMatchesIndependentScatterEigenvector() {
  // Z^T Z=[[2,3],[3,5]]. Its smaller eigenvector gives the exact TLS slope
  // (1+sqrt(5))/2; the expected value is independent of the product SVD.
  const Scalar expected = std::numbers::phi;
  const auto result = linear::totalLeastSquares(matrix({{-1.0}, {1.0}}).view(),
                                                matrix({{-1.0}, {2.0}}).view(),
                                                policy(), generousLimits());
  VSS_CHECK(result.hasValue());
  checkNear(result.value().parameters.at(0U, 0U), expected);

  // Scaling one coordinate changes the isotropic metric, so classical TLS is
  // not invariant to this operation and must not imply that it is.
  const auto scaled = linear::totalLeastSquares(matrix({{-1.0}, {1.0}}).view(),
                                                matrix({{-2.0}, {4.0}}).view(),
                                                policy(), generousLimits());
  VSS_CHECK(scaled.hasValue());
  VSS_CHECK(std::abs((scaled.value().parameters.at(0U, 0U) / 2.0) - expected) >
            1.0e-2);
}

void verticalGraphAndUnidentifiedPredictorsAreRejected() {
  const auto vertical = linear::totalLeastSquares(
      matrix({{0.0}, {0.0}, {0.0}}).view(),
      matrix({{-1.0}, {0.0}, {1.0}}).view(), policy(), generousLimits());
  checkFailure(vertical, ErrorCode::RankDeficient);

  const auto unidentified = linear::totalLeastSquares(
      matrix({{1.0, 0.0}, {2.0, 0.0}, {3.0, 0.0}}).view(),
      matrix({{1.0}, {2.0}, {3.0}}).view(), policy(), generousLimits());
  checkFailure(unidentified, ErrorCode::RankDeficient);
}

void unseparatedBoundaryAndSingularResponseGraphAreRejected() {
  // Equal singular values make the one-dimensional smallest subspace
  // nonunique at the selected/discarded boundary.
  const auto repeated = linear::totalLeastSquares(matrix({{1.0}, {0.0}}).view(),
                                                  matrix({{0.0}, {1.0}}).view(),
                                                  policy(), generousLimits());
  checkFailure(repeated, ErrorCode::RankDeficient);

  // The smallest right singular vector is the predictor coordinate, so its
  // response block is singular and cannot define a finite graph slope.
  const auto singularGraph = linear::totalLeastSquares(
      matrix({{0.1}, {-0.1}, {0.0}, {0.0}}).view(),
      matrix({{0.0}, {0.0}, {1.0}, {-1.0}}).view(), policy(), generousLimits());
  checkFailure(singularGraph, ErrorCode::RankDeficient);
}

void shapeFiniteAndResourceFailuresAreAtomic() {
  checkFailure(linear::totalLeastSquares(matrix({{1.0}, {2.0}}).view(),
                                         matrix({{1.0}}).view(), policy(),
                                         generousLimits()),
               ErrorCode::DimensionMismatch);

  Matrix nonfinite = matrix({{1.0}, {2.0}});
  nonfinite.at(1U, 0U) = std::numeric_limits<Scalar>::infinity();
  checkFailure(linear::totalLeastSquares(nonfinite.view(),
                                         matrix({{1.0}, {2.0}}).view(),
                                         policy(), generousLimits()),
               ErrorCode::NonFiniteInput);

  const Limits noStorage{.elements = 0U, .bytes = 0U, .evaluations = 0U};
  checkFailure(linear::totalLeastSquares(matrix({{1.0}, {2.0}}).view(),
                                         matrix({{1.0}, {2.0}}).view(),
                                         policy(), noStorage),
               ErrorCode::ResourceLimit);
}

} // namespace

int main() try {
  exactAffineGraphIsInvariantUnderJointOrthogonalRotation();
  wideAugmentedMatrixUsesCompletedRightSingularBasis();
  multipleResponsesUseOneJointSmallestSubspace();
  noisyTwoCoordinateTlsMatchesIndependentScatterEigenvector();
  verticalGraphAndUnidentifiedPredictorsAreRejected();
  unseparatedBoundaryAndSingularResponseGraphAreRejected();
  shapeFiniteAndResourceFailuresAreAtomic();
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
