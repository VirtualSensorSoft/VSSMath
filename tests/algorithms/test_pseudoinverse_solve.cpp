#include "Test.hpp"

#include <cmath>
#include <initializer_list>
#include <limits>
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
  result.iteration.max_iterations = 128U;
  result.rank_rel = 1.0e-12;
  result.rank = RankPolicy::minimum_norm;
  return result;
}

Limits generousLimits() {
  return {.elements = 1'000'000U,
          .bytes = std::size_t{64} * 1024U * 1024U,
          .evaluations = 0U};
}

template <class T> void checkFailure(const T& result, ErrorCode expected) {
  VSS_CHECK(!result.hasValue());
  VSS_CHECK(result.status().code() == expected);
}

void cutoffSolveMatchesTheAcceptedMultiRightHandSideAction() {
  Matrix design(3U, 4U, 0.0);
  design.at(0U, 0U) = 4.0;
  design.at(1U, 1U) = 1.0;
  design.at(2U, 2U) = 0.5;
  Matrix observations(3U, 2U, 0.0);
  observations.at(0U, 0U) = 8.0;
  observations.at(1U, 0U) = 3.0;
  observations.at(2U, 0U) = 4.0;
  observations.at(0U, 1U) = -4.0;
  observations.at(2U, 1U) = 2.0;
  auto settings = policy();
  settings.rank_abs = 0.0;
  settings.rank_rel = 0.25;

  const auto result = linear::pseudoinverseSolve(
      design.view(), observations.view(), settings, generousLimits());
  VSS_CHECK(result.hasValue());
  if (!result) {
    return;
  }
  const auto& estimate = result.value();
  VSS_CHECK(estimate.rank == 1U && estimate.rank_cutoff == 1.0);
  VSS_CHECK(estimate.parameters.rows() == 4U &&
            estimate.parameters.columns() == 2U);
  VSS_CHECK(std::abs(estimate.parameters.at(0U, 0U) - 2.0) < 1.0e-12);
  VSS_CHECK(std::abs(estimate.parameters.at(0U, 1U) + 1.0) < 1.0e-12);
  for (Index row = 1U; row < 4U; ++row) {
    VSS_CHECK(estimate.parameters.at(row, 0U) == 0.0);
    VSS_CHECK(estimate.parameters.at(row, 1U) == 0.0);
  }
  VSS_CHECK(std::abs(estimate.residual_norms.at(0U) - 5.0) < 1.0e-12);
  VSS_CHECK(std::abs(estimate.residual_norms.at(1U) - 2.0) < 1.0e-12);
  VSS_CHECK(estimate.identified_basis.has_value());
  VSS_CHECK(estimate.identified_basis->rows() == 4U &&
            estimate.identified_basis->columns() == 1U);
  VSS_CHECK(!estimate.covariance.has_value());
} // LSQ-09: multi-RHS cutoff, discarded coefficients, and original residuals.

void invalidShapesAndNonFiniteInputsUseSolveErrors() {
  const Matrix design = matrix({{1.0, 0.0}, {0.0, 1.0}});
  const Matrix wrongRows = matrix({{1.0}});
  checkFailure(linear::pseudoinverseSolve(design.view(), wrongRows.view(),
                                          policy(), generousLimits()),
               ErrorCode::DimensionMismatch);

  Matrix nonFiniteDesign = design;
  nonFiniteDesign.at(0U, 0U) = std::numeric_limits<Scalar>::infinity();
  const Matrix observations = matrix({{1.0}, {2.0}});
  checkFailure(linear::pseudoinverseSolve(nonFiniteDesign.view(),
                                          observations.view(), policy(),
                                          generousLimits()),
               ErrorCode::NonFiniteInput);
}

void rankConvergenceToleranceAndResourceFailuresAreReported() {
  const Matrix rankDeficient = matrix({{1.0, 0.0}, {0.0, 0.0}});
  const Matrix rhs = matrix({{1.0}, {2.0}});
  auto strict = policy();
  strict.rank = RankPolicy::reject;
  checkFailure(linear::pseudoinverseSolve(rankDeficient.view(), rhs.view(),
                                          strict, generousLimits()),
               ErrorCode::RankDeficient);

  const Matrix nondiagonal = matrix({{2.0, 1.0}, {1.0, 3.0}});
  auto exhausted = policy();
  exhausted.iteration.max_iterations = 0U;
  checkFailure(linear::pseudoinverseSolve(nondiagonal.view(), rhs.view(),
                                          exhausted, generousLimits()),
               ErrorCode::NoConvergence);

  auto invalid = policy();
  invalid.rank_rel = 1.0;
  checkFailure(linear::pseudoinverseSolve(nondiagonal.view(), rhs.view(),
                                          invalid, generousLimits()),
               ErrorCode::InvalidTolerance);

  checkFailure(linear::pseudoinverseSolve(
                   nondiagonal.view(), rhs.view(), policy(),
                   Limits{.elements = 1U, .bytes = 1U, .evaluations = 0U}),
               ErrorCode::ResourceLimit);
}

} // namespace

int main() { // NOLINT(bugprone-exception-escape)
  cutoffSolveMatchesTheAcceptedMultiRightHandSideAction();
  invalidShapesAndNonFiniteInputsUseSolveErrors();
  rankConvergenceToleranceAndResourceFailuresAreReported();
  return 0;
}
