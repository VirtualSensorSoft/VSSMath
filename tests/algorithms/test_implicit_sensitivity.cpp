#include "Test.hpp"

#include <cstddef>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/linear/ImplicitSensitivity.hpp>
#include <vss/math/linear/SolvePolicy.hpp>

namespace {
using namespace vss::math;

Matrix matrix(std::initializer_list<std::initializer_list<Scalar>> rows) {
  const Index rowCount = rows.size();
  const Index columnCount = rowCount == 0U ? 0U : rows.begin()->size();
  Matrix result(rowCount, columnCount, 0.0);
  Index i = 0U;
  for (const auto& row : rows) {
    VSS_CHECK(row.size() == columnCount);
    Index j = 0U;
    for (const Scalar value : row) {
      result.at(i, j++) = value;
    }
    ++i;
  }
  return result;
}

SolvePolicy policy() {
  SolvePolicy result{};
  result.iteration.abs = 1.0e-12;
  result.iteration.rel = 1.0e-10;
  result.iteration.max_iterations = 256U;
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

void identifiableSolutionUsesAllRightHandSides() {
  const Matrix state = matrix({{2.0, 0.0}, {0.0, 4.0}});
  const Matrix data = matrix({{2.0}, {8.0}});
  const auto result = linear::implicitSensitivity(state.view(), data.view(),
                                                  policy(), generousLimits());
  VSS_CHECK(result.hasValue());
  VSS_CHECK(result.value().rows() == 2U && result.value().columns() == 1U);
  VSS_CHECK(result.value().at(0U, 0U) == -1.0);
  VSS_CHECK(result.value().at(1U, 0U) == -2.0);
  VSS_CHECK((state.at(0U, 0U) * result.value().at(0U, 0U)) +
                (state.at(0U, 1U) * result.value().at(1U, 0U)) +
                data.at(0U, 0U) ==
            0.0);
  VSS_CHECK((state.at(1U, 0U) * result.value().at(0U, 0U)) +
                (state.at(1U, 1U) * result.value().at(1U, 0U)) +
                data.at(1U, 0U) ==
            0.0);
}

void rankDeficiencyNeverPublishesMinimumNormDerivative() {
  auto permissive = policy();
  permissive.rank = RankPolicy::minimum_norm;
  checkFailure(linear::implicitSensitivity(
                   matrix({{1.0, 1.0}, {2.0, 2.0}}).view(),
                   matrix({{1.0}, {0.0}}).view(), permissive, generousLimits()),
               ErrorCode::RankDeficient);
}

void zeroRightHandSidesStillValidateAndOwnTheShape() {
  const Matrix state = matrix({{2.0}});
  const Matrix noData(1U, 0U, 0.0);
  const auto result = linear::implicitSensitivity(state.view(), noData.view(),
                                                  policy(), generousLimits());
  VSS_CHECK(result.hasValue());
  VSS_CHECK(result.value().rows() == 1U && result.value().columns() == 0U);
}

void dimensionsAndFiniteInputsFailBeforeSolving() {
  checkFailure(
      linear::implicitSensitivity(matrix({{1.0, 0.0}, {0.0, 1.0}}).view(),
                                  matrix({{1.0}, {2.0}, {3.0}}).view(),
                                  policy(), generousLimits()),
      ErrorCode::DimensionMismatch);

  Matrix nonfinite = matrix({{2.0}});
  nonfinite.at(0U, 0U) = std::numeric_limits<Scalar>::quiet_NaN();
  checkFailure(linear::implicitSensitivity(nonfinite.view(),
                                           matrix({{1.0}}).view(), policy(),
                                           generousLimits()),
               ErrorCode::NonFiniteInput);
}

void conditionPolicyAndResourceCapsAreEnforced() {
  auto conditioned = policy();
  conditioned.reciprocal_condition_floor = 1.0e-6;
  checkFailure(
      linear::implicitSensitivity(matrix({{1.0, 0.0}, {0.0, 1.0e-8}}).view(),
                                  matrix({{1.0}, {1.0}}).view(), conditioned,
                                  generousLimits()),
      ErrorCode::IllConditioned);

  auto invalid = policy();
  invalid.rank_rel = -1.0;
  checkFailure(linear::implicitSensitivity(matrix({{1.0}}).view(),
                                           matrix({{1.0}}).view(), invalid,
                                           generousLimits()),
               ErrorCode::InvalidTolerance);

  Matrix state(64U, 64U, 0.0);
  Matrix data(64U, 8U, 1.0);
  for (Index i = 0U; i < 64U; ++i) {
    state.at(i, i) = 1.0;
  }
  const Limits small{.elements = 100U,
                     .bytes = std::size_t{1024U} * std::size_t{1024U},
                     .evaluations = 0U};
  checkFailure(
      linear::implicitSensitivity(state.view(), data.view(), policy(), small),
      ErrorCode::ResourceLimit);
}

Result<Matrix> computeFromTemporaryInputs() {
  Matrix state = matrix({{2.0, 0.0}, {0.0, 4.0}});
  Matrix data = matrix({{2.0}, {8.0}});
  return linear::implicitSensitivity(state.view(), data.view(), policy(),
                                     generousLimits());
}

void returnedDerivativeOwnsItsStorage() {
  const auto result = computeFromTemporaryInputs();
  VSS_CHECK(result.hasValue());
  VSS_CHECK(result.value().at(0U, 0U) == -1.0);
  VSS_CHECK(result.value().at(1U, 0U) == -2.0);
}
} // namespace

int main() try {
  identifiableSolutionUsesAllRightHandSides();
  rankDeficiencyNeverPublishesMinimumNormDerivative();
  zeroRightHandSidesStillValidateAndOwnTheShape();
  dimensionsAndFiniteInputsFailBeforeSolving();
  conditionPolicyAndResourceCapsAreEnforced();
  returnedDerivativeOwnsItsStorage();
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
