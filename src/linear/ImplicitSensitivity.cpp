#include "DenseWorkspace.hpp"

#include <cmath>
#include <string>
#include <utility>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/MatrixView.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/linear/ImplicitSensitivity.hpp>
#include <vss/math/linear/RankAware.hpp>
#include <vss/math/linear/SolvePolicy.hpp>

namespace vss::math::linear {
namespace {
using Wide = detail::Wide;

template <class T> Result<T> failure(ErrorCode code, const char* message) {
  return Result<T>::failure(code, message);
}

template <class T> Result<T> copyFailure(const Status& status) {
  return Result<T>::failure(status.code(), std::string(status.message()));
}

bool finite(ConstMatrixView matrix) {
  for (Index row = 0U; row < matrix.rows(); ++row) {
    for (Index column = 0U; column < matrix.columns(); ++column) {
      if (!std::isfinite(matrix.at(row, column))) {
        return false;
      }
    }
  }
  return true;
}
} // namespace

Result<Matrix> implicitSensitivity(ConstMatrixView stateJacobian,
                                   ConstMatrixView dataJacobian,
                                   SolvePolicy policy, Limits limits) {
  if (!detail::validNumericalPolicy(policy)) {
    return failure<Matrix>(ErrorCode::InvalidTolerance,
                           "implicit-sensitivity solve policy is invalid");
  }
  if (stateJacobian.rows() != stateJacobian.columns() ||
      dataJacobian.rows() != stateJacobian.rows()) {
    return failure<Matrix>(
        ErrorCode::DimensionMismatch,
        "implicit-sensitivity Jacobian shapes are incompatible");
  }
  if (!finite(stateJacobian) || !finite(dataJacobian)) {
    return failure<Matrix>(ErrorCode::NonFiniteInput,
                           "implicit-sensitivity Jacobians must be finite");
  }

  auto solved =
      leastSquaresMinNorm(stateJacobian, dataJacobian, policy, limits);
  if (!solved.hasValue()) {
    return copyFailure<Matrix>(solved.status());
  }
  const Index stateSize = stateJacobian.rows();
  if (solved.value().rank != stateSize) {
    return failure<Matrix>(
        ErrorCode::RankDeficient,
        "implicit-sensitivity state is not fully identified");
  }

  Matrix derivative = std::move(solved).value().parameters;
  for (Index row = 0U; row < derivative.rows(); ++row) {
    for (Index column = 0U; column < derivative.columns(); ++column) {
      derivative.at(row, column) = -derivative.at(row, column);
    }
  }
  for (Index rhs = 0U; rhs < dataJacobian.columns(); ++rhs) {
    Wide residual = 0.0L;
    Wide rhsNorm = 0.0L;
    for (Index row = 0U; row < stateSize; ++row) {
      Wide fitted = 0.0L;
      for (Index column = 0U; column < stateSize; ++column) {
        const Index derivativeRow = column;
        fitted += static_cast<Wide>(stateJacobian.at(row, column)) *
                  static_cast<Wide>(derivative.at(derivativeRow, rhs));
      }
      const Wide datum = static_cast<Wide>(dataJacobian.at(row, rhs));
      residual = std::hypot(residual, fitted + datum);
      rhsNorm = std::hypot(rhsNorm, datum);
    }
    const Wide tolerance = static_cast<Wide>(policy.iteration.abs) +
                           static_cast<Wide>(policy.iteration.rel) * rhsNorm;
    if (!std::isfinite(residual) || !std::isfinite(tolerance)) {
      return failure<Matrix>(
          ErrorCode::NonFiniteResult,
          "implicit-sensitivity residual is not representable");
    }
    if (residual > tolerance) {
      return failure<Matrix>(
          ErrorCode::NoConvergence,
          "implicit-sensitivity residual exceeds its tolerance");
    }
  }

  return Result<Matrix>::success(std::move(derivative));
}
} // namespace vss::math::linear
