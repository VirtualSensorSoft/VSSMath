#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/MatrixView.hpp>
#include <vss/math/Operations.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/covariance/Conditioning.hpp>
#include <vss/math/covariance/Covariance.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/signal/StateSpace.hpp>

namespace vss::math::signal {
namespace {

using Wide = long double;

template <class T> Result<T> failure(ErrorCode code, const char* message) {
  return Result<T>::failure(code, message);
}

template <class T> Result<T> copyFailure(const Status& status) {
  return Result<T>::failure(status.code(), std::string(status.message()));
}

template <class T> Result<T> copyFailure(const auto& result) {
  return copyFailure<T>(result.status());
}

bool finite(ConstVectorView values) noexcept {
  for (Index i = 0U; i < values.size(); ++i) {
    if (!std::isfinite(values.at(i))) {
      return false;
    }
  }
  return true;
}

bool finite(ConstMatrixView values) noexcept {
  for (Index row = 0U; row < values.rows(); ++row) {
    for (Index column = 0U; column < values.columns(); ++column) {
      if (!std::isfinite(values.at(row, column))) {
        return false;
      }
    }
  }
  return true;
}

bool validSolvePolicy(const SolvePolicy& policy) noexcept {
  const auto nonnegative = [](Scalar value) {
    return std::isfinite(value) && value >= 0.0;
  };
  return nonnegative(policy.rank_abs) && nonnegative(policy.rank_rel) &&
         policy.rank_rel < 1.0 &&
         nonnegative(policy.reciprocal_condition_floor) &&
         policy.reciprocal_condition_floor <= 1.0 &&
         nonnegative(policy.iteration.abs) &&
         nonnegative(policy.iteration.rel) &&
         (policy.rank == RankPolicy::reject ||
          policy.rank == RankPolicy::supported_subspace ||
          policy.rank == RankPolicy::minimum_norm);
}

bool checkedAdd(std::size_t lhs, std::size_t rhs,
                std::size_t& result) noexcept {
  if (rhs > std::numeric_limits<std::size_t>::max() - lhs) {
    return false;
  }
  result = lhs + rhs;
  return true;
}

bool checkedMultiply(std::size_t lhs, std::size_t rhs,
                     std::size_t& result) noexcept {
  if (lhs != 0U && rhs > std::numeric_limits<std::size_t>::max() / lhs) {
    return false;
  }
  result = lhs * rhs;
  return true;
}

struct Buffer final {
  std::size_t elements;
  std::size_t element_bytes;
};

bool withinLimits(Limits limits,
                  std::initializer_list<Buffer> buffers) noexcept {
  std::size_t elements = 0U;
  std::size_t bytes = 0U;
  for (const Buffer buffer : buffers) {
    std::size_t allocationBytes = 0U;
    if (!checkedAdd(elements, buffer.elements, elements) ||
        !checkedMultiply(buffer.elements, buffer.element_bytes,
                         allocationBytes) ||
        !checkedAdd(bytes, allocationBytes, bytes)) {
      return false;
    }
  }
  return elements <= limits.elements && bytes <= limits.bytes;
}

bool square(Index extent, std::size_t& value) noexcept {
  return checkedMultiply(extent, extent, value);
}

// Every covariance eigensolve may simultaneously own its working matrix,
// eigenvectors, sorted eigenvectors/eigenvalues, and ordering scratch.
bool covarianceValidationFits(Index dimension, Limits limits) noexcept {
  std::size_t matrixElements = 0U;
  std::size_t matrixScratch = 0U;
  std::size_t linearScratch = 0U;
  if (!square(dimension, matrixElements) ||
      !checkedMultiply(matrixElements, 3U, matrixScratch) ||
      !checkedMultiply(dimension, 4U, linearScratch)) {
    return false;
  }
  return withinLimits(limits, {{matrixScratch, sizeof(Scalar)},
                               {linearScratch, sizeof(Scalar)},
                               {dimension, sizeof(Index)}});
}

Status covarianceStatus(ConstMatrixView value) {
  if (value.rows() == 0U) {
    return Status::success();
  }
  auto diagnostics = covariance::analyzeCovariance(value);
  if (!diagnostics.hasValue()) {
    return diagnostics.status();
  }
  if (diagnostics.value().classification() ==
          covariance::CovarianceClassification::PositiveDefinite ||
      diagnostics.value().classification() ==
          covariance::CovarianceClassification::PositiveSemidefinite) {
    return Status::success();
  }
  return Status::failure(ErrorCode::NotPositiveSemidefinite,
                         "covariance is not positive semidefinite");
}

Wide canonical(ConstMatrixView value, Index row, Index column) {
  return static_cast<Wide>(
      value.at(std::max(row, column), std::min(row, column)));
}

template <class Left, class Right>
bool scaledDot(Index count, Left left, Right right, Wide& result) {
  int maximumExponent = std::numeric_limits<int>::min();
  for (Index index = 0U; index < count; ++index) {
    const Wide lhs = left(index);
    const Wide rhs = right(index);
    if (!std::isfinite(lhs) || !std::isfinite(rhs)) {
      return false;
    }
    if (lhs == 0.0L || rhs == 0.0L) {
      continue;
    }
    int lhsExponent = 0;
    int rhsExponent = 0;
    (void)std::frexp(lhs, &lhsExponent);
    (void)std::frexp(rhs, &rhsExponent);
    maximumExponent = std::max(maximumExponent, lhsExponent + rhsExponent);
  }
  if (maximumExponent == std::numeric_limits<int>::min()) {
    result = 0.0L;
    return true;
  }

  Wide sum = 0.0L;
  Wide correction = 0.0L;
  const auto accumulate = [&](Wide term) {
    const Wide next = sum + term;
    if (std::abs(sum) >= std::abs(term)) {
      correction += (sum - next) + term;
    } else {
      correction += (term - next) + sum;
    }
    sum = next;
  };
  for (Index index = 0U; index < count; ++index) {
    const Wide lhs = left(index);
    const Wide rhs = right(index);
    if (lhs == 0.0L || rhs == 0.0L) {
      continue;
    }
    int lhsExponent = 0;
    int rhsExponent = 0;
    const Wide lhsFraction = std::frexp(lhs, &lhsExponent);
    const Wide rhsFraction = std::frexp(rhs, &rhsExponent);
    const int exponent = lhsExponent + rhsExponent - maximumExponent;
    const Wide product = lhsFraction * rhsFraction;
    const Wide productError = std::fma(lhsFraction, rhsFraction, -product);
    accumulate(std::ldexp(product, exponent));
    accumulate(std::ldexp(productError, exponent));
  }
  const Wide normalized = sum + correction;
  result = std::ldexp(normalized, maximumExponent);
  return std::isfinite(normalized) && std::isfinite(result);
}

class WideMatrix final {
public:
  WideMatrix() = default;
  WideMatrix(Index rows, Index columns)
      : rows_(rows), columns_(columns),
        values_(static_cast<std::size_t>(rows) * columns, 0.0L) {}

  [[nodiscard]] Index rows() const noexcept { return rows_; }
  [[nodiscard]] Index columns() const noexcept { return columns_; }

  Wide& at(Index row, Index column) noexcept {
    return values_[static_cast<std::size_t>(row) * columns_ + column];
  }
  [[nodiscard]] Wide at(Index row, Index column) const noexcept {
    return values_[static_cast<std::size_t>(row) * columns_ + column];
  }

private:
  Index rows_{};
  Index columns_{};
  std::vector<Wide> values_;
};

template <class MatrixLike>
auto transposedEntry(const MatrixLike& matrix, Index row, Index column) {
  const Index transposedRow = column;
  const Index transposedColumn = row;
  return matrix.at(transposedRow, transposedColumn);
}

template <class Left, class Right>
bool product(Index rows, Index shared, Index columns, Left left, Right right,
             WideMatrix& output) {
  output = WideMatrix(rows, columns);
  for (Index row = 0U; row < rows; ++row) {
    for (Index column = 0U; column < columns; ++column) {
      Wide sum = 0.0L;
      if (!scaledDot(
              shared, [&](Index k) { return left(row, k); },
              [&](Index k) { return right(k, column); }, sum)) {
        return false;
      }
      output.at(row, column) = sum;
    }
  }
  return true;
}

bool toScalar(Wide value, Scalar& result) noexcept {
  if (!std::isfinite(value) ||
      std::abs(value) > static_cast<Wide>(std::numeric_limits<Scalar>::max())) {
    return false;
  }
  result = static_cast<Scalar>(value);
  return std::isfinite(result);
}

bool materializeSymmetric(const WideMatrix& input, Matrix& output) {
  if (input.rows() != input.columns()) {
    return false;
  }
  output = Matrix(input.rows(), input.columns(), 0.0);
  for (Index row = 0U; row < input.rows(); ++row) {
    for (Index column = 0U; column < input.columns(); ++column) {
      const Wide value =
          row == column
              ? input.at(row, column)
              : input.at(std::max(row, column), std::min(row, column)) / 2.0L +
                    input.at(std::min(row, column), std::max(row, column)) /
                        2.0L;
      Scalar rounded = 0.0;
      if (!toScalar(value, rounded)) {
        return false;
      }
      output.at(row, column) = rounded;
    }
  }
  return true;
}

bool materialize(const WideMatrix& input, Matrix& output) {
  output = Matrix(input.rows(), input.columns(), 0.0);
  for (Index row = 0U; row < input.rows(); ++row) {
    for (Index column = 0U; column < input.columns(); ++column) {
      if (!toScalar(input.at(row, column), output.at(row, column))) {
        return false;
      }
    }
  }
  return true;
}

bool predictionBudget(Index stateSize, Index outputSize,
                      Limits limits) noexcept {
  std::size_t outputSquare = 0U;
  std::size_t transition = 0U;
  if (!square(outputSize, outputSquare) ||
      !checkedMultiply(stateSize, outputSize, transition)) {
    return false;
  }
  std::size_t covarianceOutputValidation = 0U;
  std::size_t linearScratch = 0U;
  if (!checkedMultiply(outputSquare, 4U, covarianceOutputValidation) ||
      !checkedMultiply(outputSize, 5U, linearScratch) ||
      !checkedAdd(covarianceOutputValidation, linearScratch,
                  covarianceOutputValidation)) {
    return false;
  }
  return covarianceValidationFits(stateSize, limits) &&
         covarianceValidationFits(outputSize, limits) &&
         withinLimits(limits, {{transition, sizeof(Wide)},
                               {outputSquare, sizeof(Wide)},
                               {outputSquare, sizeof(Scalar)},
                               {outputSize, sizeof(Scalar)}}) &&
         withinLimits(limits, {{covarianceOutputValidation, sizeof(Scalar)},
                               {outputSize, sizeof(Index)}});
}

bool updateBudget(Index stateSize, Index observationSize,
                  Limits limits) noexcept {
  std::size_t stateSquare = 0U;
  std::size_t observationSquare = 0U;
  std::size_t cross = 0U;
  if (!square(stateSize, stateSquare) ||
      !square(observationSize, observationSquare) ||
      !checkedMultiply(stateSize, observationSize, cross)) {
    return false;
  }
  const auto covarianceStage = [&](Index dimension) {
    return covarianceValidationFits(dimension, limits);
  };
  std::size_t whitenScratch = 0U;
  std::size_t whitenLinear = 0U;
  if (!checkedMultiply(observationSquare, 11U, whitenScratch) ||
      !checkedMultiply(observationSize, 5U, whitenLinear) ||
      !checkedAdd(whitenScratch, whitenLinear, whitenScratch)) {
    return false;
  }
  std::size_t josephWide = 0U;
  std::size_t josephScalar = 0U;
  std::size_t josephCross = 0U;
  std::size_t diagnostics = 0U;
  std::size_t gainCrossWide = 0U;
  std::size_t twiceObservationSquare = 0U;
  std::size_t diagnosticVectors = 0U;
  std::size_t finalValidation = 0U;
  if (!checkedMultiply(stateSquare, 4U, josephWide) ||
      !checkedMultiply(cross, 2U, josephCross) ||
      !checkedMultiply(cross, 3U, gainCrossWide) ||
      !checkedMultiply(observationSquare, 2U, twiceObservationSquare) ||
      !checkedMultiply(stateSize, 2U, diagnosticVectors) ||
      !checkedMultiply(observationSize, 3U, finalValidation) ||
      !checkedAdd(diagnosticVectors, finalValidation, diagnosticVectors) ||
      !checkedAdd(diagnosticVectors, observationSquare, diagnostics) ||
      !checkedMultiply(stateSquare, 2U, josephScalar) ||
      !checkedAdd(josephWide, josephCross, josephWide) ||
      !checkedAdd(diagnostics, diagnosticVectors, diagnostics) ||
      !checkedMultiply(stateSquare, 4U, finalValidation) ||
      !checkedAdd(finalValidation, diagnostics, finalValidation)) {
    return false;
  }
  return covarianceStage(stateSize) && covarianceStage(observationSize) &&
         withinLimits(limits, {{cross, sizeof(Wide)},
                               {observationSquare, sizeof(Wide)},
                               {observationSquare, sizeof(Scalar)},
                               {observationSize, sizeof(Scalar)}}) &&
         withinLimits(limits, {{whitenScratch, sizeof(Scalar)},
                               {observationSize, sizeof(Index)}}) &&
         withinLimits(limits, {{gainCrossWide, sizeof(Wide)},
                               {cross, sizeof(Scalar)},
                               {twiceObservationSquare, sizeof(Scalar)},
                               {diagnostics, sizeof(Scalar)}}) &&
         withinLimits(limits, {{josephWide, sizeof(Wide)},
                               {josephScalar, sizeof(Scalar)},
                               {cross, sizeof(Scalar)},
                               {diagnostics, sizeof(Scalar)}}) &&
         withinLimits(limits, {{finalValidation, sizeof(Scalar)},
                               {stateSize, sizeof(Index)}});
}

struct InnovationPreparation final {
  InnovationStats statistics;
  Matrix whitening_map;
};

bool statisticsBudget(Index stateSize, Index observationSize,
                      Limits limits) noexcept {
  std::size_t stateSquare = 0U;
  std::size_t observationSquare = 0U;
  std::size_t cross = 0U;
  if (!square(stateSize, stateSquare) ||
      !square(observationSize, observationSquare) ||
      !checkedMultiply(stateSize, observationSize, cross)) {
    return false;
  }
  std::size_t productWide = 0U;
  if (!checkedAdd(cross, observationSquare, productWide)) {
    return false;
  }
  std::size_t whiteningScratch = 0U;
  std::size_t whiteningLinear = 0U;
  std::size_t outputAndWhitening = 0U;
  if (!checkedMultiply(observationSquare, 11U, whiteningScratch) ||
      !checkedMultiply(observationSize, 7U, whiteningLinear) ||
      !checkedAdd(whiteningScratch, whiteningLinear, whiteningScratch) ||
      !checkedAdd(whiteningScratch, observationSquare, outputAndWhitening) ||
      !checkedAdd(outputAndWhitening, observationSize, outputAndWhitening)) {
    return false;
  }
  return covarianceValidationFits(stateSize, limits) &&
         covarianceValidationFits(observationSize, limits) &&
         withinLimits(
             limits,
             {{.elements = productWide, .element_bytes = sizeof(Wide)},
              {.elements = observationSquare, .element_bytes = sizeof(Wide)},
              {.elements = observationSquare, .element_bytes = sizeof(Scalar)},
              {.elements = observationSize,
               .element_bytes = sizeof(Scalar)}}) &&
         withinLimits(
             limits,
             {{.elements = outputAndWhitening, .element_bytes = sizeof(Scalar)},
              {.elements = observationSize, .element_bytes = sizeof(Index)}});
}

Result<InnovationPreparation> prepareInnovationStatistics(
    const StateEstimate& prior, ConstVectorView observation,
    ConstMatrixView observationMatrix, ConstMatrixView observationCovariance,
    SolvePolicy policy, Limits limits, bool forUpdate) {
  if (!validSolvePolicy(policy)) {
    return failure<InnovationPreparation>(
        ErrorCode::InvalidTolerance,
        forUpdate ? "innovation update solve policy is invalid"
                  : "innovation solve policy is invalid");
  }
  const Index stateSize = prior.state.size();
  const Index observationSize = observation.size();
  if (prior.covariance.rows() != stateSize ||
      prior.covariance.columns() != stateSize ||
      observationMatrix.rows() != observationSize ||
      observationMatrix.columns() != stateSize ||
      observationCovariance.rows() != observationSize ||
      observationCovariance.columns() != observationSize) {
    return failure<InnovationPreparation>(
        ErrorCode::DimensionMismatch,
        forUpdate ? "innovation update dimensions are incompatible"
                  : "innovation statistics dimensions are incompatible");
  }
  const bool fits = forUpdate
                        ? updateBudget(stateSize, observationSize, limits)
                        : statisticsBudget(stateSize, observationSize, limits);
  if (!fits) {
    return failure<InnovationPreparation>(
        ErrorCode::ResourceLimit,
        forUpdate ? "innovation update exceeds resource limits"
                  : "innovation statistics exceed resource limits");
  }
  if (!finite(prior.state.view()) || !finite(prior.covariance.view()) ||
      !finite(observation) || !finite(observationMatrix) ||
      !finite(observationCovariance)) {
    return failure<InnovationPreparation>(
        ErrorCode::NonFiniteInput,
        forUpdate ? "innovation update input is non-finite"
                  : "innovation statistics input is non-finite");
  }
  const Status priorStatus = covarianceStatus(prior.covariance.view());
  if (!priorStatus.ok()) {
    return copyFailure<InnovationPreparation>(priorStatus);
  }
  const Status observationStatus = covarianceStatus(observationCovariance);
  if (!observationStatus.ok()) {
    return copyFailure<InnovationPreparation>(observationStatus);
  }
  if (observationSize == 0U) {
    InnovationStats statistics{.residual = Vector{},
                               .covariance = Matrix(0U, 0U),
                               .whitened = Vector{},
                               .squared_mahalanobis = 0.0,
                               .rank = 0U,
                               .log_likelihood = std::nullopt};
    return Result<InnovationPreparation>::success(InnovationPreparation{
        .statistics = std::move(statistics), .whitening_map = Matrix{}});
  }

  Vector residual(observationSize, 0.0);
  for (Index row = 0U; row < observationSize; ++row) {
    Wide prediction = 0.0L;
    if (!scaledDot(
            stateSize,
            [&](Index column) {
              return static_cast<Wide>(observationMatrix.at(row, column));
            },
            [&](Index column) {
              return static_cast<Wide>(prior.state.at(column));
            },
            prediction)) {
      return failure<InnovationPreparation>(
          ErrorCode::NonFiniteResult,
          forUpdate ? "observation prediction is not finite"
                    : "innovation observation prediction is not finite");
    }
    if (!toScalar(static_cast<Wide>(observation.at(row)) - prediction,
                  residual.at(row))) {
      return failure<InnovationPreparation>(
          ErrorCode::NonFiniteResult,
          forUpdate ? "innovation residual exceeds scalar range"
                    : "innovation statistics residual exceeds scalar range");
    }
  }

  WideMatrix hp;
  WideMatrix innovationWide;
  if (!product(
          observationSize, stateSize, stateSize,
          [&](Index row, Index column) {
            return static_cast<Wide>(observationMatrix.at(row, column));
          },
          [&](Index row, Index column) {
            return canonical(prior.covariance.view(), row, column);
          },
          hp) ||
      !product(
          observationSize, stateSize, observationSize,
          [&](Index row, Index column) { return hp.at(row, column); },
          [&](Index row, Index column) {
            return static_cast<Wide>(
                transposedEntry(observationMatrix, row, column));
          },
          innovationWide)) {
    return failure<InnovationPreparation>(
        ErrorCode::NonFiniteResult,
        forUpdate ? "innovation covariance product is not finite"
                  : "innovation statistics covariance product is not finite");
  }
  for (Index row = 0U; row < observationSize; ++row) {
    for (Index column = 0U; column < observationSize; ++column) {
      innovationWide.at(row, column) +=
          canonical(observationCovariance, row, column);
      if (!std::isfinite(innovationWide.at(row, column))) {
        return failure<InnovationPreparation>(
            ErrorCode::NonFiniteResult,
            forUpdate ? "innovation covariance is not finite"
                      : "innovation statistics covariance is not finite");
      }
    }
  }
  Matrix covarianceResult;
  if (!materializeSymmetric(innovationWide, covarianceResult)) {
    return failure<InnovationPreparation>(
        ErrorCode::NonFiniteResult,
        forUpdate ? "innovation covariance exceeds scalar range"
                  : "innovation statistics covariance exceeds scalar range");
  }
  hp = WideMatrix{};
  innovationWide = WideMatrix{};

  auto whitening = covariance::whitenSupported(covarianceResult.view(),
                                               residual.view(), policy, limits);
  if (!whitening.hasValue()) {
    return copyFailure<InnovationPreparation>(whitening);
  }
  auto whitenedNorm = norm2(whitening.value().value.view());
  if (!whitenedNorm.hasValue()) {
    return copyFailure<InnovationPreparation>(whitenedNorm);
  }
  Scalar squaredMahalanobis = 0.0;
  if (whitenedNorm.value() != 0.0) {
    const Scalar maximum = std::numeric_limits<Scalar>::max();
    if (whitenedNorm.value() > maximum / whitenedNorm.value()) {
      return failure<InnovationPreparation>(
          ErrorCode::NonFiniteResult,
          forUpdate
              ? "squared innovation norm exceeds scalar range"
              : "squared innovation statistics norm exceeds scalar range");
    }
    squaredMahalanobis = whitenedNorm.value() * whitenedNorm.value();
  }
  const Index rank = whitening.value().rank;
  Matrix whiteningMap = std::move(whitening.value().map);
  InnovationStats statistics{.residual = std::move(residual),
                             .covariance = std::move(covarianceResult),
                             .whitened = std::move(whitening.value().value),
                             .squared_mahalanobis = squaredMahalanobis,
                             .rank = rank,
                             .log_likelihood = std::nullopt};
  return Result<InnovationPreparation>::success(
      InnovationPreparation{.statistics = std::move(statistics),
                            .whitening_map = std::move(whiteningMap)});
}

} // namespace

Result<StateEstimate> stateSpacePredict(const StateEstimate& prior,
                                        ConstMatrixView transition,
                                        ConstVectorView offset,
                                        ConstMatrixView processCovariance,
                                        Limits limits) {
  const Index stateSize = prior.state.size();
  const Index outputSize = transition.rows();
  if (prior.covariance.rows() != stateSize ||
      prior.covariance.columns() != stateSize ||
      transition.columns() != stateSize || offset.size() != outputSize ||
      processCovariance.rows() != outputSize ||
      processCovariance.columns() != outputSize) {
    return failure<StateEstimate>(
        ErrorCode::DimensionMismatch,
        "state prediction dimensions are incompatible");
  }
  if (!predictionBudget(stateSize, outputSize, limits)) {
    return failure<StateEstimate>(ErrorCode::ResourceLimit,
                                  "state prediction exceeds resource limits");
  }
  if (!finite(prior.state.view()) || !finite(prior.covariance.view()) ||
      !finite(transition) || !finite(offset) || !finite(processCovariance)) {
    return failure<StateEstimate>(ErrorCode::NonFiniteInput,
                                  "state prediction input is non-finite");
  }
  const Status priorStatus = covarianceStatus(prior.covariance.view());
  if (!priorStatus.ok()) {
    return copyFailure<StateEstimate>(priorStatus);
  }
  const Status processStatus = covarianceStatus(processCovariance);
  if (!processStatus.ok()) {
    return copyFailure<StateEstimate>(processStatus);
  }

  WideMatrix propagated;
  WideMatrix covarianceWide;
  if (!product(
          outputSize, stateSize, stateSize,
          [&](Index row, Index column) {
            return static_cast<Wide>(transition.at(row, column));
          },
          [&](Index row, Index column) {
            return canonical(prior.covariance.view(), row, column);
          },
          propagated) ||
      !product(
          outputSize, stateSize, outputSize,
          [&](Index row, Index column) { return propagated.at(row, column); },
          [&](Index row, Index column) {
            return static_cast<Wide>(transposedEntry(transition, row, column));
          },
          covarianceWide)) {
    return failure<StateEstimate>(
        ErrorCode::NonFiniteResult,
        "state covariance product is not representable");
  }
  for (Index row = 0U; row < outputSize; ++row) {
    for (Index column = 0U; column < outputSize; ++column) {
      covarianceWide.at(row, column) +=
          canonical(processCovariance, row, column);
      if (!std::isfinite(covarianceWide.at(row, column))) {
        return failure<StateEstimate>(
            ErrorCode::NonFiniteResult,
            "predicted covariance accumulation is not finite");
      }
    }
  }
  Matrix covarianceResult;
  if (!materializeSymmetric(covarianceWide, covarianceResult)) {
    return failure<StateEstimate>(ErrorCode::NonFiniteResult,
                                  "predicted covariance exceeds scalar range");
  }
  propagated = WideMatrix{};
  covarianceWide = WideMatrix{};
  Vector stateResult(outputSize, 0.0);
  for (Index row = 0U; row < outputSize; ++row) {
    Wide value = 0.0L;
    if (!scaledDot(
            stateSize,
            [&](Index column) {
              return static_cast<Wide>(transition.at(row, column));
            },
            [&](Index column) {
              return static_cast<Wide>(prior.state.at(column));
            },
            value)) {
      return failure<StateEstimate>(
          ErrorCode::NonFiniteResult,
          "predicted state accumulation is not finite");
    }
    value += static_cast<Wide>(offset.at(row));
    if (!toScalar(value, stateResult.at(row))) {
      return failure<StateEstimate>(ErrorCode::NonFiniteResult,
                                    "predicted state exceeds scalar range");
    }
  }
  const Status predictedStatus = covarianceStatus(covarianceResult.view());
  if (!predictedStatus.ok()) {
    return copyFailure<StateEstimate>(predictedStatus);
  }
  return Result<StateEstimate>::success(
      StateEstimate{std::move(stateResult), std::move(covarianceResult)});
}

Result<InnovationStats> innovationStatistics(
    ConstVectorView observation, ConstMatrixView observationMatrix,
    const StateEstimate& prior, ConstMatrixView observationCovariance,
    SolvePolicy policy, Limits limits) {
  auto prepared =
      prepareInnovationStatistics(prior, observation, observationMatrix,
                                  observationCovariance, policy, limits, false);
  if (!prepared.hasValue()) {
    return copyFailure<InnovationStats>(prepared);
  }
  return Result<InnovationStats>::success(
      std::move(prepared.value().statistics));
}

Result<Innovation> innovationUpdate(const StateEstimate& prior,
                                    ConstVectorView observation,
                                    ConstMatrixView observationMatrix,
                                    ConstMatrixView observationCovariance,
                                    SolvePolicy policy, Limits limits) {
  auto prepared =
      prepareInnovationStatistics(prior, observation, observationMatrix,
                                  observationCovariance, policy, limits, true);
  if (!prepared.hasValue()) {
    return copyFailure<Innovation>(prepared);
  }
  InnovationStats statistics = std::move(prepared.value().statistics);
  Matrix whiteningMapOwned = std::move(prepared.value().whitening_map);
  const Index stateSize = prior.state.size();
  const Index observationSize = observation.size();
  if (observationSize == 0U) {
    return Result<Innovation>::success(
        Innovation{.posterior = StateEstimate{.state = prior.state,
                                              .covariance = prior.covariance},
                   .diagnostics = std::move(statistics)});
  }
  const ConstMatrixView whiteningMap = whiteningMapOwned.view();

  WideMatrix priorObservation;
  WideMatrix gainMiddle;
  WideMatrix gainWide;
  if (!product(
          stateSize, stateSize, observationSize,
          [&](Index row, Index column) {
            return canonical(prior.covariance.view(), row, column);
          },
          [&](Index row, Index column) {
            return static_cast<Wide>(
                transposedEntry(observationMatrix, row, column));
          },
          priorObservation) ||
      !product(
          stateSize, observationSize, observationSize,
          [&](Index row, Index column) {
            return priorObservation.at(row, column);
          },
          [&](Index row, Index column) {
            return static_cast<Wide>(whiteningMap.at(row, column));
          },
          gainMiddle) ||
      !product(
          stateSize, observationSize, observationSize,
          [&](Index row, Index column) { return gainMiddle.at(row, column); },
          [&](Index row, Index column) {
            return static_cast<Wide>(whiteningMap.at(row, column));
          },
          gainWide)) {
    return failure<Innovation>(ErrorCode::NonFiniteResult,
                               "innovation gain product is not finite");
  }
  Matrix gain;
  if (!materialize(gainWide, gain)) {
    return failure<Innovation>(ErrorCode::NonFiniteResult,
                               "innovation gain exceeds scalar range");
  }
  priorObservation = WideMatrix{};
  gainMiddle = WideMatrix{};
  gainWide = WideMatrix{};
  // The support basis and inverse-square-root map are no longer needed; free
  // them before allocating the Joseph update workspace.
  whiteningMapOwned = Matrix{};

  Vector posteriorState(stateSize, 0.0);
  for (Index row = 0U; row < stateSize; ++row) {
    Wide correction = 0.0L;
    if (!scaledDot(
            observationSize,
            [&](Index column) {
              return static_cast<Wide>(gain.at(row, column));
            },
            [&](Index column) {
              return static_cast<Wide>(statistics.residual.at(column));
            },
            correction) ||
        !toScalar(static_cast<Wide>(prior.state.at(row)) + correction,
                  posteriorState.at(row))) {
      return failure<Innovation>(ErrorCode::NonFiniteResult,
                                 "posterior state exceeds scalar range");
    }
  }

  WideMatrix a(stateSize, stateSize);
  for (Index row = 0U; row < stateSize; ++row) {
    for (Index column = 0U; column < stateSize; ++column) {
      Wide kh = 0.0L;
      if (!scaledDot(
              observationSize,
              [&](Index index) {
                return static_cast<Wide>(gain.at(row, index));
              },
              [&](Index index) {
                return static_cast<Wide>(observationMatrix.at(index, column));
              },
              kh)) {
        return failure<Innovation>(ErrorCode::NonFiniteResult,
                                   "Joseph update transform is not finite");
      }
      a.at(row, column) = (row == column ? 1.0L : 0.0L) - kh;
    }
  }
  WideMatrix ap;
  WideMatrix josephPrior;
  WideMatrix gainNoise;
  WideMatrix josephNoise;
  if (!product(
          stateSize, stateSize, stateSize,
          [&](Index row, Index column) { return a.at(row, column); },
          [&](Index row, Index column) {
            return canonical(prior.covariance.view(), row, column);
          },
          ap) ||
      !product(
          stateSize, stateSize, stateSize,
          [&](Index row, Index column) { return ap.at(row, column); },
          [&](Index row, Index column) {
            return transposedEntry(a, row, column);
          },
          josephPrior) ||
      !product(
          stateSize, observationSize, observationSize,
          [&](Index row, Index column) {
            return static_cast<Wide>(gain.at(row, column));
          },
          [&](Index row, Index column) {
            return canonical(observationCovariance, row, column);
          },
          gainNoise) ||
      !product(
          stateSize, observationSize, stateSize,
          [&](Index row, Index column) { return gainNoise.at(row, column); },
          [&](Index row, Index column) {
            return static_cast<Wide>(transposedEntry(gain, row, column));
          },
          josephNoise)) {
    return failure<Innovation>(ErrorCode::NonFiniteResult,
                               "Joseph covariance product is not finite");
  }
  for (Index row = 0U; row < stateSize; ++row) {
    for (Index column = 0U; column < stateSize; ++column) {
      josephPrior.at(row, column) += josephNoise.at(row, column);
      if (!std::isfinite(josephPrior.at(row, column))) {
        return failure<Innovation>(ErrorCode::NonFiniteResult,
                                   "Joseph covariance is not finite");
      }
    }
  }
  Matrix posteriorCovariance;
  if (!materializeSymmetric(josephPrior, posteriorCovariance)) {
    return failure<Innovation>(ErrorCode::NonFiniteResult,
                               "Joseph covariance exceeds scalar range");
  }
  gain = Matrix{};
  a = WideMatrix{};
  ap = WideMatrix{};
  josephPrior = WideMatrix{};
  gainNoise = WideMatrix{};
  josephNoise = WideMatrix{};
  const Status posteriorStatus = covarianceStatus(posteriorCovariance.view());
  if (!posteriorStatus.ok()) {
    return copyFailure<Innovation>(posteriorStatus);
  }

  return Result<Innovation>::success(Innovation{
      .posterior = StateEstimate{.state = std::move(posteriorState),
                                 .covariance = std::move(posteriorCovariance)},
      .diagnostics = std::move(statistics)});
}

} // namespace vss::math::signal
