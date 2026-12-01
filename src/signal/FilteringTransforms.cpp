#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/MatrixView.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/linear/FactorizationOptions.hpp>
#include <vss/math/linear/SymmetricEigen.hpp>
#include <vss/math/signal/Filtering.hpp>
#include <vss/math/signal/Resampling.hpp>
#include <vss/math/signal/Series.hpp>

namespace vss::math::signal {
namespace {

using Wide = long double;

struct ScaledValue final {
  Wide fraction{};
  int exponent{};
};

class ScaledSum final {
public:
  void addProduct(Scalar first, Scalar second) noexcept {
    if (first == 0.0 || second == 0.0) {
      return;
    }
    int firstExponent = 0;
    int secondExponent = 0;
    const Wide firstFraction = std::frexp(first, &firstExponent);
    const Wide secondFraction = std::frexp(second, &secondExponent);
    int productAdjustment = 0;
    const Wide productFraction =
        std::frexp(firstFraction * secondFraction, &productAdjustment);
    add(productFraction, firstExponent + secondExponent + productAdjustment);
  }

  void addProduct(ScaledValue first, Scalar second, Scalar scale) noexcept {
    if (first.fraction == 0.0L || second == 0.0 || scale == 0.0) {
      return;
    }
    int firstAdjustment = 0;
    int secondExponent = 0;
    int scaleExponent = 0;
    const Wide firstFraction = std::frexp(first.fraction, &firstAdjustment);
    const Wide secondFraction = std::frexp(second, &secondExponent);
    const Wide scaleFraction = std::frexp(scale, &scaleExponent);
    int productAdjustment = 0;
    const Wide productFraction = std::frexp(
        firstFraction * secondFraction * scaleFraction, &productAdjustment);
    add(productFraction, first.exponent + firstAdjustment + secondExponent +
                             scaleExponent + productAdjustment);
  }

  [[nodiscard]] ScaledValue value() const noexcept {
    const Wide total = sum_ + correction_;
    if (total == 0.0L) {
      return {};
    }
    int adjustment = 0;
    const Wide fraction = std::frexp(total, &adjustment);
    return {.fraction = fraction, .exponent = exponent_ + adjustment};
  }

  [[nodiscard]] Scalar rounded() const noexcept {
    const ScaledValue scaled = value();
    if (scaled.fraction == 0.0L) {
      return 0.0;
    }
    const Wide result = std::scalbn(scaled.fraction, scaled.exponent);
    return static_cast<Scalar>(result);
  }

private:
  void add(Wide fraction, int exponent) noexcept {
    if (fraction == 0.0L) {
      return;
    }
    if (!initialized_) {
      exponent_ = exponent;
      sum_ = fraction;
      initialized_ = true;
      return;
    }
    if (exponent > exponent_) {
      const int shift = exponent_ - exponent;
      sum_ = std::scalbn(sum_, shift);
      correction_ = std::scalbn(correction_, shift);
      exponent_ = exponent;
    }
    const Wide aligned = std::scalbn(fraction, exponent - exponent_);
    const Wide next = sum_ + aligned;
    if (std::abs(sum_) >= std::abs(aligned)) {
      correction_ += (sum_ - next) + aligned;
    } else {
      correction_ += (aligned - next) + sum_;
    }
    sum_ = next;
  }

  Wide sum_{};
  Wide correction_{};
  int exponent_{};
  bool initialized_{};
};

[[nodiscard]] bool checkedAdd(Extent left, Extent right,
                              Extent& result) noexcept {
  if (right > std::numeric_limits<Extent>::max() - left) {
    return false;
  }
  result = left + right;
  return true;
}

[[nodiscard]] bool checkedMultiply(Extent left, Extent right,
                                   Extent& result) noexcept {
  if (left != 0U && right > std::numeric_limits<Extent>::max() / left) {
    return false;
  }
  result = left * right;
  return true;
}

[[nodiscard]] Result<Matrix> matrixFailure(ErrorCode code,
                                           const char* message) {
  return Result<Matrix>::failure(code, message);
}

[[nodiscard]] bool fits(Extent elements, Extent bytes, Limits limits) noexcept {
  return elements <= limits.elements && bytes <= limits.bytes;
}

[[nodiscard]] bool finite(ConstMatrixView matrix) noexcept {
  for (Index row = 0U; row < matrix.rows(); ++row) {
    for (Index column = 0U; column < matrix.columns(); ++column) {
      if (!std::isfinite(matrix.at(row, column))) {
        return false;
      }
    }
  }
  return true;
}

[[nodiscard]] Scalar maxAbs(ConstMatrixView matrix) noexcept {
  Scalar maximum = 0.0;
  for (Index row = 0U; row < matrix.rows(); ++row) {
    for (Index column = 0U; column < matrix.columns(); ++column) {
      maximum = std::max(maximum, std::abs(matrix.at(row, column)));
    }
  }
  return maximum;
}

} // namespace

Result<Matrix> filterCovariance(ConstMatrixView filter,
                                ConstMatrixView jointCovariance,
                                Limits limits) {
  const Extent outputRows = filter.rows();
  const Extent inputExtent = filter.columns();
  if (outputRows == 0U || inputExtent == 0U) {
    return matrixFailure(ErrorCode::InvalidExtent,
                         "filter covariance requires non-empty dimensions");
  }
  if (jointCovariance.rows() != inputExtent ||
      jointCovariance.columns() != inputExtent) {
    return matrixFailure(ErrorCode::DimensionMismatch,
                         "joint covariance shape differs from filter inputs");
  }

  Extent covarianceElements = 0U;
  Extent filterElements = 0U;
  Extent outputElements = 0U;
  Extent eigensolverElements = 0U;
  Extent metadataElements = 0U;
  Extent totalElements = 0U;
  if (!checkedMultiply(inputExtent, inputExtent, covarianceElements) ||
      !checkedMultiply(outputRows, inputExtent, filterElements) ||
      !checkedMultiply(outputRows, outputRows, outputElements) ||
      !checkedMultiply(covarianceElements, 4U, eigensolverElements) ||
      !checkedMultiply(inputExtent, 3U, metadataElements) ||
      !checkedAdd(eigensolverElements, metadataElements, eigensolverElements) ||
      !checkedAdd(eigensolverElements, filterElements, totalElements) ||
      !checkedAdd(totalElements, outputElements, totalElements)) {
    return matrixFailure(ErrorCode::SizeOverflow,
                         "filter covariance workspace size overflows");
  }
  Extent indexBytes = 0U;
  Extent scalarBytes = 0U;
  Extent scalarStorageElements = 0U;
  Extent intermediateBytes = 0U;
  Extent byteCount = 0U;
  if (!checkedAdd(eigensolverElements, outputElements, scalarStorageElements) ||
      !checkedMultiply(inputExtent, sizeof(Index), indexBytes) ||
      !checkedMultiply(scalarStorageElements, sizeof(Scalar), scalarBytes) ||
      !checkedMultiply(filterElements, sizeof(ScaledValue),
                       intermediateBytes) ||
      !checkedAdd(scalarBytes, intermediateBytes, byteCount) ||
      !checkedAdd(byteCount, indexBytes, byteCount)) {
    return matrixFailure(ErrorCode::SizeOverflow,
                         "filter covariance workspace byte size overflows");
  }
  if (!fits(totalElements, byteCount, limits)) {
    return matrixFailure(
        ErrorCode::ResourceLimit,
        "filter covariance workspace exceeds configured limits");
  }

  if (!finite(filter) || !finite(jointCovariance)) {
    return matrixFailure(ErrorCode::NonFiniteInput,
                         "filter and covariance values must be finite");
  }

  const Scalar covarianceScale = maxAbs(jointCovariance);
  const Scalar symmetryAllowance =
      64.0 * static_cast<Scalar>(std::max<Extent>(1U, inputExtent)) *
      std::numeric_limits<Scalar>::epsilon();
  Matrix normalizedCovariance(inputExtent, inputExtent, 0.0);
  for (Index row = 0U; row < inputExtent; ++row) {
    normalizedCovariance.at(row, row) =
        covarianceScale == 0.0 ? 0.0
                               : jointCovariance.at(row, row) / covarianceScale;
    for (Index column = row + 1U; column < inputExtent; ++column) {
      const Index transposedRow = column;
      const Index transposedColumn = row;
      const Scalar upper =
          covarianceScale == 0.0
              ? 0.0
              : jointCovariance.at(row, column) / covarianceScale;
      const Scalar lower =
          covarianceScale == 0.0
              ? 0.0
              : jointCovariance.at(transposedRow, transposedColumn) /
                    covarianceScale;
      if (std::abs(upper - lower) > symmetryAllowance) {
        return matrixFailure(ErrorCode::NotSymmetric,
                             "joint covariance is materially asymmetric");
      }
      const Scalar midpoint = std::midpoint(upper, lower);
      normalizedCovariance.at(row, column) = midpoint;
      const Index mirroredRow = column;
      const Index mirroredColumn = row;
      normalizedCovariance.at(mirroredRow, mirroredColumn) = midpoint;
    }
  }

  linear::SymmetricEigenOptions eigenOptions{};
  eigenOptions.rankTolerance.absolute = symmetryAllowance;
  eigenOptions.rankTolerance.relative = 0.0;
  eigenOptions.symmetryTolerance = {.absolute = 0.0, .relative = 0.0};
  const auto decomposition = linear::decomposeSymmetricEigen(
      normalizedCovariance.view(), eigenOptions);
  if (!decomposition) {
    return matrixFailure(decomposition.status().code(),
                         "joint covariance spectrum could not be certified");
  }
  if (decomposition.value().definiteness() ==
      linear::PositiveDefiniteness::NotPositiveSemidefinite) {
    return matrixFailure(ErrorCode::NotPositiveSemidefinite,
                         "joint covariance is materially indefinite");
  }

  std::vector<ScaledValue> intermediate(filterElements);
  for (Index row = 0U; row < outputRows; ++row) {
    for (Index column = 0U; column < inputExtent; ++column) {
      ScaledSum sum;
      for (Index inner = 0U; inner < inputExtent; ++inner) {
        const Scalar upper = jointCovariance.at(inner, column);
        const Index transposedRow = column;
        const Index transposedColumn = inner;
        const Scalar lower =
            jointCovariance.at(transposedRow, transposedColumn);
        const Scalar symmetricValue = std::midpoint(upper, lower);
        const Index mapRow = row;
        const Index mapColumn = inner;
        sum.addProduct(filter.at(mapRow, mapColumn), symmetricValue);
      }
      intermediate[(row * inputExtent) + column] = sum.value();
    }
  }

  Matrix output(outputRows, outputRows, 0.0);
  for (Index row = 0U; row < outputRows; ++row) {
    for (Index column = row; column < outputRows; ++column) {
      ScaledSum sum;
      for (Index inner = 0U; inner < inputExtent; ++inner) {
        const Index mapRow = column;
        const Index mapColumn = inner;
        sum.addProduct(intermediate[(row * inputExtent) + inner],
                       filter.at(mapRow, mapColumn), 1.0);
      }
      const Scalar value = sum.rounded();
      if (!std::isfinite(value) ||
          (value == 0.0 && sum.value().fraction != 0.0L)) {
        return matrixFailure(
            ErrorCode::NonFiniteResult,
            "propagated covariance entry is not representable");
      }
      output.at(row, column) = value;
      const Index mirroredRow = column;
      const Index mirroredColumn = row;
      output.at(mirroredRow, mirroredColumn) = value;
    }
  }
  return Result<Matrix>::success(std::move(output));
}

Result<Series> linearTransformSeries(const SeriesView& series,
                                     const LinearSeriesSpec& transform,
                                     Limits limits) {
  const ConstVectorView sourceTimes = series.times();
  const ConstMatrixView sourceRows = series.rows();
  const ConstVectorView targetTimes = transform.outputTimes();
  const Extent inputExtent = sourceTimes.size();
  const Extent channelCount = sourceRows.columns();
  const Extent outputExtent = targetTimes.size();
  const auto validity = series.valid();

  if (inputExtent == 0U || channelCount == 0U || outputExtent == 0U) {
    return Result<Series>::failure(
        ErrorCode::InvalidExtent,
        "linear series transform requires non-empty axes and channels");
  }
  if (sourceRows.rows() != inputExtent ||
      transform.transform().columns != inputExtent ||
      transform.transform().rows != outputExtent) {
    return Result<Series>::failure(
        ErrorCode::DimensionMismatch,
        "series, linear map, and target-time dimensions differ");
  }
  if (!validity.empty() && validity.size() != inputExtent) {
    return Result<Series>::failure(ErrorCode::InvalidDomain,
                                   "series validity mask has the wrong length");
  }
  if (!transform.transform().apply) {
    return Result<Series>::failure(
        ErrorCode::InvalidDomain,
        "linear series transform has no apply callback");
  }

  Extent outputRowElements = 0U;
  Extent scalarWorkspace = 0U;
  Extent maskWorkspace = 0U;
  Extent totalElements = 0U;
  Extent scalarBytes = 0U;
  Extent maskBytes = 0U;
  Extent totalBytes = 0U;
  if (!checkedMultiply(outputExtent, channelCount, outputRowElements) ||
      !checkedAdd(outputRowElements, outputExtent, scalarWorkspace) ||
      !checkedAdd(scalarWorkspace, inputExtent, scalarWorkspace) ||
      !checkedAdd(scalarWorkspace, outputExtent, scalarWorkspace) ||
      !checkedMultiply(outputExtent, 2U, maskWorkspace) ||
      !checkedAdd(scalarWorkspace, maskWorkspace, totalElements) ||
      !checkedMultiply(scalarWorkspace, sizeof(Scalar), scalarBytes) ||
      !checkedMultiply(maskWorkspace, sizeof(std::uint8_t), maskBytes) ||
      !checkedAdd(scalarBytes, maskBytes, totalBytes)) {
    return Result<Series>::failure(ErrorCode::SizeOverflow,
                                   "linear series workspace size overflows");
  }
  if (!fits(totalElements, totalBytes, limits) ||
      channelCount > limits.evaluations) {
    return Result<Series>::failure(ErrorCode::ResourceLimit,
                                   "linear series output, callback workspace, "
                                   "or call count exceeds limits");
  }

  if (!validity.empty()) {
    for (const std::uint8_t flag : validity) {
      if (flag != 1U) {
        return Result<Series>::failure(
            ErrorCode::InvalidDomain,
            "linear series transform requires every source row to be valid");
      }
    }
  }

  for (Index row = 0U; row < inputExtent; ++row) {
    const Scalar time = sourceTimes.at(row);
    if (!std::isfinite(time)) {
      return Result<Series>::failure(
          ErrorCode::NonFiniteInput,
          "source time axis contains a non-finite value");
    }
    if (row != 0U && !(time > sourceTimes.at(row - 1U))) {
      return Result<Series>::failure(
          ErrorCode::InvalidDomain,
          "source time axis is not strictly increasing");
    }
  }
  for (Index row = 0U; row < outputExtent; ++row) {
    const Scalar time = targetTimes.at(row);
    if (!std::isfinite(time)) {
      return Result<Series>::failure(
          ErrorCode::NonFiniteInput,
          "target time axis contains a non-finite value");
    }
    if (row != 0U && !(time > targetTimes.at(row - 1U))) {
      return Result<Series>::failure(
          ErrorCode::InvalidDomain,
          "target time axis is not strictly increasing");
    }
  }

  for (Index row = 0U; row < inputExtent; ++row) {
    for (Index channel = 0U; channel < channelCount; ++channel) {
      if (!std::isfinite(sourceRows.at(row, channel))) {
        return Result<Series>::failure(
            ErrorCode::NonFiniteInput,
            "source series contains a non-finite value");
      }
    }
  }

  Vector outputTimeValues(outputExtent);
  for (Index row = 0U; row < outputExtent; ++row) {
    outputTimeValues.at(row) = targetTimes.at(row);
  }
  Matrix outputRows(outputExtent, channelCount, 0.0);
  Vector channel(inputExtent);
  for (Index column = 0U; column < channelCount; ++column) {
    for (Index row = 0U; row < inputExtent; ++row) {
      channel.at(row) = sourceRows.at(row, column);
    }

    Result<Vector> mapped = [&]() {
      try {
        return transform.transform().apply(channel.view());
      } catch (...) {
        return Result<Vector>::failure(ErrorCode::CallbackFailure,
                                       "linear series callback threw");
      }
    }();
    if (!mapped) {
      return Result<Series>::failure(mapped.status().code(),
                                     std::string(mapped.status().message()));
    }
    if (mapped.value().size() != outputExtent) {
      return Result<Series>::failure(
          ErrorCode::DimensionMismatch,
          "linear series callback returned the wrong output extent");
    }
    for (Index row = 0U; row < outputExtent; ++row) {
      const Scalar value = mapped.value().at(row);
      if (!std::isfinite(value)) {
        return Result<Series>::failure(
            ErrorCode::NonFiniteInput,
            "linear series callback returned a non-finite output");
      }
      outputRows.at(row, column) = value;
    }
  }

  std::vector<std::uint8_t> allValid(outputExtent, 1U);
  auto validityResult = Array<std::uint8_t>::copy(
      std::span<const std::uint8_t>{allValid}, limits);
  if (!validityResult) {
    return Result<Series>::failure(
        validityResult.status().code(),
        std::string(validityResult.status().message()));
  }
  return Result<Series>::success(
      Series{.times = std::move(outputTimeValues),
             .rows = std::move(outputRows),
             .valid = std::move(validityResult.value()),
             .uniform_step = std::nullopt});
}

} // namespace vss::math::signal
