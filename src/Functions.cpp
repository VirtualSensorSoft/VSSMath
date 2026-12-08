#include <cmath>
#include <new>
#include <stdexcept>
#include <utility>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Functions.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>

namespace vss::math {

Result<Vector> exponentialSmooth(ConstVectorView values, Scalar alpha,
                                 Scalar initial, Limits limits) {
  if (!std::isfinite(alpha) || !std::isfinite(initial)) {
    return Result<Vector>::failure(ErrorCode::NonFiniteInput,
                                   "smoothing parameters must be finite");
  }
  if (alpha < 0.0 || alpha > 1.0) {
    return Result<Vector>::failure(ErrorCode::InvalidDomain,
                                   "smoothing alpha must be in [0,1]");
  }
  for (Index i = 0U; i < values.size(); ++i) {
    if (!std::isfinite(values.at(i))) {
      return Result<Vector>::failure(ErrorCode::NonFiniteInput,
                                     "smoothing input must be finite");
    }
  }
  if (values.size() > limits.elements ||
      values.size() > limits.bytes / sizeof(Scalar)) {
    return Result<Vector>::failure(ErrorCode::ResourceLimit,
                                   "smoothing output exceeds resource limits");
  }
  try {
    Vector output(values.size());
    Scalar state = initial;
    for (Index i = 0U; i < values.size(); ++i) {
      const Scalar observation = values.at(i);
      if (alpha == 1.0) {
        state = observation;
      } else if (alpha != 0.0) {
        state = std::lerp(state, observation, alpha);
      }
      if (!std::isfinite(state)) {
        return Result<Vector>::failure(
            ErrorCode::NonFiniteResult,
            "smoothed state is not representable as a finite scalar");
      }
      output.at(i) = state;
    }
    return Result<Vector>::success(std::move(output));
  } catch (const std::bad_alloc&) {
    return Result<Vector>::failure(ErrorCode::ResourceLimit,
                                   "smoothing output allocation failed");
  } catch (const std::length_error&) {
    return Result<Vector>::failure(ErrorCode::ResourceLimit,
                                   "smoothing output extent is unsupported");
  }
}

Result<Vector> differenceSeries(ConstVectorView values, Index lag,
                                Limits limits) {
  if (lag == 0U) {
    return Result<Vector>::failure(ErrorCode::InvalidDomain,
                                   "difference lag must be positive");
  }
  if (lag >= values.size()) {
    return Result<Vector>::failure(
        ErrorCode::InsufficientSamples,
        "difference lag must be smaller than the sample count");
  }
  for (Index i = 0U; i < values.size(); ++i) {
    if (!std::isfinite(values.at(i))) {
      return Result<Vector>::failure(ErrorCode::NonFiniteInput,
                                     "difference input must be finite");
    }
  }
  const Index outputSize = values.size() - lag;
  if (outputSize > limits.elements ||
      outputSize > limits.bytes / sizeof(Scalar)) {
    return Result<Vector>::failure(ErrorCode::ResourceLimit,
                                   "difference output exceeds resource limits");
  }
  try {
    Vector output(outputSize);
    for (Index i = 0U; i < outputSize; ++i) {
      const Scalar difference = values.at(i + lag) - values.at(i);
      if (!std::isfinite(difference)) {
        return Result<Vector>::failure(
            ErrorCode::NonFiniteResult,
            "difference is not representable as a finite scalar");
      }
      output.at(i) = difference;
    }
    return Result<Vector>::success(std::move(output));
  } catch (const std::bad_alloc&) {
    return Result<Vector>::failure(ErrorCode::ResourceLimit,
                                   "difference output allocation failed");
  } catch (const std::length_error&) {
    return Result<Vector>::failure(ErrorCode::ResourceLimit,
                                   "difference output extent is unsupported");
  }
}

} // namespace vss::math
