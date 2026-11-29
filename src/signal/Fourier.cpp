#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <new>
#include <numbers>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/signal/Fourier.hpp>

namespace vss::math::signal {
namespace {

using Wide = long double;

template <class T> Result<T> failure(ErrorCode code, const char* message) {
  return Result<T>::failure(code, message);
}

bool finite(Complex value) {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

bool isPowerOfTwo(Extent value) {
  return value != 0U && (value & (value - 1U)) == 0U;
}

Extent multiplyModulo(Extent left, Extent right, Extent modulus) {
  Extent result = 0U;
  left %= modulus;
  while (right != 0U) {
    if ((right & 1U) != 0U) {
      result =
          result >= modulus - left ? result - (modulus - left) : result + left;
    }
    right >>= 1U;
    if (right != 0U) {
      left = left >= modulus - left ? left - (modulus - left) : left + left;
    }
  }
  return result;
}

Wide chirpAngle(Extent index, Extent length) {
  const Extent modulus = 2U * length;
  const Extent square = multiplyModulo(index, index, modulus);
  return std::numbers::pi_v<Wide> * static_cast<Wide>(square) /
         static_cast<Wide>(length);
}

Complex unitPhase(Wide angle) {
  return {static_cast<Scalar>(std::cos(angle)),
          static_cast<Scalar>(std::sin(angle))};
}

void radixTwo(std::vector<Complex>& values, bool inverse) {
  const Extent length = values.size();
  for (Extent i = 1U, j = 0U; i < length; ++i) {
    Extent bit = length >> 1U;
    while ((j & bit) != 0U) {
      j ^= bit;
      bit >>= 1U;
    }
    j ^= bit;
    if (i < j) {
      std::swap(values[i], values[j]);
    }
  }

  const Scalar sign = inverse ? 1.0 : -1.0;
  for (Extent width = 2U; width <= length;) {
    const Extent half = width / 2U;
    for (Extent offset = 0U; offset < half; ++offset) {
      const Wide angle = sign * 2.0L * std::numbers::pi_v<Wide> *
                         static_cast<Wide>(offset) / static_cast<Wide>(width);
      const Complex phase = unitPhase(angle);
      for (Extent block = 0U; block < length; block += width) {
        const Complex even = values[block + offset];
        const Complex odd = phase * values[block + offset + half];
        values[block + offset] = even + odd;
        values[block + offset + half] = even - odd;
      }
    }
    if (width == length) {
      break;
    }
    width *= 2U;
  }
  if (inverse) {
    const Scalar scale = 1.0 / static_cast<Scalar>(length);
    for (Complex& value : values) {
      value *= scale;
    }
  }
}

bool paddedExtent(Extent length, Extent& padded) {
  const Extent maximum = std::numeric_limits<Extent>::max();
  if (length == 0U || length - 1U > maximum - length) {
    return false;
  }
  const Extent required = length + (length - 1U);
  padded = 1U;
  while (padded < required) {
    if (padded > maximum / 2U) {
      return false;
    }
    padded *= 2U;
  }
  return true;
}

bool resourcePreflight(Extent length, Extent padded, Limits limits,
                       Extent extraComplex = 0U, Extent extraScalars = 0U) {
  if (length > limits.elements || padded > limits.elements) {
    return false;
  }
  if (padded > std::numeric_limits<Extent>::max() / 2U) {
    return false;
  }
  Extent peakComplex = std::max(2U * padded, 2U * length);
  if (extraComplex > std::numeric_limits<Extent>::max() - peakComplex) {
    return false;
  }
  peakComplex += extraComplex;
  if (peakComplex > limits.bytes / sizeof(Complex)) {
    return false;
  }
  const Extent complexBytes = peakComplex * sizeof(Complex);
  if (extraScalars >
      (std::numeric_limits<Extent>::max() - complexBytes) / sizeof(Scalar)) {
    return false;
  }
  return complexBytes + extraScalars * sizeof(Scalar) <= limits.bytes;
}

template <class Input> Complex sampleAt(const Input& input, Extent index) {
  if constexpr (std::is_same_v<std::remove_cvref_t<decltype(input[index])>,
                               Complex>) {
    return input[index];
  } else {
    return {input[index], 0.0};
  }
}

template <class Input>
Result<ComplexVector> transform(Input input, bool inverse, Limits limits) {
  const Extent length = input.size();
  if (length == 0U) {
    return failure<ComplexVector>(ErrorCode::InsufficientSamples,
                                  "Fourier transform requires samples");
  }

  Scalar maximumComponent = 0.0;
  for (Extent i = 0U; i < length; ++i) {
    const Complex value = sampleAt(input, i);
    if (!finite(value)) {
      return failure<ComplexVector>(
          ErrorCode::NonFiniteInput,
          "Fourier input contains a non-finite value");
    }
    maximumComponent = std::max(
        {maximumComponent, std::abs(value.real()), std::abs(value.imag())});
  }

  Extent padded = length;
  if (!isPowerOfTwo(length) && !paddedExtent(length, padded)) {
    return failure<ComplexVector>(
        ErrorCode::ResourceLimit,
        "Bluestein padded extent is not representable");
  }
  if (!resourcePreflight(length, padded, limits)) {
    return failure<ComplexVector>(
        ErrorCode::ResourceLimit,
        "Fourier workspace exceeds configured limits");
  }

  int exponent = 0;
  if (maximumComponent != 0.0) {
    static_cast<void>(std::frexp(maximumComponent, &exponent));
  }
  const Scalar sign = inverse ? 1.0 : -1.0;
  std::vector<Complex> output(padded);
  for (Extent i = 0U; i < length; ++i) {
    Complex value = sampleAt(input, i);
    value = {std::scalbn(value.real(), -exponent),
             std::scalbn(value.imag(), -exponent)};
    if (!isPowerOfTwo(length)) {
      const Complex chirp = unitPhase(sign * chirpAngle(i, length));
      value *= chirp;
    }
    output[i] = value;
  }

  if (isPowerOfTwo(length)) {
    radixTwo(output, inverse);
  } else {
    std::vector<Complex> kernel(padded);
    for (Extent i = 0U; i < length; ++i) {
      const Complex chirp = unitPhase(-sign * chirpAngle(i, length));
      kernel[i] = chirp;
      if (i != 0U) {
        kernel[padded - i] = chirp;
      }
    }
    radixTwo(output, false);
    radixTwo(kernel, false);
    for (Extent i = 0U; i < padded; ++i) {
      output[i] *= kernel[i];
    }
    radixTwo(output, true);
    for (Extent i = 0U; i < length; ++i) {
      output[i] *= unitPhase(sign * chirpAngle(i, length));
    }
    std::vector<Complex>().swap(kernel);
    output.resize(length);
  }

  const Scalar inverseScale = inverse && !isPowerOfTwo(length)
                                  ? 1.0 / static_cast<Scalar>(length)
                                  : 1.0;
  for (Extent i = 0U; i < length; ++i) {
    const Complex value{std::scalbn(output[i].real() * inverseScale, exponent),
                        std::scalbn(output[i].imag() * inverseScale, exponent)};
    if (!finite(value)) {
      return failure<ComplexVector>(
          ErrorCode::NonFiniteResult,
          "Fourier result is outside the finite range");
    }
    output[i] = value;
  }
  try {
    return ComplexVector::copy(output, {.elements = limits.elements,
                                        .bytes = limits.bytes,
                                        .evaluations = limits.evaluations});
  } catch (const std::bad_alloc&) {
    return failure<ComplexVector>(ErrorCode::ResourceLimit,
                                  "Fourier output allocation failed");
  }
}

} // namespace

Result<ComplexVector> fft(ComplexVectorView samples, Limits limits) {
  return transform(samples, false, limits);
}

Result<ComplexVector> ifft(ComplexVectorView coefficients, Limits limits) {
  return transform(coefficients, true, limits);
}

Result<ComplexVector> rfft(std::span<const Scalar> samples, Limits limits) {
  if (samples.empty()) {
    return failure<ComplexVector>(ErrorCode::InsufficientSamples,
                                  "Fourier transform requires samples");
  }
  const auto transformed = transform(samples, false, limits);
  if (!transformed) {
    return failure<ComplexVector>(transformed.status().code(),
                                  transformed.status().message().data());
  }
  const Extent packedSize = samples.size() / 2U + 1U;
  try {
    return ComplexVector::copy(transformed.value().view().first(packedSize),
                               {.elements = limits.elements,
                                .bytes = limits.bytes,
                                .evaluations = limits.evaluations});
  } catch (const std::bad_alloc&) {
    return failure<ComplexVector>(ErrorCode::ResourceLimit,
                                  "real Fourier output allocation failed");
  }
}

Result<Vector> irfft(ComplexVectorView bins, Index length, Limits limits) {
  if (length == 0U) {
    return failure<Vector>(ErrorCode::InsufficientSamples,
                           "inverse Fourier length must be positive");
  }
  const Extent packedSize = length / 2U + 1U;
  if (bins.size() != packedSize) {
    return failure<Vector>(ErrorCode::DimensionMismatch,
                           "packed spectrum does not match requested length");
  }
  Scalar scale = 0.0;
  for (const Complex value : bins) {
    if (!finite(value)) {
      return failure<Vector>(ErrorCode::NonFiniteInput,
                             "packed spectrum contains a non-finite value");
    }
    scale = std::max({scale, std::abs(value.real()), std::abs(value.imag())});
  }
  const Wide endpointTolerance =
      64.0L * static_cast<Wide>(std::numeric_limits<Scalar>::epsilon()) *
      static_cast<Wide>(scale);
  if (std::abs(static_cast<Wide>(bins.front().imag())) > endpointTolerance ||
      ((length % 2U) == 0U &&
       std::abs(static_cast<Wide>(bins.back().imag())) > endpointTolerance)) {
    return failure<Vector>(ErrorCode::InvalidDomain,
                           "DC and Nyquist coefficients must be real");
  }

  Extent padded = length;
  if (!isPowerOfTwo(length) && !paddedExtent(length, padded)) {
    return failure<Vector>(ErrorCode::ResourceLimit,
                           "Bluestein padded extent is not representable");
  }
  if (!resourcePreflight(length, padded, limits, length, length)) {
    return failure<Vector>(ErrorCode::ResourceLimit,
                           "Fourier workspace exceeds configured limits");
  }

  std::vector<Complex> full(length);
  std::copy(bins.begin(), bins.end(), full.begin());
  full[0U] = {full[0U].real(), 0.0};
  const Extent mirrorEnd = (length % 2U) == 0U ? packedSize - 1U : packedSize;
  for (Extent k = 1U; k < mirrorEnd; ++k) {
    full[length - k] = std::conj(full[k]);
  }
  if ((length % 2U) == 0U) {
    full[length / 2U] = {full[length / 2U].real(), 0.0};
  }
  const auto inverse = transform(ComplexVectorView{full}, true, limits);
  if (!inverse) {
    return failure<Vector>(inverse.status().code(),
                           inverse.status().message().data());
  }
  Vector result(length);
  for (Extent i = 0U; i < length; ++i) {
    result.at(i) = inverse.value().view()[i].real();
  }
  return Result<Vector>::success(std::move(result));
}

} // namespace vss::math::signal
