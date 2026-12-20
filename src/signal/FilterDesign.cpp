#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <numbers>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>
#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/signal/FilterDesign.hpp>
#include <vss/math/signal/Fourier.hpp>
#include <vss/math/signal/Spectral.hpp>
#include <vss/math/signal/Timing.hpp>

namespace vss::math::signal {
namespace {

template <class T> Result<T> fail(ErrorCode code, const char* message) {
  return Result<T>::failure(code, message);
}

bool checkedBytes(Index count, Index width, Index& bytes) {
  if (count > std::numeric_limits<Index>::max() / width) {
    return false;
  }
  bytes = count * width;
  return true;
}

void compensatedAdd(Scalar value, Scalar& sum, Scalar& correction) {
  const Scalar adjusted = value - correction;
  const Scalar next = sum + adjusted;
  correction = (next - sum) - adjusted;
  sum = next;
}

bool finite(Scalar value) { return std::isfinite(value); }

Scalar scaledDivide(Scalar numerator, Scalar positiveDenominator) {
  if (numerator == 0.0) {
    return 0.0;
  }
  int numeratorExponent = 0;
  int denominatorExponent = 0;
  const Scalar numeratorMantissa = std::frexp(numerator, &numeratorExponent);
  const Scalar denominatorMantissa =
      std::frexp(positiveDenominator, &denominatorExponent);
  return std::scalbn(numeratorMantissa / denominatorMantissa,
                     numeratorExponent - denominatorExponent);
}

} // namespace

Result<Vector> windowCoefficients(Index length, WindowKind kind,
                                  WindowConvention convention,
                                  Limits limits) try {
  if (length == 0U) {
    return Result<Vector>::failure(ErrorCode::InvalidExtent,
                                   "window length must be positive");
  }
  if (kind != WindowKind::hann && kind != WindowKind::hamming &&
      kind != WindowKind::blackman) {
    return Result<Vector>::failure(ErrorCode::InvalidDomain,
                                   "unsupported window kind or convention");
  }
  if (convention != WindowConvention::symmetric &&
      convention != WindowConvention::periodic) {
    return Result<Vector>::failure(ErrorCode::InvalidDomain,
                                   "unsupported window kind or convention");
  }
  if (length > limits.elements || length > limits.bytes / sizeof(Scalar)) {
    return Result<Vector>::failure(ErrorCode::ResourceLimit,
                                   "window exceeds configured storage limits");
  }
  Vector result(length);
  if (length == 1U) {
    result.at(0U) = 1.0;
    return Result<Vector>::success(std::move(result));
  }
  Index denominatorIndex = length;
  if (convention == WindowConvention::symmetric) {
    if (length > 1U) {
      denominatorIndex = length - 1U;
    } else {
      denominatorIndex = 1U;
    }
  }
  const auto denominator = static_cast<Scalar>(denominatorIndex);
  Scalar a0 = 0.0;
  Scalar a1 = 0.0;
  Scalar a2 = 0.0;
  switch (kind) {
  case WindowKind::hann:
    a0 = 0.5;
    a1 = 0.5;
    break;
  case WindowKind::hamming:
    a0 = 0.54;
    a1 = 0.46;
    break;
  case WindowKind::blackman:
    a0 = 0.42;
    a1 = 0.5;
    a2 = 0.08;
    break;
  }
  for (Index i = 0; i < length; ++i) {
    const Scalar phase =
        2.0 * std::numbers::pi_v<Scalar> * static_cast<Scalar>(i) / denominator;
    result.at(i) = a0 - (a1 * std::cos(phase)) + (a2 * std::cos(2.0 * phase));
  }
  return Result<Vector>::success(std::move(result));
} catch (const std::bad_alloc&) {
  return fail<Vector>(ErrorCode::ResourceLimit, "window allocation failed");
} catch (const std::length_error&) {
  return fail<Vector>(ErrorCode::ResourceLimit,
                      "window extent is not representable");
}

Result<Vector> designWindowedFIR(Index length, const BandSpec& band,
                                 ConstVectorView window, Limits limits) try {
  if (length == 0U || length % 2U == 0U) {
    return fail<Vector>(ErrorCode::InvalidExtent,
                        "FIR length must be positive and odd");
  }
  if (window.size() != length) {
    return fail<Vector>(ErrorCode::DimensionMismatch,
                        "window extent must equal the FIR length");
  }
  if (length > limits.elements || length > limits.bytes / sizeof(Scalar)) {
    return fail<Vector>(ErrorCode::ResourceLimit,
                        "FIR output exceeds configured storage limits");
  }
  if (!finite(band.low) || (band.high && !finite(*band.high))) {
    return fail<Vector>(ErrorCode::NonFiniteInput,
                        "band cutoffs must be finite");
  }
  for (Index i = 0U; i < length; ++i) {
    if (!finite(window.at(i))) {
      return fail<Vector>(ErrorCode::NonFiniteInput,
                          "window coefficients must be finite");
    }
  }

  Scalar referenceFrequency = 0.0;
  Scalar upperCutoff = 0.0;
  switch (band.kind) {
  case BandKind::low:
    if (band.high.has_value() || band.low <= 0.0 || band.low >= 0.5) {
      return fail<Vector>(ErrorCode::InvalidDomain,
                          "low-pass band requires one cutoff in (0, 1/2)");
    }
    break;
  case BandKind::high:
    if (band.high.has_value() || band.low <= 0.0 || band.low >= 0.5) {
      return fail<Vector>(ErrorCode::InvalidDomain,
                          "high-pass band requires one cutoff in (0, 1/2)");
    }
    referenceFrequency = 0.5;
    break;
  case BandKind::pass:
    if (!band.high.has_value()) {
      return fail<Vector>(ErrorCode::InvalidDomain,
                          "band-pass design requires an upper cutoff");
    }
    upperCutoff = band.high.value();
    if (band.low <= 0.0 || band.low >= upperCutoff || upperCutoff >= 0.5) {
      return fail<Vector>(
          ErrorCode::InvalidDomain,
          "band-pass cutoffs must satisfy 0 < low < high < 1/2");
    }
    referenceFrequency = 0.5 * (band.low + upperCutoff);
    break;
  default:
    return fail<Vector>(ErrorCode::InvalidDomain, "unsupported FIR band kind");
  }

  constexpr Scalar absTolerance = 1.0e-12;
  constexpr Scalar relTolerance = 1.0e-10;
  for (Index i = 0U; i < length / 2U; ++i) {
    const Scalar left = window.at(i);
    const Scalar right = window.at(length - 1U - i);
    const Scalar pairScale = std::max({1.0, std::abs(left), std::abs(right)});
    if (std::abs((left / pairScale) - (right / pairScale)) >
        (absTolerance / pairScale) + relTolerance) {
      return fail<Vector>(ErrorCode::InvalidDomain,
                          "FIR design requires a symmetric window");
    }
  }

  Vector taps(length);
  const auto lowpass = [](Scalar frequency, Scalar offset) {
    if (offset == 0.0) {
      return 2.0 * frequency;
    }
    const Scalar angle = 2.0 * std::numbers::pi_v<Scalar> * frequency * offset;
    return std::sin(angle) / (std::numbers::pi_v<Scalar> * offset);
  };
  const Index midpoint = length / 2U;
  Scalar tapScale = 0.0;
  for (Index i = 0U; i <= midpoint; ++i) {
    const Scalar offset =
        static_cast<Scalar>(i) - static_cast<Scalar>(midpoint);
    Scalar prototype = 0.0;
    switch (band.kind) {
    case BandKind::low:
      prototype = lowpass(band.low, offset);
      break;
    case BandKind::high:
      prototype = (i == midpoint ? 1.0 : 0.0) - lowpass(band.low, offset);
      break;
    case BandKind::pass:
      prototype = lowpass(upperCutoff, offset) - lowpass(band.low, offset);
      break;
    default:
      break;
    }
    const Scalar pairedWindow =
        i == midpoint
            ? window.at(i)
            : (0.5 * window.at(i)) + (0.5 * window.at(length - 1U - i));
    const Scalar tap = prototype * pairedWindow;
    if (!finite(tap)) {
      return fail<Vector>(ErrorCode::NonFiniteResult,
                          "FIR prototype produced an unrepresentable tap");
    }
    taps.at(i) = tap;
    taps.at(length - 1U - i) = tap;
    tapScale = std::max(tapScale, std::abs(tap));
  }
  if (tapScale == 0.0) {
    return fail<Vector>(ErrorCode::InvalidDomain,
                        "FIR window produced an all-zero tap vector");
  }

  Scalar gain = 0.0;
  Scalar gainCorrection = 0.0;
  Scalar absoluteSum = 0.0;
  Scalar absoluteCorrection = 0.0;
  for (Index i = 0U; i < length; ++i) {
    const Scalar scaledTap = taps.at(i) / tapScale;
    taps.at(i) = scaledTap;
    const Scalar offset =
        static_cast<Scalar>(i) - static_cast<Scalar>(midpoint);
    compensatedAdd(scaledTap * std::cos(2.0 * std::numbers::pi_v<Scalar> *
                                        referenceFrequency * offset),
                   gain, gainCorrection);
    compensatedAdd(std::abs(scaledTap), absoluteSum, absoluteCorrection);
  }
  if (std::abs(gain) <=
      64.0 * std::numeric_limits<Scalar>::epsilon() * absoluteSum) {
    return fail<Vector>(ErrorCode::InvalidDomain,
                        "FIR reference gain is numerically zero");
  }
  for (Index i = 0U; i < length; ++i) {
    const Scalar normalized = taps.at(i) / gain;
    if (!finite(normalized)) {
      return fail<Vector>(ErrorCode::NonFiniteResult,
                          "normalized FIR tap is not representable");
    }
    taps.at(i) = normalized;
  }
  return Result<Vector>::success(std::move(taps));
} catch (const std::bad_alloc&) {
  return fail<Vector>(ErrorCode::ResourceLimit, "FIR allocation failed");
} catch (const std::length_error&) {
  return fail<Vector>(ErrorCode::ResourceLimit,
                      "FIR extent is not representable");
}

Result<FilterResponse> estimateTransfer(const CrossSpectrum& inputOutput,
                                        Limits limits) try {
  const Index count = inputOutput.frequencies.size();
  if (inputOutput.cross.view().size() != count ||
      inputOutput.xx.size() != count || inputOutput.yy.size() != count) {
    return fail<FilterResponse>(
        ErrorCode::DimensionMismatch,
        "cross-spectrum arrays must have equal extents");
  }
  if (count > std::numeric_limits<Index>::max() / 2U) {
    return fail<FilterResponse>(ErrorCode::ResourceLimit,
                                "transfer output element count overflows");
  }
  const Index outputElements = 2U * count;
  Index outputBytes = 0U;
  Index complexBytes = 0U;
  Index totalBytes = 0U;
  if (outputElements > limits.elements ||
      !checkedBytes(count, sizeof(Scalar), outputBytes) ||
      !checkedBytes(count, sizeof(Complex), complexBytes) ||
      complexBytes > (std::numeric_limits<Index>::max() - outputBytes) / 2U) {
    return fail<FilterResponse>(ErrorCode::ResourceLimit,
                                "transfer output exceeds configured limits");
  }
  totalBytes = outputBytes + (2U * complexBytes);
  if (totalBytes > limits.bytes) {
    return fail<FilterResponse>(
        ErrorCode::ResourceLimit,
        "transfer output exceeds configured byte limit");
  }

  Vector angularFrequency(count);
  std::vector<Complex> stagedResponse;
  stagedResponse.reserve(count);
  Scalar previousFrequency = -std::numeric_limits<Scalar>::infinity();
  for (Index i = 0U; i < count; ++i) {
    const Scalar frequency = inputOutput.frequencies.at(i);
    const Scalar inputPower = inputOutput.xx.at(i);
    const Scalar outputPower = inputOutput.yy.at(i);
    const Complex cross = inputOutput.cross.view()[i];
    if (!finite(frequency) || !finite(inputPower) || !finite(outputPower) ||
        !finite(cross.real()) || !finite(cross.imag())) {
      return fail<FilterResponse>(ErrorCode::NonFiniteInput,
                                  "cross-spectrum entries must be finite");
    }
    if ((i > 0U && !(frequency > previousFrequency)) || inputPower < 0.0 ||
        outputPower < 0.0 || inputPower == 0.0) {
      return fail<FilterResponse>(
          ErrorCode::InvalidDomain,
          "frequency grid or spectral power is invalid");
    }
    previousFrequency = frequency;
    const Scalar omega = 2.0 * std::numbers::pi_v<Scalar> * frequency;
    if (!finite(omega)) {
      return fail<FilterResponse>(ErrorCode::NonFiniteResult,
                                  "angular frequency is not representable");
    }
    const Complex transfer{scaledDivide(cross.real(), inputPower),
                           scaledDivide(cross.imag(), inputPower)};
    if (!finite(transfer.real()) || !finite(transfer.imag())) {
      return fail<FilterResponse>(ErrorCode::NonFiniteResult,
                                  "transfer coefficient is not representable");
    }
    angularFrequency.at(i) = omega;
    stagedResponse.push_back(transfer);
  }
  auto response = Array<Complex>::copy(std::span<const Complex>{stagedResponse},
                                       {.elements = count,
                                        .bytes = complexBytes,
                                        .evaluations = limits.evaluations});
  if (!response.hasValue()) {
    return fail<FilterResponse>(response.status().code(),
                                "transfer response storage exceeds limits");
  }
  return Result<FilterResponse>::success(
      FilterResponse{.angular_frequency = std::move(angularFrequency),
                     .response = std::move(response).value()});
} catch (const std::bad_alloc&) {
  return fail<FilterResponse>(ErrorCode::ResourceLimit,
                              "transfer estimation allocation failed");
} catch (const std::length_error&) {
  return fail<FilterResponse>(ErrorCode::ResourceLimit,
                              "transfer extent is not representable");
}

} // namespace vss::math::signal
