#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <new>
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
#include <vss/math/linear/Complex.hpp>
#include <vss/math/signal/Fourier.hpp>
#include <vss/math/signal/TimeFrequency.hpp>

namespace vss::math::signal {
namespace {

using Wide = long double;

template <class T> Result<T> failure(ErrorCode code, const char* message) {
  return Result<T>::failure(code, message);
}

bool finite(Scalar value) { return std::isfinite(value); }

bool finite(Complex value) {
  return finite(value.real()) && finite(value.imag());
}

bool checkedAdd(Extent left, Extent right, Extent& result) {
  if (right > std::numeric_limits<Extent>::max() - left) {
    return false;
  }
  result = left + right;
  return true;
}

bool checkedMultiply(Extent left, Extent right, Extent& result) {
  if (left != 0U && right > std::numeric_limits<Extent>::max() / left) {
    return false;
  }
  result = left * right;
  return true;
}

bool addBytes(Extent count, Extent elementBytes, Extent& total) {
  Extent bytes = 0U;
  return checkedMultiply(count, elementBytes, bytes) &&
         checkedAdd(total, bytes, total);
}

bool isPowerOfTwo(Extent value) {
  return value != 0U && (value & (value - 1U)) == 0U;
}

bool transformPadding(Extent length, Extent& padded) {
  if (isPowerOfTwo(length)) {
    padded = length;
    return true;
  }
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

bool validExtension(Extension extension) {
  return extension == Extension::zero || extension == Extension::reject;
}

bool supportedParameters(ConstVectorView window, Index hop, Index fftLength,
                         Extension extension, ErrorCode& code,
                         const char*& message) {
  if (window.empty() || hop == 0U || fftLength < window.size()) {
    code = ErrorCode::InvalidDomain;
    message = "frame window, hop, or FFT length is invalid";
    return false;
  }
  if (!validExtension(extension)) {
    code = ErrorCode::InvalidDomain;
    message = "frame extension mode is not supported by C083";
    return false;
  }
  bool hasNonzero = false;
  for (Extent i = 0U; i < window.size(); ++i) {
    const Scalar value = window.at(i);
    if (!finite(value)) {
      code = ErrorCode::NonFiniteInput;
      message = "analysis window contains a non-finite value";
      return false;
    }
    hasNonzero = hasNonzero || value != 0.0;
  }
  if (!hasNonzero) {
    code = ErrorCode::InvalidDomain;
    message = "analysis window must contain a nonzero coefficient";
    return false;
  }
  return true;
}

bool expectedFrameCount(Extent length, Extent window, Extent hop,
                        Extension extension, Extent& count) {
  if (length == 0U) {
    count = 0U;
    return true;
  }
  if (extension == Extension::zero) {
    count = 1U + (length - 1U) / hop;
    return true;
  }
  if (length < window) {
    count = 0U;
    return true;
  }
  count = 1U + (length - window) / hop;
  return true;
}

bool frameStart(Extent frame, Extent hop, Extent& start) {
  return checkedMultiply(frame, hop, start);
}

bool frameStorageBytes(Extent frameElements, Extent frameBytes,
                       Extent windowLength, Extent fftLength,
                       Extent paddedLength, Extent& computePeak,
                       Extent& copyPeak) {
  Extent windowBytes = 0U;
  Extent inputBytes = 0U;
  Extent fftBytes = 0U;
  Extent stagedBytes = 0U;
  if (!checkedMultiply(windowLength, sizeof(Scalar), windowBytes) ||
      !checkedMultiply(fftLength, sizeof(Complex), inputBytes) ||
      !checkedMultiply(frameElements, sizeof(Complex), stagedBytes) ||
      paddedLength > std::numeric_limits<Extent>::max() / 2U ||
      !checkedMultiply(2U * paddedLength, sizeof(Complex), fftBytes)) {
    return false;
  }
  computePeak = stagedBytes;
  if (!checkedAdd(computePeak, windowBytes, computePeak) ||
      !checkedAdd(computePeak, inputBytes, computePeak) ||
      !checkedAdd(computePeak, fftBytes, computePeak)) {
    return false;
  }
  copyPeak = stagedBytes;
  return checkedAdd(copyPeak, frameBytes, copyPeak) &&
         checkedAdd(copyPeak, windowBytes, copyPeak);
}

struct Overlap final {
  int exponent = std::numeric_limits<int>::min();
  Wide numerator = 0.0L;
  Wide numeratorCorrection = 0.0L;
  Wide denominator = 0.0L;
  Wide denominatorCorrection = 0.0L;
};

void compensatedAdd(Wide value, Wide& sum, Wide& correction) {
  const Wide next = sum + value;
  if (std::abs(sum) >= std::abs(value)) {
    correction += (sum - next) + value;
  } else {
    correction += (value - next) + sum;
  }
  sum = next;
}

} // namespace

namespace {

Result<FrameSpectrum> stftImpl(ConstVectorView samples, const FrameSpec& spec,
                               Limits limits) {
  ErrorCode parameterError = ErrorCode::InvalidDomain;
  const char* parameterMessage = "invalid frame policy";
  if (!supportedParameters(spec.window, spec.hop, spec.fft_length,
                           spec.extension, parameterError, parameterMessage)) {
    return failure<FrameSpectrum>(parameterError, parameterMessage);
  }
  for (Extent i = 0U; i < samples.size(); ++i) {
    if (!finite(samples.at(i))) {
      return failure<FrameSpectrum>(ErrorCode::NonFiniteInput,
                                    "input contains a non-finite sample");
    }
  }

  Extent frameCount = 0U;
  Extent frameElements = 0U;
  Extent paddedLength = 0U;
  if (!expectedFrameCount(samples.size(), spec.window.size(), spec.hop,
                          spec.extension, frameCount) ||
      !checkedMultiply(frameCount, spec.fft_length, frameElements) ||
      !transformPadding(spec.fft_length, paddedLength)) {
    return failure<FrameSpectrum>(ErrorCode::ResourceLimit,
                                  "frame dimensions are not representable");
  }
  if (frameElements > limits.elements) {
    return failure<FrameSpectrum>(ErrorCode::ResourceLimit,
                                  "frame matrix exceeds element limits");
  }
  Extent frameBytes = 0U;
  Extent computePeak = 0U;
  Extent copyPeak = 0U;
  if (!checkedMultiply(frameElements, sizeof(Complex), frameBytes) ||
      !frameStorageBytes(frameElements, frameBytes, spec.window.size(),
                         spec.fft_length, paddedLength, computePeak,
                         copyPeak) ||
      std::max(computePeak, copyPeak) > limits.bytes) {
    return failure<FrameSpectrum>(
        ErrorCode::ResourceLimit,
        "frame output and FFT workspace exceed limits");
  }

  std::vector<Complex> staged;
  staged.reserve(frameElements);
  Vector windowCopy(spec.window.size());
  for (Extent i = 0U; i < spec.window.size(); ++i) {
    windowCopy.at(i) = spec.window.at(i);
  }
  Extent externalBytes = 0U;
  if (!addBytes(frameElements, sizeof(Complex), externalBytes) ||
      !addBytes(spec.window.size(), sizeof(Scalar), externalBytes) ||
      !addBytes(spec.fft_length, sizeof(Complex), externalBytes) ||
      externalBytes > limits.bytes) {
    return failure<FrameSpectrum>(ErrorCode::ResourceLimit,
                                  "frame scratch exceeds configured limits");
  }
  const Limits transformLimits{.elements = limits.elements,
                               .bytes = limits.bytes - externalBytes,
                               .evaluations = limits.evaluations};
  {
    std::vector<Complex> frameInput(spec.fft_length, Complex{});
    for (Extent frame = 0U; frame < frameCount; ++frame) {
      Extent start = 0U;
      if (!frameStart(frame, spec.hop, start) || start >= samples.size()) {
        return failure<FrameSpectrum>(ErrorCode::ResourceLimit,
                                      "frame start is not representable");
      }
      std::fill(frameInput.begin(), frameInput.end(), Complex{});
      const Extent active =
          std::min(spec.window.size(), samples.size() - start);
      for (Extent j = 0U; j < active; ++j) {
        const Wide product = static_cast<Wide>(samples.at(start + j)) *
                             static_cast<Wide>(spec.window.at(j));
        if (!std::isfinite(product) ||
            std::abs(product) >
                static_cast<Wide>(std::numeric_limits<Scalar>::max())) {
          return failure<FrameSpectrum>(
              ErrorCode::NonFiniteResult,
              "windowed frame sample is outside the representable range");
        }
        frameInput[j] = {static_cast<Scalar>(product), 0.0};
      }
      const auto transformed =
          fft(ComplexVectorView{frameInput}, transformLimits);
      if (!transformed) {
        return failure<FrameSpectrum>(transformed.status().code(),
                                      "frame Fourier transform failed");
      }
      const auto row = transformed.value().view();
      staged.insert(staged.end(), row.begin(), row.end());
    }
  }

  auto owned = Array<Complex>::copy(staged, limits);
  if (!owned) {
    return failure<FrameSpectrum>(owned.status().code(),
                                  "frame coefficient storage failed");
  }
  return Result<FrameSpectrum>::success(FrameSpectrum{
      .frames = linear::ComplexMatrix{.rows = frameCount,
                                      .columns = spec.fft_length,
                                      .values = std::move(owned).value()},
      .window = std::move(windowCopy),
      .hop = spec.hop,
      .fft_length = spec.fft_length,
      .original_length = samples.size(),
      .extension = spec.extension});
}

Result<Vector> istftImpl(const FrameSpectrum& spectrum, Limits limits) {
  const Extent fftLength = spectrum.fft_length;
  const Extent windowLength = spectrum.window.size();
  if (fftLength == 0U || windowLength == 0U || spectrum.hop == 0U ||
      fftLength < windowLength || !validExtension(spectrum.extension)) {
    return failure<Vector>(ErrorCode::InvalidDomain,
                           "saved frame metadata is invalid");
  }
  Extent storedElements = 0U;
  if (spectrum.frames.columns != fftLength ||
      !checkedMultiply(spectrum.frames.rows, spectrum.frames.columns,
                       storedElements) ||
      storedElements != spectrum.frames.values.view().size()) {
    return failure<Vector>(ErrorCode::DimensionMismatch,
                           "saved frame matrix has inconsistent extents");
  }
  Extent expectedCount = 0U;
  if (!expectedFrameCount(spectrum.original_length, windowLength, spectrum.hop,
                          spectrum.extension, expectedCount) ||
      expectedCount != spectrum.frames.rows) {
    return failure<Vector>(ErrorCode::DimensionMismatch,
                           "saved frame count does not match its metadata");
  }
  bool hasNonzeroWindow = false;
  for (Extent i = 0U; i < windowLength; ++i) {
    const Scalar value = spectrum.window.at(i);
    if (!finite(value)) {
      return failure<Vector>(ErrorCode::NonFiniteInput,
                             "saved analysis window is non-finite");
    }
    hasNonzeroWindow = hasNonzeroWindow || value != 0.0;
  }
  if (!hasNonzeroWindow) {
    return failure<Vector>(ErrorCode::InvalidDomain,
                           "saved analysis window is identically zero");
  }
  const auto coefficients = spectrum.frames.values.view();
  for (const Complex value : coefficients) {
    if (!finite(value)) {
      return failure<Vector>(ErrorCode::NonFiniteInput,
                             "saved frame contains a non-finite coefficient");
    }
  }
  for (Extent frame = 0U; frame < spectrum.frames.rows; ++frame) {
    const Extent rowStart = frame * fftLength;
    Scalar scale = 0.0;
    for (Extent bin = 0U; bin < fftLength; ++bin) {
      const Complex value = coefficients[rowStart + bin];
      scale = std::max({scale, std::abs(value.real()), std::abs(value.imag())});
    }
    const Wide tolerance = 64.0L * std::numeric_limits<Scalar>::epsilon() *
                           static_cast<Wide>(scale);
    for (Extent bin = 0U; bin < fftLength; ++bin) {
      const Complex value = coefficients[rowStart + bin];
      const Complex partner =
          std::conj(coefficients[rowStart + ((fftLength - bin) % fftLength)]);
      if (std::abs(static_cast<Wide>(value.real()) - partner.real()) >
              tolerance ||
          std::abs(static_cast<Wide>(value.imag()) - partner.imag()) >
              tolerance) {
        return failure<Vector>(ErrorCode::InvalidDomain,
                               "saved frame is not real-spectrum symmetric");
      }
    }
  }

  if (spectrum.original_length == 0U) {
    return Result<Vector>::success(Vector{});
  }
  Extent outputBytes = 0U;
  Extent overlapBytes = 0U;
  Extent fixedBytes = 0U;
  Extent paddedLength = 0U;
  if (spectrum.original_length > limits.elements ||
      !checkedMultiply(spectrum.original_length, sizeof(Scalar), outputBytes) ||
      !checkedMultiply(spectrum.original_length, sizeof(Overlap),
                       overlapBytes) ||
      !checkedAdd(outputBytes, overlapBytes, fixedBytes) ||
      !transformPadding(fftLength, paddedLength) || fixedBytes > limits.bytes) {
    return failure<Vector>(ErrorCode::ResourceLimit,
                           "inverse output and overlap state exceed limits");
  }

  std::vector<Overlap> overlap(spectrum.original_length);
  for (Extent frame = 0U; frame < spectrum.frames.rows; ++frame) {
    Extent start = 0U;
    if (!frameStart(frame, spectrum.hop, start) ||
        start >= spectrum.original_length) {
      return failure<Vector>(ErrorCode::ResourceLimit,
                             "saved frame start is not representable");
    }
    const Extent active =
        std::min(windowLength, spectrum.original_length - start);
    for (Extent j = 0U; j < active; ++j) {
      const Scalar weight = spectrum.window.at(j);
      if (weight == 0.0) {
        continue;
      }
      int exponent = 0;
      static_cast<void>(std::frexp(std::abs(weight), &exponent));
      overlap[start + j].exponent =
          std::max(overlap[start + j].exponent, exponent);
    }
  }
  for (const Overlap& value : overlap) {
    if (value.exponent == std::numeric_limits<int>::min()) {
      return failure<Vector>(ErrorCode::InvalidDomain,
                             "frame grid leaves an output sample uncovered");
    }
  }

  Extent fftWorkspaceBytes = 0U;
  if (paddedLength > std::numeric_limits<Extent>::max() / 2U ||
      !checkedMultiply(2U * paddedLength, sizeof(Complex), fftWorkspaceBytes) ||
      fftWorkspaceBytes > limits.bytes - fixedBytes) {
    return failure<Vector>(ErrorCode::ResourceLimit,
                           "inverse Fourier workspace exceeds limits");
  }
  const Limits transformLimits{.elements = limits.elements,
                               .bytes = limits.bytes - fixedBytes,
                               .evaluations = limits.evaluations};
  Vector result(spectrum.original_length);
  for (Extent frame = 0U; frame < spectrum.frames.rows; ++frame) {
    const Extent rowStart = frame * fftLength;
    const auto row = coefficients.subspan(rowStart, fftLength);
    const auto time = ifft(row, transformLimits);
    if (!time) {
      return failure<Vector>(time.status().code(),
                             "inverse frame Fourier transform failed");
    }
    const Extent start = frame * spectrum.hop;
    const Extent active =
        std::min(windowLength, spectrum.original_length - start);
    const auto timeValues = time.value().view();
    for (Extent j = 0U; j < active; ++j) {
      const Extent index = start + j;
      const int exponent = overlap[index].exponent;
      const Scalar weight = spectrum.window.at(j);
      if (weight == 0.0) {
        continue;
      }
      const Scalar scaledWeight = std::scalbn(weight, -exponent);
      const Wide scaledFrame =
          std::scalbn(static_cast<Wide>(timeValues[j].real()), -exponent);
      const Wide numerator = scaledFrame * scaledWeight;
      const Wide denominator = static_cast<Wide>(scaledWeight) * scaledWeight;
      if (!std::isfinite(numerator) || !std::isfinite(denominator)) {
        return failure<Vector>(ErrorCode::NonFiniteResult,
                               "scaled overlap accumulation is not finite");
      }
      compensatedAdd(numerator, overlap[index].numerator,
                     overlap[index].numeratorCorrection);
      compensatedAdd(denominator, overlap[index].denominator,
                     overlap[index].denominatorCorrection);
    }
  }
  for (Extent i = 0U; i < spectrum.original_length; ++i) {
    const Wide numerator =
        overlap[i].numerator + overlap[i].numeratorCorrection;
    const Wide denominator =
        overlap[i].denominator + overlap[i].denominatorCorrection;
    if (!(denominator > 0.0L)) {
      return failure<Vector>(ErrorCode::InvalidDomain,
                             "overlap weights do not cover an output sample");
    }
    const Wide value = numerator / denominator;
    if (!std::isfinite(value) ||
        std::abs(value) >
            static_cast<Wide>(std::numeric_limits<Scalar>::max())) {
      return failure<Vector>(ErrorCode::NonFiniteResult,
                             "reconstructed sample is not representable");
    }
    result.at(i) = static_cast<Scalar>(value);
  }
  return Result<Vector>::success(std::move(result));
}

} // namespace

Result<FrameSpectrum> stft(ConstVectorView samples, const FrameSpec& spec,
                           Limits limits) {
  try {
    return stftImpl(samples, spec, limits);
  } catch (const std::bad_alloc&) {
    return failure<FrameSpectrum>(ErrorCode::ResourceLimit,
                                  "STFT allocation failed");
  } catch (const std::length_error&) {
    return failure<FrameSpectrum>(ErrorCode::ResourceLimit,
                                  "STFT extent is not allocatable");
  }
}

Result<Vector> istft(const FrameSpectrum& spectrum, Limits limits) {
  try {
    return istftImpl(spectrum, limits);
  } catch (const std::bad_alloc&) {
    return failure<Vector>(ErrorCode::ResourceLimit,
                           "inverse STFT allocation failed");
  } catch (const std::length_error&) {
    return failure<Vector>(ErrorCode::ResourceLimit,
                           "inverse STFT extent is not allocatable");
  }
}

} // namespace vss::math::signal
