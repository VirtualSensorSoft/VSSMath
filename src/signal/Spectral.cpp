#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/signal/Fourier.hpp>
#include <vss/math/signal/Spectral.hpp>

namespace vss::math::signal {
namespace {

using Wide = long double;
using WindowView = ConstVectorView;

template <class T> Result<T> failure(ErrorCode code, const char* message) {
  return Result<T>::failure(code, message);
}

template <class T> Result<T> failure(ErrorCode code, std::string message) {
  return Result<T>::failure(code, std::move(message));
}

bool validSide(SpectrumSide side) {
  return side == SpectrumSide::one || side == SpectrumSide::two;
}

bool validDetrend(Detrend detrend) {
  return detrend == Detrend::none || detrend == Detrend::constant ||
         detrend == Detrend::linear;
}

bool isPowerOfTwo(Extent value) {
  return value != 0U && (value & (value - 1U)) == 0U;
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

struct WindowSummary final {
  Scalar gain{};
  Wide normalizedEnergy{};
  Scalar windowScale{};
  std::optional<Scalar> bandwidth;
};

bool representable(Wide mantissa, int exponent, Scalar& result) {
  if (!std::isfinite(mantissa)) {
    return false;
  }
  const Wide value = std::scalbn(mantissa, exponent);
  if (!std::isfinite(value) ||
      std::abs(value) > static_cast<Wide>(std::numeric_limits<Scalar>::max())) {
    return false;
  }
  result = static_cast<Scalar>(value);
  return std::isfinite(result);
}

bool productToScalar(Wide left, Wide right, Scalar& result) {
  if (left == 0.0L || right == 0.0L) {
    result = std::copysign(0.0, static_cast<Scalar>(left * right));
    return true;
  }
  int leftExponent = 0;
  int rightExponent = 0;
  const Wide leftMantissa = std::frexp(left, &leftExponent);
  const Wide rightMantissa = std::frexp(right, &rightExponent);
  return representable(leftMantissa * rightMantissa,
                       leftExponent + rightExponent, result);
}

Result<WindowSummary> summarizeWindow(WindowView window, Scalar samplingRate) {
  Scalar scale = 0.0;
  for (Index i = 0U; i < window.size(); ++i) {
    const Scalar value = window.at(i);
    if (!std::isfinite(value)) {
      return failure<WindowSummary>(ErrorCode::NonFiniteInput,
                                    "window contains a non-finite value");
    }
    scale = std::max(scale, std::abs(value));
  }
  if (scale == 0.0) {
    return failure<WindowSummary>(ErrorCode::InvalidDomain,
                                  "window energy must be positive");
  }

  Wide energy = 0.0L;
  Wide sum = 0.0L;
  const Wide wideScale = static_cast<Wide>(scale);
  for (Index i = 0U; i < window.size(); ++i) {
    const Wide normalized = static_cast<Wide>(window.at(i)) / wideScale;
    energy += normalized * normalized;
    sum += normalized;
  }
  if (!(energy > 0.0L) || !std::isfinite(energy)) {
    return failure<WindowSummary>(ErrorCode::NonFiniteResult,
                                  "window energy is not representable");
  }

  Scalar gain = 0.0;
  if (!productToScalar(wideScale, sum / static_cast<Wide>(window.size()),
                       gain)) {
    return failure<WindowSummary>(ErrorCode::NonFiniteResult,
                                  "window gain is not representable");
  }

  std::optional<Scalar> bandwidth;
  if (sum != 0.0L) {
    int rateExponent = 0;
    int energyExponent = 0;
    int sumExponent = 0;
    const Wide rateMantissa =
        std::frexp(static_cast<Wide>(samplingRate), &rateExponent);
    const Wide energyMantissa = std::frexp(energy, &energyExponent);
    const Wide sumMantissa = std::frexp(sum, &sumExponent);
    Scalar value = 0.0;
    if (!representable(
            rateMantissa * energyMantissa / (sumMantissa * sumMantissa),
            rateExponent + energyExponent - (2 * sumExponent), value)) {
      return failure<WindowSummary>(ErrorCode::NonFiniteResult,
                                    "equivalent noise bandwidth is not finite");
    }
    bandwidth = value;
  }
  return Result<WindowSummary>::success(
      WindowSummary{.gain = gain,
                    .normalizedEnergy = energy,
                    .windowScale = scale,
                    .bandwidth = bandwidth});
}

Extent binCount(Extent transformLength, SpectrumSide side) {
  return side == SpectrumSide::one ? (transformLength / 2U) + 1U
                                   : transformLength;
}

bool makeFftLimits(Extent transformLength, Extent bins, Limits limits,
                   Limits& fftLimits) {
  Extent padded = transformLength;
  if (!isPowerOfTwo(transformLength) &&
      !paddedExtent(transformLength, padded)) {
    return false;
  }

  // Reserve the two returned scalar arrays, one segment-power array, the
  // zero-padded real input, and conservative real-FFT result-copy storage.
  Extent reservedElements = 0U;
  for (const Extent count :
       {bins, bins, bins, transformLength, transformLength, bins}) {
    if (!checkedAdd(reservedElements, count, reservedElements)) {
      return false;
    }
  }
  if (reservedElements > limits.elements) {
    return false;
  }

  Extent scalarStorageElements = 0U;
  for (const Extent count : {bins, bins, bins, transformLength}) {
    if (!checkedAdd(scalarStorageElements, count, scalarStorageElements)) {
      return false;
    }
  }
  Extent outerBytes = 0U;
  if (!checkedMultiply(scalarStorageElements, sizeof(Scalar), outerBytes) ||
      outerBytes > limits.bytes) {
    return false;
  }
  Extent extraComplex = 0U;
  if (!checkedAdd(transformLength, bins, extraComplex)) {
    return false;
  }
  Extent extraBytes = 0U;
  if (!checkedMultiply(extraComplex, sizeof(Complex), extraBytes) ||
      extraBytes > limits.bytes - outerBytes) {
    return false;
  }
  const Extent remainingBytes = limits.bytes - outerBytes - extraBytes;
  const Extent remainingElements = limits.elements - reservedElements;
  if (padded > remainingElements ||
      padded > remainingBytes / (2U * sizeof(Complex))) {
    return false;
  }
  fftLimits = {.elements = remainingElements,
               .bytes = remainingBytes,
               .evaluations = limits.evaluations};
  return true;
}

Wide detrendedValue(ConstVectorView samples, Index start, Index length,
                    Index index, Detrend detrend, Scalar sampleScale,
                    Wide meanScaled, Wide slopeScaled) {
  if (sampleScale == 0.0) {
    return 0.0L;
  }
  const Wide normalized = static_cast<Wide>(samples.at(start + index)) /
                          static_cast<Wide>(sampleScale);
  if (detrend == Detrend::none) {
    return normalized;
  }
  if (detrend == Detrend::constant) {
    return normalized - meanScaled;
  }
  const Wide center = (static_cast<Wide>(length) - 1.0L) / 2.0L;
  const Wide centeredIndex = static_cast<Wide>(index) - center;
  return normalized - (meanScaled + slopeScaled * centeredIndex);
}

bool scaledPower(Complex coefficient, Scalar sampleScale, Wide residualScale,
                 Scalar samplingRate, Wide windowEnergy, Scalar multiplier,
                 Scalar& result) {
  if (sampleScale == 0.0 || residualScale == 0.0L ||
      (coefficient.real() == 0.0 && coefficient.imag() == 0.0)) {
    result = 0.0;
    return true;
  }
  const Wide real = static_cast<Wide>(coefficient.real());
  const Wide imag = static_cast<Wide>(coefficient.imag());
  const Wide coefficientEnergy = (real * real) + (imag * imag);
  int sampleExponent = 0;
  int residualExponent = 0;
  int multiplierExponent = 0;
  int rateExponent = 0;
  int windowExponent = 0;
  const Wide sampleMantissa =
      std::frexp(static_cast<Wide>(sampleScale), &sampleExponent);
  const Wide residualMantissa = std::frexp(residualScale, &residualExponent);
  const Wide multiplierMantissa =
      std::frexp(static_cast<Wide>(multiplier), &multiplierExponent);
  const Wide rateMantissa =
      std::frexp(static_cast<Wide>(samplingRate), &rateExponent);
  const Wide windowMantissa = std::frexp(windowEnergy, &windowExponent);
  const Wide mantissa = sampleMantissa * sampleMantissa * residualMantissa *
                        residualMantissa * multiplierMantissa *
                        coefficientEnergy / (rateMantissa * windowMantissa);
  return representable(mantissa,
                       (2 * sampleExponent) + (2 * residualExponent) +
                           multiplierExponent - rateExponent - windowExponent,
                       result);
}

Result<Vector> segmentPower(ConstVectorView samples, Index start,
                            Index segmentLength, Index transformLength,
                            ConstVectorView window, SpectrumSide side,
                            Detrend detrend, Scalar samplingRate,
                            const WindowSummary& windowSummary, Limits limits) {
  const Extent bins = binCount(transformLength, side);
  Limits fftLimits{};
  if (!makeFftLimits(transformLength, bins, limits, fftLimits)) {
    return failure<Vector>(ErrorCode::ResourceLimit,
                           "spectral output and FFT workspace exceed limits");
  }

  Scalar sampleScale = 0.0;
  for (Index i = 0U; i < segmentLength; ++i) {
    const Scalar value = samples.at(start + i);
    if (!std::isfinite(value)) {
      return failure<Vector>(ErrorCode::NonFiniteInput,
                             "sample contains a non-finite value");
    }
    sampleScale = std::max(sampleScale, std::abs(value));
  }

  Wide meanScaled = 0.0L;
  if (detrend != Detrend::none && sampleScale != 0.0) {
    for (Index i = 0U; i < segmentLength; ++i) {
      meanScaled += static_cast<Wide>(samples.at(start + i)) /
                    static_cast<Wide>(sampleScale);
    }
    meanScaled /= static_cast<Wide>(segmentLength);
  }

  Wide slopeScaled = 0.0L;
  if (detrend == Detrend::linear && sampleScale != 0.0) {
    const Wide center = (static_cast<Wide>(segmentLength) - 1.0L) / 2.0L;
    Wide numerator = 0.0L;
    Wide denominator = 0.0L;
    for (Index i = 0U; i < segmentLength; ++i) {
      const Wide centeredIndex = static_cast<Wide>(i) - center;
      const Wide value = static_cast<Wide>(samples.at(start + i)) /
                         static_cast<Wide>(sampleScale);
      numerator += centeredIndex * (value - meanScaled);
      denominator += centeredIndex * centeredIndex;
    }
    if (!(denominator > 0.0L)) {
      return failure<Vector>(ErrorCode::InvalidDomain,
                             "linear detrending requires two samples");
    }
    slopeScaled = numerator / denominator;
  }

  Wide residualScale = 0.0L;
  if (sampleScale != 0.0) {
    for (Index i = 0U; i < segmentLength; ++i) {
      residualScale = std::max(
          residualScale,
          std::abs(detrendedValue(samples, start, segmentLength, i, detrend,
                                  sampleScale, meanScaled, slopeScaled)));
    }
  }

  Vector windowed(transformLength, 0.0);
  for (Index i = 0U; i < segmentLength; ++i) {
    Wide normalizedResidual = 0.0L;
    if (residualScale != 0.0L) {
      normalizedResidual =
          detrendedValue(samples, start, segmentLength, i, detrend, sampleScale,
                         meanScaled, slopeScaled) /
          residualScale;
    }
    const Wide normalizedWindow = static_cast<Wide>(window.at(i)) /
                                  static_cast<Wide>(windowSummary.windowScale);
    const auto value =
        static_cast<Scalar>(normalizedResidual * normalizedWindow);
    if (!std::isfinite(value)) {
      return failure<Vector>(ErrorCode::NonFiniteResult,
                             "normalized windowed sample is not finite");
    }
    windowed.at(i) = value;
  }

  const auto transformed = rfft(
      std::span<const Scalar>{windowed.data(), windowed.size()}, fftLimits);
  if (!transformed) {
    return failure<Vector>(transformed.status().code(),
                           std::string(transformed.status().message()));
  }

  Vector power(bins, 0.0);
  const Extent packedBins = (transformLength / 2U) + 1U;
  for (Index k = 0U; k < bins; ++k) {
    Index sourceBin = k;
    if (side == SpectrumSide::two && k >= packedBins) {
      sourceBin = transformLength - k;
    }
    Scalar multiplier = 1.0;
    if (side == SpectrumSide::one && k != 0U &&
        ((transformLength % 2U) != 0U || k != transformLength / 2U)) {
      multiplier = 2.0;
    }
    Scalar value = 0.0;
    if (!scaledPower(transformed.value().view()[sourceBin], sampleScale,
                     residualScale, samplingRate,
                     windowSummary.normalizedEnergy, multiplier, value)) {
      return failure<Vector>(ErrorCode::NonFiniteResult,
                             "power density is not representable");
    }
    power.at(k) = value;
  }
  return Result<Vector>::success(std::move(power));
}

Result<Vector> makeFrequencyGrid(Extent transformLength, Scalar samplingRate,
                                 SpectrumSide side) {
  const Extent bins = binCount(transformLength, side);
  Vector frequencies(bins, 0.0);
  const Wide step =
      static_cast<Wide>(samplingRate) / static_cast<Wide>(transformLength);
  const auto scalarStep = static_cast<Scalar>(step);
  if (!std::isfinite(scalarStep) || scalarStep <= 0.0) {
    return failure<Vector>(ErrorCode::NonFiniteResult,
                           "frequency-bin spacing is not representable");
  }
  for (Index k = 0U; k < bins; ++k) {
    Wide signedBin = static_cast<Wide>(k);
    if (side == SpectrumSide::two && k > (transformLength - 1U) / 2U) {
      signedBin -= static_cast<Wide>(transformLength);
    }
    Scalar frequency = 0.0;
    if (!representable(signedBin * step, 0, frequency)) {
      return failure<Vector>(ErrorCode::NonFiniteResult,
                             "frequency bin is not representable");
    }
    frequencies.at(k) = frequency;
  }
  return Result<Vector>::success(std::move(frequencies));
}

Result<Spectrum> makeSpectrum(Vector frequencies, Vector power, Scalar rate,
                              Extent transformLength, SpectrumSide side,
                              const WindowSummary& windowSummary) {
  const Wide stepWide =
      static_cast<Wide>(rate) / static_cast<Wide>(transformLength);
  const auto step = static_cast<Scalar>(stepWide);
  if (!std::isfinite(step) || step <= 0.0) {
    return failure<Spectrum>(ErrorCode::NonFiniteResult,
                             "frequency-bin spacing is not representable");
  }
  return Result<Spectrum>::success(
      Spectrum{.frequencies = std::move(frequencies),
               .power = std::move(power),
               .step = step,
               .gain = windowSummary.gain,
               .bandwidth = windowSummary.bandwidth,
               .side = side});
}

Status validateSamples(ConstVectorView samples) {
  for (Index i = 0U; i < samples.size(); ++i) {
    if (!std::isfinite(samples.at(i))) {
      return Status::failure(ErrorCode::NonFiniteInput,
                             "sample sequence contains a non-finite value");
    }
  }
  return Status::success();
}

} // namespace

Result<Spectrum> periodogram(ConstVectorView samples, Scalar samplingFrequency,
                             ConstVectorView window, SpectrumSide side,
                             Detrend detrend, Limits limits) {
  if (samples.empty()) {
    return failure<Spectrum>(ErrorCode::InsufficientSamples,
                             "periodogram requires at least one sample");
  }
  if (window.size() != samples.size()) {
    return failure<Spectrum>(ErrorCode::DimensionMismatch,
                             "periodogram window extent must match samples");
  }
  if (!std::isfinite(samplingFrequency)) {
    return failure<Spectrum>(ErrorCode::NonFiniteInput,
                             "sampling frequency must be finite");
  }
  if (samplingFrequency <= 0.0 || !validSide(side) || !validDetrend(detrend)) {
    return failure<Spectrum>(ErrorCode::InvalidDomain,
                             "invalid periodogram frequency or policy");
  }
  const Status sampleStatus = validateSamples(samples);
  if (!sampleStatus.ok()) {
    return failure<Spectrum>(sampleStatus.code(),
                             std::string(sampleStatus.message()));
  }
  const auto windowSummary = summarizeWindow(window, samplingFrequency);
  if (!windowSummary) {
    return failure<Spectrum>(windowSummary.status().code(),
                             std::string(windowSummary.status().message()));
  }

  const Extent bins = binCount(samples.size(), side);
  Limits fftLimits{};
  if (!makeFftLimits(samples.size(), bins, limits, fftLimits)) {
    return failure<Spectrum>(ErrorCode::ResourceLimit,
                             "periodogram output and FFT exceed limits");
  }
  try {
    const auto power =
        segmentPower(samples, 0U, samples.size(), samples.size(), window, side,
                     detrend, samplingFrequency, windowSummary.value(), limits);
    if (!power) {
      return failure<Spectrum>(power.status().code(),
                               std::string(power.status().message()));
    }
    const auto frequencies =
        makeFrequencyGrid(samples.size(), samplingFrequency, side);
    if (!frequencies) {
      return failure<Spectrum>(frequencies.status().code(),
                               std::string(frequencies.status().message()));
    }
    return makeSpectrum(std::move(frequencies).value(),
                        std::move(power).value(), samplingFrequency,
                        samples.size(), side, windowSummary.value());
  } catch (const std::bad_alloc&) {
    return failure<Spectrum>(ErrorCode::ResourceLimit,
                             "periodogram allocation failed");
  } catch (const std::length_error&) {
    return failure<Spectrum>(ErrorCode::ResourceLimit,
                             "periodogram storage extent is not representable");
  }
}

Result<Spectrum> welchPSD(ConstVectorView samples, Scalar samplingFrequency,
                          const WelchSpec& policy, Limits limits) {
  if (samples.empty() || policy.segment == 0U) {
    return failure<Spectrum>(ErrorCode::InsufficientSamples,
                             "Welch PSD requires a nonempty segment");
  }
  if (!std::isfinite(samplingFrequency)) {
    return failure<Spectrum>(ErrorCode::NonFiniteInput,
                             "sampling frequency must be finite");
  }
  if (samplingFrequency <= 0.0 || policy.overlap >= policy.segment ||
      policy.transform < policy.segment || !validSide(policy.side) ||
      !validDetrend(policy.detrend)) {
    return failure<Spectrum>(ErrorCode::InvalidDomain,
                             "invalid Welch frequency or policy");
  }
  if (policy.window.size() != policy.segment) {
    return failure<Spectrum>(ErrorCode::DimensionMismatch,
                             "Welch window extent must match segment length");
  }
  if (samples.size() < policy.segment) {
    return failure<Spectrum>(ErrorCode::InsufficientSamples,
                             "Welch PSD requires one complete segment");
  }
  const Status sampleStatus = validateSamples(samples);
  if (!sampleStatus.ok()) {
    return failure<Spectrum>(sampleStatus.code(),
                             std::string(sampleStatus.message()));
  }
  const auto windowSummary = summarizeWindow(policy.window, samplingFrequency);
  if (!windowSummary) {
    return failure<Spectrum>(windowSummary.status().code(),
                             std::string(windowSummary.status().message()));
  }

  const Extent bins = binCount(policy.transform, policy.side);
  Limits fftLimits{};
  if (!makeFftLimits(policy.transform, bins, limits, fftLimits)) {
    return failure<Spectrum>(ErrorCode::ResourceLimit,
                             "Welch output and FFT exceed limits");
  }
  try {
    Vector average(bins, 0.0);
    const Extent step = policy.segment - policy.overlap;
    const Extent segments = 1U + ((samples.size() - policy.segment) / step);
    for (Extent segment = 0U; segment < segments; ++segment) {
      const Extent start = segment * step;
      const auto current =
          segmentPower(samples, start, policy.segment, policy.transform,
                       policy.window, policy.side, policy.detrend,
                       samplingFrequency, windowSummary.value(), limits);
      if (!current) {
        return failure<Spectrum>(current.status().code(),
                                 std::string(current.status().message()));
      }
      const auto count = static_cast<Scalar>(segment + 1U);
      for (Index bin = 0U; bin < bins; ++bin) {
        const Scalar prior = average.at(bin);
        average.at(bin) = prior + ((current.value().at(bin) - prior) / count);
      }
    }
    const auto frequencies =
        makeFrequencyGrid(policy.transform, samplingFrequency, policy.side);
    if (!frequencies) {
      return failure<Spectrum>(frequencies.status().code(),
                               std::string(frequencies.status().message()));
    }
    return makeSpectrum(std::move(frequencies).value(), std::move(average),
                        samplingFrequency, policy.transform, policy.side,
                        windowSummary.value());
  } catch (const std::bad_alloc&) {
    return failure<Spectrum>(ErrorCode::ResourceLimit,
                             "Welch PSD allocation failed");
  } catch (const std::length_error&) {
    return failure<Spectrum>(ErrorCode::ResourceLimit,
                             "Welch PSD storage extent is not representable");
  }
}

} // namespace vss::math::signal
