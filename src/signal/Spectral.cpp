#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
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

// Every finite binary64 value is an integer multiple of 2^-1074. The largest
// finite value occupies bits through index 2097 in those units. The extra
// size_t digits cover carry growth when summing the largest possible view.
constexpr std::size_t kExactSumLimbs =
    (2098U + std::numeric_limits<Index>::digits + 63U) / 64U;
constexpr int kMinimumDyadicExponent = -1074;

struct ExactWindowSum final {
  std::array<std::uint64_t, kExactSumLimbs> positive{};
  std::array<std::uint64_t, kExactSumLimbs> negative{};
};

bool addLimb(std::array<std::uint64_t, kExactSumLimbs>& limbs,
             std::size_t index, std::uint64_t value) {
  while (value != 0U && index < limbs.size()) {
    const std::uint64_t previous = limbs.at(index);
    limbs.at(index) += value;
    value = limbs.at(index) < previous ? 1U : 0U;
    ++index;
  }
  return value == 0U;
}

bool addExact(ExactWindowSum& sum, Scalar value) {
  const auto bits = std::bit_cast<std::uint64_t>(value);
  const bool isNegative = (bits >> 63U) != 0U;
  const std::uint64_t exponent = (bits >> 52U) & 0x7ffU;
  const std::uint64_t fraction = bits & ((std::uint64_t{1U} << 52U) - 1U);
  const std::uint64_t significand =
      exponent == 0U ? fraction : fraction | (std::uint64_t{1U} << 52U);
  if (significand == 0U) {
    return true;
  }

  const std::size_t shift =
      exponent == 0U ? 0U : static_cast<std::size_t>(exponent - 1U);
  const std::size_t limb = shift / 64U;
  const auto offset = static_cast<unsigned>(shift % 64U);
  const std::uint64_t low = significand << offset;
  const std::uint64_t high = offset == 0U ? 0U : significand >> (64U - offset);
  auto& destination = isNegative ? sum.negative : sum.positive;
  return addLimb(destination, limb, low) &&
         (high == 0U || addLimb(destination, limb + 1U, high));
}

int compareLimbs(const std::array<std::uint64_t, kExactSumLimbs>& left,
                 const std::array<std::uint64_t, kExactSumLimbs>& right) {
  for (std::size_t i = left.size(); i > 0U; --i) {
    if (left.at(i - 1U) != right.at(i - 1U)) {
      return left.at(i - 1U) < right.at(i - 1U) ? -1 : 1;
    }
  }
  return 0;
}

std::array<std::uint64_t, kExactSumLimbs>
subtractLimbs(const std::array<std::uint64_t, kExactSumLimbs>& larger,
              const std::array<std::uint64_t, kExactSumLimbs>& smaller) {
  std::array<std::uint64_t, kExactSumLimbs> result{};
  std::uint64_t borrow = 0U;
  for (std::size_t i = 0U; i < result.size(); ++i) {
    const std::uint64_t first = larger.at(i) - smaller.at(i);
    const std::uint64_t firstBorrow = larger.at(i) < smaller.at(i) ? 1U : 0U;
    result.at(i) = first - borrow;
    const std::uint64_t secondBorrow = first < borrow ? 1U : 0U;
    borrow = firstBorrow | secondBorrow;
  }
  return result;
}

struct ScaledExactSum final {
  Wide mantissa{};
  int exponent{};
  bool negative{};
};

ScaledExactSum exactSumAsScaled(const ExactWindowSum& sum) {
  const int comparison = compareLimbs(sum.positive, sum.negative);
  if (comparison == 0) {
    return {};
  }
  const bool negative = comparison < 0;
  const auto magnitude = negative ? subtractLimbs(sum.negative, sum.positive)
                                  : subtractLimbs(sum.positive, sum.negative);

  std::size_t highestLimb = magnitude.size();
  while (highestLimb > 0U && magnitude.at(highestLimb - 1U) == 0U) {
    --highestLimb;
  }
  const std::uint64_t highestWord = magnitude.at(highestLimb - 1U);
  const auto leadingZeros =
      static_cast<unsigned>(std::countl_zero(highestWord));
  const auto highestBit =
      static_cast<int>(((highestLimb - 1U) * 64U) + (63U - leadingZeros));
  const int retained =
      std::min(highestBit + 1, std::numeric_limits<Wide>::digits);
  Wide leading = 0.0L;
  for (int offset = 0; offset < retained; ++offset) {
    const int bit = highestBit - offset;
    const std::size_t limb = static_cast<std::size_t>(bit) / 64U;
    const auto position = static_cast<unsigned>(bit % 64);
    leading = (leading * 2.0L) +
              static_cast<Wide>((magnitude.at(limb) >> position) & 1U);
  }
  return {.mantissa = std::scalbn(leading, -retained),
          .exponent = highestBit + 1 + kMinimumDyadicExponent,
          .negative = negative};
}

Result<ScaledExactSum> exactWindowSum(ConstVectorView window) {
  if (window.empty()) {
    return failure<ScaledExactSum>(ErrorCode::InsufficientSamples,
                                   "window must contain at least one sample");
  }
  ExactWindowSum sum;
  for (Index i = 0U; i < window.size(); ++i) {
    const Scalar value = window.at(i);
    if (!std::isfinite(value)) {
      return failure<ScaledExactSum>(ErrorCode::NonFiniteInput,
                                     "window contains a non-finite value");
    }
    if (!addExact(sum, value)) {
      return failure<ScaledExactSum>(
          ErrorCode::ResourceLimit,
          "exact window sum exceeded its fixed range");
    }
  }
  return Result<ScaledExactSum>::success(exactSumAsScaled(sum));
}

Result<Scalar> scalarFromScaled(ScaledExactSum value, int exponentAdjustment) {
  Scalar result = 0.0;
  if (!representable(value.mantissa, value.exponent + exponentAdjustment,
                     result)) {
    return failure<Scalar>(ErrorCode::NonFiniteResult,
                           "window metric is not representable");
  }
  return Result<Scalar>::success(value.negative ? -result : result);
}

Result<Scalar> summarizeGain(ConstVectorView window,
                             const ScaledExactSum& exactSum);
Result<Scalar> enbwFromExactSum(ConstVectorView window, Scalar samplingRate,
                                const ScaledExactSum& exactSum);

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

  const auto exactSum = exactWindowSum(window);
  if (!exactSum) {
    return failure<WindowSummary>(exactSum.status().code(),
                                  std::string(exactSum.status().message()));
  }

  Wide energy = 0.0L;
  const auto wideScale = static_cast<Wide>(scale);
  for (Index i = 0U; i < window.size(); ++i) {
    const Wide normalized = static_cast<Wide>(window.at(i)) / wideScale;
    energy += normalized * normalized;
  }
  if (!(energy > 0.0L) || !std::isfinite(energy)) {
    return failure<WindowSummary>(ErrorCode::NonFiniteResult,
                                  "window energy is not representable");
  }

  const auto gain = summarizeGain(window, exactSum.value());
  if (!gain) {
    return failure<WindowSummary>(ErrorCode::NonFiniteResult,
                                  "window gain is not representable");
  }

  std::optional<Scalar> bandwidth;
  if (exactSum.value().mantissa != 0.0L) {
    const auto enbw = enbwFromExactSum(window, samplingRate, exactSum.value());
    if (!enbw) {
      return failure<WindowSummary>(enbw.status().code(),
                                    std::string(enbw.status().message()));
    }
    bandwidth = enbw.value();
  }
  return Result<WindowSummary>::success(
      WindowSummary{.gain = gain.value(),
                    .normalizedEnergy = energy,
                    .windowScale = scale,
                    .bandwidth = bandwidth});
}

Result<Scalar> summarizeGain(ConstVectorView window,
                             const ScaledExactSum& exactSum) {
  if (exactSum.mantissa == 0.0L) {
    return Result<Scalar>::success(0.0);
  }
  int countExponent = 0;
  const Wide countMantissa =
      std::frexp(static_cast<Wide>(window.size()), &countExponent);
  return scalarFromScaled({.mantissa = exactSum.mantissa / countMantissa,
                           .exponent = exactSum.exponent - countExponent,
                           .negative = exactSum.negative},
                          0);
}

Result<Scalar> enbwFromExactSum(ConstVectorView window, Scalar samplingRate,
                                const ScaledExactSum& exactSum) {
  if (exactSum.mantissa == 0.0L) {
    return failure<Scalar>(ErrorCode::InvalidDomain,
                           "equivalent noise bandwidth requires nonzero gain");
  }

  Scalar scale = 0.0;
  for (Index i = 0U; i < window.size(); ++i) {
    scale = std::max(scale, std::abs(window.at(i)));
  }
  if (scale == 0.0) {
    return failure<Scalar>(
        ErrorCode::InvalidDomain,
        "equivalent noise bandwidth requires nonzero energy");
  }

  int scaleExponent = 0;
  const Wide scaleMantissa =
      std::frexp(static_cast<Wide>(scale), &scaleExponent);
  Wide energy = 0.0L;
  Wide correction = 0.0L;
  for (Index i = 0U; i < window.size(); ++i) {
    const Wide normalized = std::scalbn(
        static_cast<Wide>(window.at(i)) / scaleMantissa, -scaleExponent);
    const Wide term = normalized * normalized;
    const Wide adjusted = term - correction;
    const Wide next = energy + adjusted;
    correction = (next - energy) - adjusted;
    energy = next;
  }
  if (!(energy > 0.0L) || !std::isfinite(energy)) {
    return failure<Scalar>(ErrorCode::NonFiniteResult,
                           "scaled window energy is not finite");
  }

  int rateExponent = 0;
  int energyExponent = 0;
  const Wide rateMantissa =
      std::frexp(static_cast<Wide>(samplingRate), &rateExponent);
  const Wide energyMantissa = std::frexp(energy, &energyExponent);
  const Wide ratioMantissa =
      (rateMantissa * energyMantissa * scaleMantissa * scaleMantissa) /
      (exactSum.mantissa * exactSum.mantissa);
  const int ratioExponent = rateExponent + energyExponent +
                            (2 * scaleExponent) - (2 * exactSum.exponent);
  Scalar result = 0.0;
  if (!representable(ratioMantissa, ratioExponent, result)) {
    return failure<Scalar>(ErrorCode::NonFiniteResult,
                           "equivalent noise bandwidth is not representable");
  }
  return Result<Scalar>::success(result);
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

struct SegmentTransform final {
  ComplexVector coefficients;
  Scalar sampleScale{};
  Wide residualScale{};
};

Result<SegmentTransform>
segmentTransform(ConstVectorView samples, Index start, Index segmentLength,
                 Index transformLength, ConstVectorView window, Detrend detrend,
                 const WindowSummary& windowSummary, Limits fftLimits) {
  Scalar sampleScale = 0.0;
  for (Index i = 0U; i < segmentLength; ++i) {
    const Scalar value = samples.at(start + i);
    if (!std::isfinite(value)) {
      return failure<SegmentTransform>(ErrorCode::NonFiniteInput,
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
      return failure<SegmentTransform>(
          ErrorCode::InvalidDomain, "linear detrending requires two samples");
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
      return failure<SegmentTransform>(
          ErrorCode::NonFiniteResult,
          "normalized windowed sample is not finite");
    }
    windowed.at(i) = value;
  }

  const auto transformed = rfft(
      std::span<const Scalar>{windowed.data(), windowed.size()}, fftLimits);
  if (!transformed) {
    return failure<SegmentTransform>(
        transformed.status().code(),
        std::string(transformed.status().message()));
  }
  return Result<SegmentTransform>::success(
      SegmentTransform{.coefficients = transformed.value(),
                       .sampleScale = sampleScale,
                       .residualScale = residualScale});
}

bool scaledCrossPower(Complex x, Scalar xScale, Wide xResidual, Complex y,
                      Scalar yScale, Wide yResidual, Scalar samplingRate,
                      Wide windowEnergy, Scalar multiplier, Complex& result) {
  if (xScale == 0.0 || xResidual == 0.0L || yScale == 0.0 ||
      yResidual == 0.0L || (x.real() == 0.0 && x.imag() == 0.0) ||
      (y.real() == 0.0 && y.imag() == 0.0)) {
    result = Complex{};
    return true;
  }
  const Wide xReal = static_cast<Wide>(x.real());
  const Wide xImag = static_cast<Wide>(x.imag());
  const Wide yReal = static_cast<Wide>(y.real());
  const Wide yImag = static_cast<Wide>(y.imag());
  const Wide xMagnitude = std::max(std::abs(xReal), std::abs(xImag));
  const Wide yMagnitude = std::max(std::abs(yReal), std::abs(yImag));
  if (!(xMagnitude > 0.0L) || !(yMagnitude > 0.0L) ||
      !std::isfinite(xMagnitude) || !std::isfinite(yMagnitude)) {
    return false;
  }

  const Wide xnReal = xReal / xMagnitude;
  const Wide xnImag = xImag / xMagnitude;
  const Wide ynReal = yReal / yMagnitude;
  const Wide ynImag = yImag / yMagnitude;
  const Wide unitReal = (xnReal * ynReal) + (xnImag * ynImag);
  const Wide unitImag = (xnReal * ynImag) - (xnImag * ynReal);

  Wide mantissa = 1.0L;
  int exponent = 0;
  const auto multiplyFactor = [&mantissa, &exponent](Wide factor) {
    int factorExponent = 0;
    const Wide factorMantissa = std::frexp(factor, &factorExponent);
    mantissa *= factorMantissa;
    exponent += factorExponent;
  };
  const auto divideFactor = [&mantissa, &exponent](Wide factor) {
    int factorExponent = 0;
    const Wide factorMantissa = std::frexp(factor, &factorExponent);
    mantissa /= factorMantissa;
    exponent -= factorExponent;
  };
  multiplyFactor(static_cast<Wide>(xScale));
  multiplyFactor(xResidual);
  multiplyFactor(xMagnitude);
  multiplyFactor(static_cast<Wide>(yScale));
  multiplyFactor(yResidual);
  multiplyFactor(yMagnitude);
  multiplyFactor(static_cast<Wide>(multiplier));
  divideFactor(static_cast<Wide>(samplingRate));
  divideFactor(windowEnergy);

  Scalar real = 0.0;
  Scalar imag = 0.0;
  if (!representable(mantissa * unitReal, exponent, real) ||
      !representable(mantissa * unitImag, exponent, imag)) {
    return false;
  }
  result = Complex{real, imag};
  return true;
}

Scalar runningMean(Scalar prior, Scalar value, Wide count) {
  const Wide fraction = 1.0L / count;
  const Wide mean = std::signbit(prior) != std::signbit(value)
                        ? (static_cast<Wide>(prior) * (1.0L - fraction)) +
                              (static_cast<Wide>(value) * fraction)
                        : static_cast<Wide>(prior) +
                              ((static_cast<Wide>(value) - prior) * fraction);
  return static_cast<Scalar>(mean);
}

bool makeCrossFftLimits(Extent transformLength, Extent bins, Limits limits,
                        Limits& fftLimits) {
  const Extent packedBins = (transformLength / 2U) + 1U;
  Extent reservedElements = 0U;
  for (const Extent count :
       {bins, bins, bins, bins, bins, packedBins, transformLength}) {
    if (!checkedAdd(reservedElements, count, reservedElements)) {
      return false;
    }
  }
  if (reservedElements > limits.elements) {
    return false;
  }

  Extent realElements = 0U;
  for (const Extent count : {bins, bins, bins, transformLength}) {
    if (!checkedAdd(realElements, count, realElements)) {
      return false;
    }
  }
  Extent realBytes = 0U;
  if (!checkedMultiply(realElements, sizeof(Scalar), realBytes) ||
      realBytes > limits.bytes) {
    return false;
  }

  Extent complexElements = 0U;
  for (const Extent count : {bins, bins, packedBins}) {
    if (!checkedAdd(complexElements, count, complexElements)) {
      return false;
    }
  }
  Extent complexBytes = 0U;
  if (!checkedMultiply(complexElements, sizeof(Complex), complexBytes) ||
      complexBytes > limits.bytes - realBytes) {
    return false;
  }

  fftLimits = {.elements = limits.elements - reservedElements,
               .bytes = limits.bytes - realBytes - complexBytes,
               .evaluations = limits.evaluations};
  return true;
}

bool scaledCoherence(Complex cross, Scalar xx, Scalar yy, Scalar& result) {
  const Wide magnitude = std::hypot(static_cast<Wide>(cross.real()),
                                    static_cast<Wide>(cross.imag()));
  if (!std::isfinite(magnitude) || !(xx > 0.0) || !(yy > 0.0)) {
    return false;
  }
  if (magnitude == 0.0L) {
    result = 0.0;
    return true;
  }

  int crossExponent = 0;
  int xExponent = 0;
  int yExponent = 0;
  const Wide crossMantissa = std::frexp(magnitude, &crossExponent);
  const Wide xMantissa = std::frexp(static_cast<Wide>(xx), &xExponent);
  const Wide yMantissa = std::frexp(static_cast<Wide>(yy), &yExponent);
  const Wide mantissa =
      (crossMantissa * crossMantissa) / (xMantissa * yMantissa);
  const int exponent = (2 * crossExponent) - xExponent - yExponent;
  // The mantissa ratio is in [1/4, 4); exponent > 2 is therefore already
  // beyond the Cauchy-Schwarz bound, without risking an overflowing scale.
  if (exponent > 2) {
    result = std::numeric_limits<Scalar>::infinity();
    return true;
  }
  const Wide value = std::scalbn(mantissa, exponent);
  if (!std::isfinite(value) || value < 0.0L) {
    return false;
  }
  if (value > static_cast<Wide>(std::numeric_limits<Scalar>::max())) {
    result = std::numeric_limits<Scalar>::infinity();
    return true;
  }
  result = static_cast<Scalar>(value);
  return std::isfinite(result);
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

  const auto transformed =
      segmentTransform(samples, start, segmentLength, transformLength, window,
                       detrend, windowSummary, fftLimits);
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
    if (!scaledPower(transformed.value().coefficients.view()[sourceBin],
                     transformed.value().sampleScale,
                     transformed.value().residualScale, samplingRate,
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
    auto signedBin = static_cast<Wide>(k);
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

Result<Scalar> windowGain(ConstVectorView window) {
  const auto exactSum = exactWindowSum(window);
  if (!exactSum) {
    return failure<Scalar>(exactSum.status().code(),
                           std::string(exactSum.status().message()));
  }
  return summarizeGain(window, exactSum.value());
}

Result<Scalar> equivalentNoiseBandwidth(ConstVectorView window,
                                        Scalar samplingFrequency) {
  const auto exactSum = exactWindowSum(window);
  if (!exactSum) {
    return failure<Scalar>(exactSum.status().code(),
                           std::string(exactSum.status().message()));
  }
  if (!std::isfinite(samplingFrequency)) {
    return failure<Scalar>(ErrorCode::NonFiniteInput,
                           "sampling frequency must be finite");
  }
  if (!(samplingFrequency > 0.0)) {
    return failure<Scalar>(ErrorCode::InvalidDomain,
                           "sampling frequency must be positive");
  }
  return enbwFromExactSum(window, samplingFrequency, exactSum.value());
}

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
    auto power =
        segmentPower(samples, 0U, samples.size(), samples.size(), window, side,
                     detrend, samplingFrequency, windowSummary.value(), limits);
    if (!power) {
      return failure<Spectrum>(power.status().code(),
                               std::string(power.status().message()));
    }
    auto frequencies =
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
    auto frequencies =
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

Result<CrossSpectrum> crossSpectrum(ConstVectorView x, ConstVectorView y,
                                    Scalar samplingFrequency,
                                    const WelchSpec& policy, Limits limits) {
  if (x.size() != y.size()) {
    return failure<CrossSpectrum>(
        ErrorCode::DimensionMismatch,
        "cross-spectrum records must have equal extent");
  }
  if (x.empty() || policy.segment == 0U) {
    return failure<CrossSpectrum>(
        ErrorCode::InsufficientSamples,
        "Welch cross-spectrum requires a nonempty segment");
  }
  if (!std::isfinite(samplingFrequency)) {
    return failure<CrossSpectrum>(ErrorCode::NonFiniteInput,
                                  "sampling frequency must be finite");
  }
  if (samplingFrequency <= 0.0 || policy.overlap >= policy.segment ||
      policy.transform < policy.segment || !validSide(policy.side) ||
      !validDetrend(policy.detrend)) {
    return failure<CrossSpectrum>(ErrorCode::InvalidDomain,
                                  "invalid Welch frequency or policy");
  }
  if (policy.window.size() != policy.segment) {
    return failure<CrossSpectrum>(
        ErrorCode::DimensionMismatch,
        "Welch window extent must match segment length");
  }
  if (x.size() < policy.segment) {
    return failure<CrossSpectrum>(
        ErrorCode::InsufficientSamples,
        "Welch cross-spectrum requires one complete segment");
  }
  const Status xStatus = validateSamples(x);
  if (!xStatus.ok()) {
    return failure<CrossSpectrum>(xStatus.code(),
                                  std::string(xStatus.message()));
  }
  const Status yStatus = validateSamples(y);
  if (!yStatus.ok()) {
    return failure<CrossSpectrum>(yStatus.code(),
                                  std::string(yStatus.message()));
  }
  const auto windowSummary = summarizeWindow(policy.window, samplingFrequency);
  if (!windowSummary) {
    return failure<CrossSpectrum>(
        windowSummary.status().code(),
        std::string(windowSummary.status().message()));
  }

  const Extent bins = binCount(policy.transform, policy.side);
  Limits fftLimits{};
  if (!makeCrossFftLimits(policy.transform, bins, limits, fftLimits)) {
    return failure<CrossSpectrum>(
        ErrorCode::ResourceLimit,
        "cross-spectrum outputs and FFT exceed limits");
  }
  try {
    Vector xx(bins, 0.0);
    Vector yy(bins, 0.0);
    std::vector<Complex> cross(bins, Complex{});
    const Extent step = policy.segment - policy.overlap;
    const Extent segments = 1U + ((x.size() - policy.segment) / step);
    const Extent packedBins = (policy.transform / 2U) + 1U;
    for (Extent segment = 0U; segment < segments; ++segment) {
      const Extent start = segment * step;
      const auto xTransform = segmentTransform(
          x, start, policy.segment, policy.transform, policy.window,
          policy.detrend, windowSummary.value(), fftLimits);
      if (!xTransform) {
        return failure<CrossSpectrum>(
            xTransform.status().code(),
            std::string(xTransform.status().message()));
      }
      const auto yTransform = segmentTransform(
          y, start, policy.segment, policy.transform, policy.window,
          policy.detrend, windowSummary.value(), fftLimits);
      if (!yTransform) {
        return failure<CrossSpectrum>(
            yTransform.status().code(),
            std::string(yTransform.status().message()));
      }
      const Wide count = static_cast<Wide>(segment + 1U);
      for (Index bin = 0U; bin < bins; ++bin) {
        Index sourceBin = bin;
        bool conjugateNegative = false;
        if (policy.side == SpectrumSide::two && bin >= packedBins) {
          sourceBin = policy.transform - bin;
          conjugateNegative = true;
        }
        Scalar multiplier = 1.0;
        if (policy.side == SpectrumSide::one && bin != 0U &&
            ((policy.transform % 2U) != 0U || bin != policy.transform / 2U)) {
          multiplier = 2.0;
        }
        Scalar xPower = 0.0;
        Scalar yPower = 0.0;
        if (!scaledPower(xTransform.value().coefficients.view()[sourceBin],
                         xTransform.value().sampleScale,
                         xTransform.value().residualScale, samplingFrequency,
                         windowSummary.value().normalizedEnergy, multiplier,
                         xPower) ||
            !scaledPower(yTransform.value().coefficients.view()[sourceBin],
                         yTransform.value().sampleScale,
                         yTransform.value().residualScale, samplingFrequency,
                         windowSummary.value().normalizedEnergy, multiplier,
                         yPower)) {
          return failure<CrossSpectrum>(
              ErrorCode::NonFiniteResult,
              "auto-spectrum density is not representable");
        }
        Complex segmentCross{};
        if (!scaledCrossPower(xTransform.value().coefficients.view()[sourceBin],
                              xTransform.value().sampleScale,
                              xTransform.value().residualScale,
                              yTransform.value().coefficients.view()[sourceBin],
                              yTransform.value().sampleScale,
                              yTransform.value().residualScale,
                              samplingFrequency,
                              windowSummary.value().normalizedEnergy,
                              multiplier, segmentCross)) {
          return failure<CrossSpectrum>(
              ErrorCode::NonFiniteResult,
              "cross-spectrum density is not representable");
        }
        if (conjugateNegative) {
          segmentCross = std::conj(segmentCross);
        }
        const Complex prior = cross[bin];
        cross[bin] =
            Complex{runningMean(prior.real(), segmentCross.real(), count),
                    runningMean(prior.imag(), segmentCross.imag(), count)};
        xx.at(bin) = runningMean(xx.at(bin), xPower, count);
        yy.at(bin) = runningMean(yy.at(bin), yPower, count);
        if (!std::isfinite(cross[bin].real()) ||
            !std::isfinite(cross[bin].imag()) || !std::isfinite(xx.at(bin)) ||
            !std::isfinite(yy.at(bin))) {
          return failure<CrossSpectrum>(
              ErrorCode::NonFiniteResult,
              "averaged cross-spectrum is not finite");
        }
      }
    }
    auto frequencies =
        makeFrequencyGrid(policy.transform, samplingFrequency, policy.side);
    if (!frequencies) {
      return failure<CrossSpectrum>(
          frequencies.status().code(),
          std::string(frequencies.status().message()));
    }
    const Wide stepWide = static_cast<Wide>(samplingFrequency) /
                          static_cast<Wide>(policy.transform);
    const auto frequencyStep = static_cast<Scalar>(stepWide);
    if (!std::isfinite(frequencyStep) || frequencyStep <= 0.0) {
      return failure<CrossSpectrum>(
          ErrorCode::NonFiniteResult,
          "frequency-bin spacing is not representable");
    }
    auto ownedCross = ComplexVector::copy(
        std::span<const Complex>{cross.data(), cross.size()}, limits);
    if (!ownedCross) {
      return failure<CrossSpectrum>(ownedCross.status().code(),
                                    std::string(ownedCross.status().message()));
    }
    return Result<CrossSpectrum>::success(
        CrossSpectrum{.frequencies = std::move(frequencies).value(),
                      .cross = std::move(ownedCross).value(),
                      .xx = std::move(xx),
                      .yy = std::move(yy),
                      .step = frequencyStep,
                      .gain = windowSummary.value().gain,
                      .bandwidth = windowSummary.value().bandwidth,
                      .side = policy.side});
  } catch (const std::bad_alloc&) {
    return failure<CrossSpectrum>(ErrorCode::ResourceLimit,
                                  "Welch cross-spectrum allocation failed");
  } catch (const std::length_error&) {
    return failure<CrossSpectrum>(
        ErrorCode::ResourceLimit,
        "Welch cross-spectrum storage extent is not representable");
  }
}

Result<Vector> coherence(const CrossSpectrum& xy, Limits limits) {
  const Extent bins = xy.frequencies.size();
  if (bins == 0U || xy.cross.view().size() != bins || xy.xx.size() != bins ||
      xy.yy.size() != bins) {
    return failure<Vector>(
        ErrorCode::DimensionMismatch,
        "cross-spectrum arrays must have equal nonzero extent");
  }
  if (!validSide(xy.side) || !std::isfinite(xy.step) || xy.step <= 0.0 ||
      !std::isfinite(xy.gain) ||
      (xy.bandwidth &&
       (!std::isfinite(*xy.bandwidth) || *xy.bandwidth <= 0.0))) {
    return failure<Vector>(ErrorCode::InvalidDomain,
                           "cross-spectrum metadata is invalid");
  }
  if (bins > limits.elements || bins > limits.bytes / sizeof(Scalar)) {
    return failure<Vector>(ErrorCode::ResourceLimit,
                           "coherence result exceeds configured limits");
  }
  try {
    Vector result(bins, 0.0);
    constexpr Scalar tolerance = 64.0 * std::numeric_limits<Scalar>::epsilon();
    for (Index bin = 0U; bin < bins; ++bin) {
      const Scalar frequency = xy.frequencies.at(bin);
      const Complex cross = xy.cross.view()[bin];
      const Scalar xx = xy.xx.at(bin);
      const Scalar yy = xy.yy.at(bin);
      if (!std::isfinite(frequency) || !std::isfinite(cross.real()) ||
          !std::isfinite(cross.imag()) || !std::isfinite(xx) ||
          !std::isfinite(yy)) {
        return failure<Vector>(ErrorCode::NonFiniteInput,
                               "cross-spectrum contains a non-finite value");
      }
      auto signedBin = static_cast<Wide>(bin);
      if (xy.side == SpectrumSide::two && bin > (bins - 1U) / 2U) {
        signedBin -= static_cast<Wide>(bins);
      }
      const Wide expectedFrequency = signedBin * static_cast<Wide>(xy.step);
      const Wide frequencyTolerance =
          16.0L * static_cast<Wide>(std::numeric_limits<Scalar>::epsilon()) *
          std::max(static_cast<Wide>(xy.step), std::abs(expectedFrequency));
      if (std::abs(static_cast<Wide>(frequency) - expectedFrequency) >
          frequencyTolerance) {
        return failure<Vector>(
            ErrorCode::InvalidDomain,
            "cross-spectrum frequencies do not match its bin metadata");
      }
      if (!(xx > 0.0) || !(yy > 0.0)) {
        return failure<Vector>(
            ErrorCode::InvalidDomain,
            "coherence requires positive auto-spectral power in every bin");
      }
      Scalar value = 0.0;
      if (!scaledCoherence(cross, xx, yy, value)) {
        return failure<Vector>(ErrorCode::NonFiniteResult,
                               "coherence is not representable");
      }
      if (value > 1.0 + tolerance) {
        return failure<Vector>(ErrorCode::InvalidDomain,
                               "cross-spectrum violates the coherence bound");
      }
      result.at(bin) = std::min(value, 1.0);
    }
    return Result<Vector>::success(std::move(result));
  } catch (const std::bad_alloc&) {
    return failure<Vector>(ErrorCode::ResourceLimit,
                           "coherence allocation failed");
  } catch (const std::length_error&) {
    return failure<Vector>(ErrorCode::ResourceLimit,
                           "coherence storage extent is not representable");
  }
}

} // namespace vss::math::signal
