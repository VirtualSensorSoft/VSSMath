#include "ConvolutionDetail.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <new>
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
#include <vss/math/signal/Dependence.hpp>
#include <vss/math/signal/Filtering.hpp>
#include <vss/math/signal/Fourier.hpp>

namespace vss::math::signal::detail {
namespace {

using Wide = long double;
using U64 = std::uint64_t;

[[nodiscard]] Result<Vector> failure(ErrorCode code, const char* message) {
  return Result<Vector>::failure(code, message);
}

[[nodiscard]] bool knownMode(ConvolutionMode mode) noexcept {
  return mode == ConvolutionMode::full || mode == ConvolutionMode::same ||
         mode == ConvolutionMode::valid;
}

[[nodiscard]] bool checkedAdd(Extent a, Extent b, Extent& result) noexcept {
  if (b > std::numeric_limits<Extent>::max() - a) {
    return false;
  }
  result = a + b;
  return true;
}

[[nodiscard]] bool checkedMultiply(Extent a, Extent b,
                                   Extent& result) noexcept {
  if (a != 0U && b > std::numeric_limits<Extent>::max() / a) {
    return false;
  }
  result = a * b;
  return true;
}

[[nodiscard]] bool powerOfTwoAtLeast(Extent requested,
                                     Extent& padded) noexcept {
  padded = 1U;
  while (padded < requested) {
    if (padded > std::numeric_limits<Extent>::max() / 2U) {
      return false;
    }
    padded *= 2U;
  }
  return true;
}

// Compare 64-bit products exactly without relying on compiler-specific wide
// integers. Each product is represented as a high/low pair of 32-bit limbs.
struct Product final {
  U64 high{};
  U64 low{};
};

[[nodiscard]] Product multiplyWide(U64 a, U64 b) noexcept {
  constexpr U64 mask = 0xffffffffULL;
  const U64 a0 = a & mask;
  const U64 a1 = a >> 32U;
  const U64 b0 = b & mask;
  const U64 b1 = b >> 32U;
  const U64 p00 = a0 * b0;
  const U64 p01 = a0 * b1;
  const U64 p10 = a1 * b0;
  const U64 p11 = a1 * b1;
  const U64 middle = (p00 >> 32U) + (p01 & mask) + (p10 & mask);
  return {.high = p11 + (p01 >> 32U) + (p10 >> 32U) + (middle >> 32U),
          .low = (middle << 32U) | (p00 & mask)};
}

[[nodiscard]] bool greaterThan(U64 a, U64 b, U64 c, U64 d) noexcept {
  const Product lhs = multiplyWide(a, b);
  const Product rhs = multiplyWide(c, d);
  return lhs.high > rhs.high || (lhs.high == rhs.high && lhs.low > rhs.low);
}

[[nodiscard]] bool shouldUseFft(Extent n, Extent m, Extent padded) noexcept {
  if (n > std::numeric_limits<U64>::max() ||
      m > std::numeric_limits<U64>::max() ||
      padded > std::numeric_limits<U64>::max()) {
    return false;
  }
  unsigned log2 = 0U;
  for (Extent value = padded; value > 1U; value >>= 1U) {
    ++log2;
  }
  const U64 factor = U64{16} * (U64{1} + static_cast<U64>(log2));
  if (padded > std::numeric_limits<U64>::max() / factor) {
    return false;
  }
  return greaterThan(static_cast<U64>(n), static_cast<U64>(m),
                     static_cast<U64>(padded), factor);
}

struct Crop final {
  Extent first{};
  Extent count{};
};

[[nodiscard]] bool cropFor(Extent n, Extent m, Extent full,
                           ConvolutionMode mode, Crop& crop) noexcept {
  switch (mode) {
  case ConvolutionMode::full:
    crop = {.first = 0U, .count = full};
    return true;
  case ConvolutionMode::same:
    crop = {.first = (m - 1U) / 2U, .count = n};
    return true;
  case ConvolutionMode::valid:
    if (n < m) {
      return false;
    }
    crop = {.first = m - 1U, .count = n - m + 1U};
    return true;
  }
  return false;
}

[[nodiscard]] bool bytesFor(Extent values, Extent lags, Extent counts,
                            Extent workspace, Extent& bytes) noexcept {
  Extent total = 0U;
  Extent part = 0U;
  return checkedMultiply(values, sizeof(Scalar), total) &&
         checkedMultiply(lags, sizeof(std::int64_t), part) &&
         checkedAdd(total, part, total) &&
         checkedMultiply(counts, sizeof(Index), part) &&
         checkedAdd(total, part, total) &&
         checkedMultiply(workspace, sizeof(Complex), part) &&
         checkedAdd(total, part, bytes);
}

[[nodiscard]] bool inputsFinite(ConstVectorView x, ConstVectorView h) noexcept {
  for (Extent i = 0U; i < x.size(); ++i) {
    if (!std::isfinite(x.at(i))) {
      return false;
    }
  }
  for (Extent i = 0U; i < h.size(); ++i) {
    if (!std::isfinite(h.at(i))) {
      return false;
    }
  }
  return true;
}

class ScaledSum final {
public:
  void add(Scalar left, Scalar right) noexcept {
    if (left == 0.0 || right == 0.0) {
      return;
    }
    int leftExponent = 0;
    int rightExponent = 0;
    const Wide product = static_cast<Wide>(std::frexp(left, &leftExponent)) *
                         static_cast<Wide>(std::frexp(right, &rightExponent));
    const int productExponent = leftExponent + rightExponent;
    if (!initialized_) {
      exponent_ = productExponent;
      initialized_ = true;
    } else if (productExponent > exponent_) {
      const int shift = exponent_ - productExponent;
      sum_ = std::scalbn(sum_, shift);
      correction_ = std::scalbn(correction_, shift);
      exponent_ = productExponent;
    }
    const Wide aligned = std::scalbn(product, productExponent - exponent_);
    const Wide next = sum_ + aligned;
    if (std::abs(sum_) >= std::abs(aligned)) {
      correction_ += (sum_ - next) + aligned;
    } else {
      correction_ += (aligned - next) + sum_;
    }
    sum_ = next;
  }

  [[nodiscard]] Scalar value() const noexcept {
    if (!initialized_) {
      return 0.0;
    }
    const Wide result = std::scalbn(sum_ + correction_, exponent_);
    return static_cast<Scalar>(result);
  }

private:
  Wide sum_{};
  Wide correction_{};
  int exponent_{};
  bool initialized_{};
};

[[nodiscard]] Scalar directCoefficient(ConstVectorView x, ConstVectorView h,
                                       Extent fullIndex,
                                       bool reverseSecond) noexcept {
  const Extent firstX =
      fullIndex >= h.size() - 1U ? fullIndex - (h.size() - 1U) : 0U;
  const Extent lastX = std::min(x.size() - 1U, fullIndex);
  ScaledSum sum;
  for (Extent i = firstX; i <= lastX; ++i) {
    const Extent hIndex = fullIndex - i;
    const Extent sourceIndex = reverseSecond ? h.size() - 1U - hIndex : hIndex;
    sum.add(x.at(i), h.at(sourceIndex));
  }
  return sum.value();
}

[[nodiscard]] Result<Vector> calculateDirect(ConstVectorView x,
                                             ConstVectorView h, Crop crop,
                                             bool reverseSecond) {
  Vector output(crop.count);
  for (Extent i = 0U; i < crop.count; ++i) {
    const Scalar value = directCoefficient(x, h, crop.first + i, reverseSecond);
    if (!std::isfinite(value)) {
      return failure(ErrorCode::NonFiniteResult,
                     "convolution result is outside the finite range");
    }
    output.at(i) = value;
  }
  return Result<Vector>::success(std::move(output));
}

[[nodiscard]] int maximumExponent(ConstVectorView values) {
  int maximum = std::numeric_limits<int>::min();
  for (Extent i = 0U; i < values.size(); ++i) {
    const Scalar value = values.at(i);
    if (value != 0.0) {
      int exponent = 0;
      static_cast<void>(std::frexp(value, &exponent));
      maximum = std::max(maximum, exponent);
    }
  }
  return maximum == std::numeric_limits<int>::min() ? 0 : maximum;
}

[[nodiscard]] Wide l1Norm(std::span<const Complex> values) noexcept {
  Wide norm = 0.0L;
  for (const Complex& value : values) {
    norm += std::abs(static_cast<Wide>(value.real()));
  }
  return norm;
}

[[nodiscard]] Result<Vector> calculateFft(ConstVectorView x, ConstVectorView h,
                                          Crop crop, Extent padded,
                                          Limits limits, bool reverseSecond) {
  const int exponentX = maximumExponent(x);
  const int exponentH = maximumExponent(h);
  std::vector<Complex> inputX(padded);
  std::vector<Complex> inputH(padded);
  for (Extent i = 0U; i < x.size(); ++i) {
    inputX[i] = {std::scalbn(x.at(i), -exponentX), 0.0};
  }
  for (Extent i = 0U; i < h.size(); ++i) {
    const Extent sourceIndex = reverseSecond ? h.size() - 1U - i : i;
    inputH[i] = {std::scalbn(h.at(sourceIndex), -exponentH), 0.0};
  }
  const Wide norms = l1Norm(inputX) * l1Norm(inputH);

  // The two padded inputs plus the C049 radix-2 transform's output and
  // scratch are live together. The product/inverse phase fits the same 6P
  // complex ceiling; the public function preflights this peak before entry.
  const Limits fftLimits{
      .elements = limits.elements, .bytes = limits.bytes, .evaluations = 0U};
  auto spectrumX = fft(inputX, fftLimits);
  if (!spectrumX) {
    return failure(spectrumX.status().code(),
                   "forward FFT failed within the admitted convolution budget");
  }
  auto spectrumH = fft(inputH, fftLimits);
  if (!spectrumH) {
    return failure(
        spectrumH.status().code(),
        "second forward FFT failed within the admitted convolution budget");
  }
  ComplexVector spectrumXValues = std::move(spectrumX).value();
  ComplexVector spectrumHValues = std::move(spectrumH).value();
  std::vector<Complex> product(padded);
  for (Extent i = 0U; i < padded; ++i) {
    product[i] = spectrumXValues.view()[i] * spectrumHValues.view()[i];
  }
  spectrumXValues = ComplexVector{};
  spectrumHValues = ComplexVector{};
  auto inverse = ifft(product, fftLimits);
  if (!inverse) {
    return failure(inverse.status().code(),
                   "inverse FFT failed within the admitted convolution budget");
  }

  const Wide error = 512.0L * std::numeric_limits<Scalar>::epsilon() *
                     (1.0L + static_cast<Wide>(std::countr_zero(padded))) *
                     norms;
  // countr_zero(P) equals log2(P) for the checked positive power-of-two P.
  Vector output(crop.count);
  const int scaleExponent = exponentX + exponentH;
  for (Extent i = 0U; i < crop.count; ++i) {
    const Extent index = crop.first + i;
    const Wide normalized = inverse.value().view()[index].real();
    const Wide restored = std::scalbn(normalized, scaleExponent);
    auto value = static_cast<Scalar>(restored);
    const Wide restoredError = std::scalbn(error, scaleExponent);
    if (!std::isfinite(value) || !std::isfinite(restoredError) ||
        std::abs(restored) >
            static_cast<Wide>(std::numeric_limits<Scalar>::max()) -
                restoredError) {
      value = directCoefficient(x, h, index, reverseSecond);
    }
    if (!std::isfinite(value)) {
      return failure(ErrorCode::NonFiniteResult,
                     "convolution result is outside the finite range");
    }
    output.at(i) = value;
  }
  return Result<Vector>::success(std::move(output));
}

} // namespace

Result<Vector> convolveImpl(ConstVectorView x, ConstVectorView h,
                            ConvolutionMode mode, Limits limits,
                            bool reverseSecond, bool includeLagMetadata,
                            ConvolutionBackend* backend) {
  if (backend != nullptr) {
    *backend = ConvolutionBackend::direct;
  }
  if (x.empty() || h.empty()) {
    return failure(ErrorCode::InsufficientSamples,
                   "convolution requires non-empty inputs");
  }
  if (!knownMode(mode)) {
    return failure(ErrorCode::InvalidDomain, "unknown convolution mode");
  }
  if (mode == ConvolutionMode::valid && x.size() < h.size()) {
    return failure(ErrorCode::InvalidDomain,
                   "valid convolution requires first input length >= second");
  }
  if (!inputsFinite(x, h)) {
    return failure(ErrorCode::NonFiniteInput,
                   "convolution inputs must be finite");
  }
  Extent full = 0U;
  if (!checkedAdd(x.size(), h.size() - 1U, full)) {
    return failure(ErrorCode::SizeOverflow,
                   "full convolution extent is not representable");
  }
  Crop crop{};
  if (!cropFor(x.size(), h.size(), full, mode, crop)) {
    return failure(ErrorCode::InvalidDomain, "invalid convolution crop");
  }
  Extent outputElements = crop.count;
  Extent bytes = 0U;
  if (includeLagMetadata) {
    if (!checkedMultiply(crop.count, 3U, outputElements)) {
      return failure(ErrorCode::SizeOverflow,
                     "correlation output extent is not representable");
    }
  }
  if (outputElements > limits.elements ||
      !bytesFor(crop.count, includeLagMetadata ? crop.count : 0U,
                includeLagMetadata ? crop.count : 0U, 0U, bytes) ||
      bytes > limits.bytes) {
    return failure(ErrorCode::ResourceLimit,
                   "convolution output exceeds configured limits");
  }

  Extent padded = 0U;
  const bool paddedValid = powerOfTwoAtLeast(full, padded);
  const bool fftChosen =
      paddedValid && shouldUseFft(x.size(), h.size(), padded);
  Extent fftBytes = 0U;
  Extent fftComplex = 0U;
  // C049's radix-2 transform keeps a P-sized output and a P-sized scratch;
  // two caller inputs, product and inverse storage add four more P arrays.
  const bool fftStorageValid =
      paddedValid && checkedMultiply(padded, 6U, fftComplex) &&
      bytesFor(crop.count, includeLagMetadata ? crop.count : 0U,
               includeLagMetadata ? crop.count : 0U, fftComplex, fftBytes) &&
      padded <= limits.elements && fftBytes <= limits.bytes;
  if (fftChosen && fftStorageValid) {
    if (backend != nullptr) {
      *backend = ConvolutionBackend::fft;
    }
    try {
      return calculateFft(x, h, crop, padded, limits, reverseSecond);
    } catch (const std::bad_alloc&) {
      return failure(ErrorCode::ResourceLimit,
                     "convolution FFT workspace allocation failed");
    } catch (const std::length_error&) {
      return failure(ErrorCode::ResourceLimit,
                     "convolution FFT workspace extent is unavailable");
    }
  }
  try {
    return calculateDirect(x, h, crop, reverseSecond);
  } catch (const std::bad_alloc&) {
    return failure(ErrorCode::ResourceLimit,
                   "convolution output allocation failed");
  } catch (const std::length_error&) {
    return failure(ErrorCode::ResourceLimit,
                   "convolution output extent is unavailable");
  }
}

} // namespace vss::math::signal::detail

namespace vss::math::signal {

Result<Vector> convolve(ConstVectorView x, ConstVectorView h,
                        ConvolutionMode mode, Limits limits) {
  return detail::convolveImpl(x, h, mode, limits, false, false, nullptr);
}

Result<LagSeries> correlate(ConstVectorView x, ConstVectorView y,
                            ConvolutionMode mode, Limits limits) {
  // Preserve the common validation precedence before checking whether the
  // signed lag domain can represent the requested samples.
  const bool validMode = mode == ConvolutionMode::full ||
                         mode == ConvolutionMode::same ||
                         mode == ConvolutionMode::valid;
  if (x.empty() || y.empty() || !validMode ||
      (mode == ConvolutionMode::valid && x.size() < y.size())) {
    auto invalid =
        detail::convolveImpl(x, y, mode, limits, true, true, nullptr);
    return Result<LagSeries>::failure(invalid.status().code(),
                                      std::string(invalid.status().message()));
  }
  for (Extent i = 0U; i < x.size(); ++i) {
    if (!std::isfinite(x.at(i))) {
      return Result<LagSeries>::failure(ErrorCode::NonFiniteInput,
                                        "correlation inputs must be finite");
    }
  }
  for (Extent i = 0U; i < y.size(); ++i) {
    if (!std::isfinite(y.at(i))) {
      return Result<LagSeries>::failure(ErrorCode::NonFiniteInput,
                                        "correlation inputs must be finite");
    }
  }
  const auto signedMaximum =
      static_cast<Extent>(std::numeric_limits<std::int64_t>::max());
  if (y.size() - 1U > signedMaximum || x.size() - 1U > signedMaximum) {
    return Result<LagSeries>::failure(ErrorCode::ResourceLimit,
                                      "correlation lag is not representable");
  }
  auto values = detail::convolveImpl(x, y, mode, limits, true, true, nullptr);
  if (!values) {
    return Result<LagSeries>::failure(values.status().code(),
                                      std::string(values.status().message()));
  }
  const Extent count = values.value().size();
  Extent fullStart = 0U;
  if (mode == ConvolutionMode::same) {
    fullStart = (y.size() - 1U) / 2U;
  } else if (mode == ConvolutionMode::valid) {
    fullStart = y.size() - 1U;
  }
  std::vector<std::int64_t> lags;
  std::vector<Index> overlap;
  try {
    lags.resize(count);
    overlap.resize(count);
  } catch (const std::bad_alloc&) {
    return Result<LagSeries>::failure(ErrorCode::ResourceLimit,
                                      "correlation metadata allocation failed");
  } catch (const std::length_error&) {
    return Result<LagSeries>::failure(
        ErrorCode::ResourceLimit, "correlation metadata extent unavailable");
  }
  for (Extent i = 0U; i < count; ++i) {
    const Extent fullIndex = fullStart + i;
    const Extent first =
        fullIndex >= y.size() - 1U ? fullIndex - (y.size() - 1U) : 0U;
    const Extent last = std::min(x.size() - 1U, fullIndex);
    lags[i] = fullIndex >= y.size() - 1U
                  ? static_cast<std::int64_t>(fullIndex - (y.size() - 1U))
                  : -static_cast<std::int64_t>((y.size() - 1U) - fullIndex);
    overlap[i] = last - first + 1U;
  }
  try {
    return Result<LagSeries>::success(LagSeries(
        std::move(lags), std::move(values).value(), std::move(overlap)));
  } catch (const std::bad_alloc&) {
    return Result<LagSeries>::failure(ErrorCode::ResourceLimit,
                                      "correlation result allocation failed");
  }
}

} // namespace vss::math::signal
