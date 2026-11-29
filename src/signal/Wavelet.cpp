#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>
#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/signal/TimeFrequency.hpp>
#include <vss/math/signal/Wavelet.hpp>

namespace vss::math::signal {
namespace {

using Wide = long double;

template <class T> Result<T> failure(ErrorCode code, const char* message) {
  return Result<T>::failure(code, message);
}

struct FilterBank final {
  std::array<Scalar, 4U> low{};
  std::array<Scalar, 4U> high{};
  Extent length = 0U;
};

bool validKind(WaveletKind kind) {
  return kind == WaveletKind::haar || kind == WaveletKind::daubechies_four;
}

bool validExtension(Extension extension) {
  return extension == Extension::periodic || extension == Extension::symmetric;
}

FilterBank filterBank(WaveletKind kind) {
  FilterBank bank;
  if (kind == WaveletKind::haar) {
    const Scalar tap = 1.0 / std::sqrt(2.0);
    bank.low[0U] = tap;
    bank.low[1U] = tap;
    bank.length = 2U;
  } else {
    const Scalar rootThree = std::sqrt(3.0);
    const Scalar denominator = 4.0 * std::sqrt(2.0);
    bank.low[0U] = (1.0 + rootThree) / denominator;
    bank.low[1U] = (3.0 + rootThree) / denominator;
    bank.low[2U] = (3.0 - rootThree) / denominator;
    bank.low[3U] = (1.0 - rootThree) / denominator;
    bank.length = 4U;
  }
  for (Extent k = 0U; k < bank.length; ++k) {
    bank.high[k] = (k % 2U == 0U ? 1.0 : -1.0) * bank.low[bank.length - 1U - k];
  }
  return bank;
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

bool accumulateBytes(Extent count, Extent width, Extent& total) {
  Extent bytes = 0U;
  return checkedMultiply(count, width, bytes) &&
         checkedAdd(total, bytes, total);
}

bool withinBytes(Extent scalarPeak, Extent metadataBytes, Limits limits) {
  Extent scalarBytes = 0U;
  Extent totalBytes = 0U;
  return checkedMultiply(scalarPeak, sizeof(Scalar), scalarBytes) &&
         checkedAdd(scalarBytes, metadataBytes, totalBytes) &&
         totalBytes <= limits.bytes;
}

struct ForwardLayout final {
  Extent detailElements = 0U;
  Extent approximationElements = 0U;
  Extent outputElements = 0U;
  Extent peakScalars = 0U;
  Extent metadataBytes = 0U;
};

bool makeForwardLayout(Extent inputLength, const WaveletSpec& spec,
                       const FilterBank& bank, Limits limits,
                       ForwardLayout& layout, ErrorCode& error) {
  Extent currentLength = inputLength;
  Extent previousApproximation = 0U;
  Extent detailElements = 0U;
  Extent peak = 0U;
  for (Index level = 0U; level < spec.levels; ++level) {
    if (currentLength < bank.length) {
      error = ErrorCode::InvalidDomain;
      return false;
    }
    Extent stageLength = 0U;
    if (!checkedAdd(currentLength, currentLength % 2U, stageLength)) {
      error = ErrorCode::SizeOverflow;
      return false;
    }
    const Extent half = stageLength / 2U;
    if (!checkedAdd(detailElements, half, detailElements)) {
      error = ErrorCode::SizeOverflow;
      return false;
    }
    Extent stagePeak = 0U;
    if (!checkedAdd(detailElements, half, stagePeak) ||
        !checkedAdd(stagePeak, previousApproximation, stagePeak)) {
      error = ErrorCode::SizeOverflow;
      return false;
    }
    peak = std::max(peak, stagePeak);
    previousApproximation = half;
    currentLength = half;
  }

  const Extent approximationElements =
      spec.levels == 0U ? inputLength : previousApproximation;
  Extent outputElements = 0U;
  if (!checkedAdd(detailElements, approximationElements, outputElements)) {
    error = ErrorCode::SizeOverflow;
    return false;
  }
  Extent duplicateDetails = 0U;
  if (!checkedMultiply(detailElements, 2U, duplicateDetails) ||
      !checkedAdd(duplicateDetails, approximationElements, duplicateDetails)) {
    error = ErrorCode::SizeOverflow;
    return false;
  }
  peak = std::max(peak, duplicateDetails);
  if (spec.levels == 0U) {
    peak = approximationElements;
  }

  Extent metadataBytes = 0U;
  Extent vectorCount = 0U;
  Extent extentCount = 0U;
  if (!checkedMultiply(spec.levels, 2U, vectorCount) ||
      !checkedMultiply(spec.levels, 2U, extentCount) ||
      !accumulateBytes(vectorCount, sizeof(Vector), metadataBytes) ||
      !accumulateBytes(extentCount, sizeof(Extent), metadataBytes)) {
    error = ErrorCode::SizeOverflow;
    return false;
  }
  if (outputElements > limits.elements ||
      !withinBytes(peak, metadataBytes, limits)) {
    error = ErrorCode::ResourceLimit;
    return false;
  }
  layout = ForwardLayout{.detailElements = detailElements,
                         .approximationElements = approximationElements,
                         .outputElements = outputElements,
                         .peakScalars = peak,
                         .metadataBytes = metadataBytes};
  return true;
}

Scalar extendedSample(ConstVectorView samples, Extent index,
                      Extension extension) {
  if (index < samples.size()) {
    return samples.at(index);
  }
  return extension == Extension::periodic ? samples.at(0U)
                                          : samples.at(samples.size() - 1U);
}

bool scaledDot(ConstVectorView samples, Extent stageLength, Extent pair,
               const std::array<Scalar, 4U>& taps, Extent tapCount,
               Extension extension, Scalar& result) {
  const Extent origin = pair * 2U;
  Scalar scale = 0.0;
  for (Extent k = 0U; k < tapCount; ++k) {
    const Extent index = (origin + k) % stageLength;
    scale =
        std::max(scale, std::abs(extendedSample(samples, index, extension)));
  }
  if (scale == 0.0) {
    result = 0.0;
    return true;
  }

  Wide sum = 0.0L;
  Wide correction = 0.0L;
  for (Extent k = 0U; k < tapCount; ++k) {
    const Extent index = (origin + k) % stageLength;
    const Wide term =
        static_cast<Wide>(taps[k]) *
        (static_cast<Wide>(extendedSample(samples, index, extension)) /
         static_cast<Wide>(scale));
    const Wide adjusted = term - correction;
    const Wide next = sum + adjusted;
    correction = (next - sum) - adjusted;
    sum = next;
  }
  const Wide maximum = static_cast<Wide>(std::numeric_limits<Scalar>::max());
  if (!std::isfinite(sum) ||
      (sum != 0.0L && static_cast<Wide>(scale) > maximum / std::abs(sum))) {
    return false;
  }
  const Wide value = static_cast<Wide>(scale) * sum;
  if (!std::isfinite(value) || std::abs(value) > maximum) {
    return false;
  }
  result = static_cast<Scalar>(value);
  return std::isfinite(result);
}

bool addBandContribution(Wide& sum, Wide& correction, Scalar tap,
                         Scalar coefficient, Scalar scale) {
  const Wide term = static_cast<Wide>(tap) *
                    (static_cast<Wide>(coefficient) / static_cast<Wide>(scale));
  const Wide adjusted = term - correction;
  const Wide next = sum + adjusted;
  correction = (next - sum) - adjusted;
  sum = next;
  return std::isfinite(sum);
}

bool scaledSynthesisSample(ConstVectorView approximation,
                           ConstVectorView detail, Extent stageLength,
                           Extent sample, const FilterBank& bank,
                           Scalar& result) {
  Scalar scale = 0.0;
  for (Extent k = 0U; k < bank.length; ++k) {
    if (sample % 2U != k % 2U) {
      continue;
    }
    const Extent shifted =
        sample >= k ? sample - k : stageLength - (k - sample);
    const Extent pair = shifted / 2U;
    scale = std::max(scale, std::abs(approximation.at(pair)));
    scale = std::max(scale, std::abs(detail.at(pair)));
  }
  if (scale == 0.0) {
    result = 0.0;
    return true;
  }

  Wide sum = 0.0L;
  Wide correction = 0.0L;
  for (Extent k = 0U; k < bank.length; ++k) {
    if (sample % 2U != k % 2U) {
      continue;
    }
    const Extent shifted =
        sample >= k ? sample - k : stageLength - (k - sample);
    const Extent pair = shifted / 2U;
    if (!addBandContribution(sum, correction, bank.low[k],
                             approximation.at(pair), scale) ||
        !addBandContribution(sum, correction, bank.high[k], detail.at(pair),
                             scale)) {
      return false;
    }
  }

  const Wide maximum = static_cast<Wide>(std::numeric_limits<Scalar>::max());
  if (sum != 0.0L && static_cast<Wide>(scale) > maximum / std::abs(sum)) {
    return false;
  }
  const Wide value = static_cast<Wide>(scale) * sum;
  if (!std::isfinite(value) || std::abs(value) > maximum) {
    return false;
  }
  result = static_cast<Scalar>(value);
  return std::isfinite(result);
}

} // namespace

Result<WaveletBands> dwt(ConstVectorView samples, const WaveletSpec& spec,
                         Limits limits) {
  if (!validKind(spec.kind) || !validExtension(spec.extension)) {
    return failure<WaveletBands>(ErrorCode::InvalidDomain,
                                 "wavelet family or extension is unsupported");
  }
  for (Extent i = 0U; i < samples.size(); ++i) {
    if (!std::isfinite(samples.at(i))) {
      return failure<WaveletBands>(ErrorCode::NonFiniteInput,
                                   "wavelet input contains a non-finite value");
    }
  }

  const FilterBank bank = filterBank(spec.kind);
  ForwardLayout layout;
  ErrorCode layoutError = ErrorCode::None;
  if (!makeForwardLayout(samples.size(), spec, bank, limits, layout,
                         layoutError)) {
    const char* message = layoutError == ErrorCode::InvalidDomain
                              ? "wavelet stage is shorter than its filter"
                          : layoutError == ErrorCode::ResourceLimit
                              ? "wavelet output or workspace exceeds limits"
                              : "wavelet extent arithmetic overflowed";
    return failure<WaveletBands>(layoutError, message);
  }

  std::vector<Vector> detailLevels;
  std::vector<Extent> inputLengths;
  detailLevels.reserve(spec.levels);
  inputLengths.reserve(spec.levels);
  Vector currentOwned;
  ConstVectorView current = samples;
  for (Index level = 0U; level < spec.levels; ++level) {
    const Extent originalLength = current.size();
    const Extent stageLength = originalLength + originalLength % 2U;
    const Extent half = stageLength / 2U;
    Vector approximation(half, 0.0);
    Vector detail(half, 0.0);
    for (Extent pair = 0U; pair < half; ++pair) {
      Scalar low = 0.0;
      Scalar high = 0.0;
      if (!scaledDot(current, stageLength, pair, bank.low, bank.length,
                     spec.extension, low) ||
          !scaledDot(current, stageLength, pair, bank.high, bank.length,
                     spec.extension, high)) {
        return failure<WaveletBands>(
            ErrorCode::NonFiniteResult,
            "wavelet analysis produced an unrepresentable coefficient");
      }
      approximation.at(pair) = low;
      detail.at(pair) = high;
    }
    inputLengths.push_back(originalLength);
    detailLevels.push_back(std::move(detail));
    currentOwned = std::move(approximation);
    current = currentOwned.view();
  }

  if (spec.levels == 0U) {
    currentOwned = Vector(samples.size(), 0.0);
    for (Extent i = 0U; i < samples.size(); ++i) {
      currentOwned.at(i) = samples.at(i);
    }
  }
  auto ownedDetails = Array<Vector>::copy(detailLevels, limits);
  if (!ownedDetails) {
    return failure<WaveletBands>(ownedDetails.status().code(),
                                 "wavelet detail ownership failed");
  }
  auto ownedLengths = Array<Extent>::copy(inputLengths, limits);
  if (!ownedLengths) {
    return failure<WaveletBands>(ownedLengths.status().code(),
                                 "wavelet extent metadata ownership failed");
  }
  return Result<WaveletBands>::success(
      WaveletBands{.approximation = std::move(currentOwned),
                   .details = std::move(ownedDetails).value(),
                   .input_lengths = std::move(ownedLengths).value(),
                   .spec = spec});
}

Result<Vector> idwt(const WaveletBands& bands, Limits limits) {
  if (!validKind(bands.spec.kind) || !validExtension(bands.spec.extension)) {
    return failure<Vector>(ErrorCode::InvalidDomain,
                           "saved wavelet family or extension is unsupported");
  }
  const auto lengths = bands.input_lengths.view();
  const auto details = bands.details.view();
  if (bands.spec.levels != lengths.size() ||
      bands.spec.levels != details.size()) {
    return failure<Vector>(ErrorCode::DimensionMismatch,
                           "wavelet level metadata is inconsistent");
  }
  const FilterBank bank = filterBank(bands.spec.kind);
  Extent expectedInput = 0U;
  Extent maximumHalf = 0U;
  for (Index level = 0U; level < bands.spec.levels; ++level) {
    const Extent n = lengths[level];
    if (n < bank.length) {
      return failure<Vector>(ErrorCode::InvalidDomain,
                             "saved wavelet stage is shorter than its filter");
    }
    Extent stageLength = 0U;
    if (!checkedAdd(n, n % 2U, stageLength)) {
      return failure<Vector>(ErrorCode::SizeOverflow,
                             "saved wavelet stage extent overflowed");
    }
    const Extent half = stageLength / 2U;
    if (details[level].size() != half || (level > 0U && n != expectedInput)) {
      return failure<Vector>(ErrorCode::DimensionMismatch,
                             "wavelet detail extent or level chain is invalid");
    }
    expectedInput = half;
    maximumHalf = std::max(maximumHalf, half);
  }
  const Extent originalLength =
      bands.spec.levels == 0U ? bands.approximation.size() : lengths[0U];
  if (bands.approximation.size() != expectedInput && bands.spec.levels > 0U) {
    return failure<Vector>(ErrorCode::DimensionMismatch,
                           "wavelet approximation extent is inconsistent");
  }
  for (Extent i = 0U; i < bands.approximation.size(); ++i) {
    if (!std::isfinite(bands.approximation.at(i))) {
      return failure<Vector>(
          ErrorCode::NonFiniteInput,
          "wavelet approximation contains a non-finite value");
    }
  }
  for (const Vector& detail : details) {
    for (Extent i = 0U; i < detail.size(); ++i) {
      if (!std::isfinite(detail.at(i))) {
        return failure<Vector>(ErrorCode::NonFiniteInput,
                               "wavelet detail contains a non-finite value");
      }
    }
  }

  Extent peakScalars = originalLength;
  if (!checkedAdd(peakScalars, maximumHalf, peakScalars)) {
    return failure<Vector>(ErrorCode::SizeOverflow,
                           "wavelet reconstruction workspace overflowed");
  }
  if (originalLength > limits.elements ||
      !withinBytes(peakScalars, 0U, limits)) {
    return failure<Vector>(
        ErrorCode::ResourceLimit,
        "wavelet reconstruction output or workspace exceeds limits");
  }
  if (bands.spec.levels == 0U) {
    Vector copy(bands.approximation.size(), 0.0);
    for (Extent i = 0U; i < copy.size(); ++i) {
      copy.at(i) = bands.approximation.at(i);
    }
    return Result<Vector>::success(std::move(copy));
  }

  Vector reconstructed;
  ConstVectorView current = bands.approximation.view();
  for (Index reverse = bands.spec.levels; reverse > 0U; --reverse) {
    const Index level = reverse - 1U;
    const Extent n = lengths[level];
    Extent stageLength = 0U;
    if (!checkedAdd(n, n % 2U, stageLength)) {
      return failure<Vector>(ErrorCode::SizeOverflow,
                             "wavelet synthesis stage extent overflowed");
    }
    const ConstVectorView detail = details[level].view();
    Vector stage(n, 0.0);
    for (Extent sample = 0U; sample < n; ++sample) {
      Scalar value = 0.0;
      if (!scaledSynthesisSample(current, detail, stageLength, sample, bank,
                                 value)) {
        return failure<Vector>(
            ErrorCode::NonFiniteResult,
            "wavelet synthesis produced an unrepresentable sample");
      }
      stage.at(sample) = value;
    }
    reconstructed = std::move(stage);
    current = reconstructed.view();
  }
  return Result<Vector>::success(std::move(reconstructed));
}

} // namespace vss::math::signal
