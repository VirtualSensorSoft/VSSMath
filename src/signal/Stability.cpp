#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/signal/Series.hpp>
#include <vss/math/signal/Stability.hpp>

namespace vss::math::signal {
namespace {

using Wide = long double;

class CompensatedSum final {
public:
  void add(Wide value) {
    const Wide next = sum + value;
    correction += std::abs(sum) >= std::abs(value) ? (sum - next) + value
                                                   : (value - next) + sum;
    sum = next;
  }

  [[nodiscard]] Wide value() const { return sum + correction; }

private:
  Wide sum{};
  Wide correction{};
};

Result<Scalar> validateSeries(const SeriesView& series) {
  const auto times = series.times();
  const auto rows = series.rows();
  const auto valid = series.valid();
  if (rows.columns() != 1U || times.size() != rows.rows() ||
      (!valid.empty() && valid.size() != times.size())) {
    return Result<Scalar>::failure(
        ErrorCode::DimensionMismatch,
        "expected one sample and mask entry per timestamp");
  }
  const Scalar step = series.uniformStep().value_or(0.0);
  if (!std::isfinite(step) || step <= 0.0) {
    return Result<Scalar>::failure(ErrorCode::InvalidDomain,
                                   "finite positive cadence required");
  }
  for (Index i = 0U; i < times.size(); ++i) {
    if (!std::isfinite(times.at(i))) {
      return Result<Scalar>::failure(ErrorCode::NonFiniteInput,
                                     "timestamps must be finite");
    }
    if (!valid.empty() && valid[i] != 1U) {
      return Result<Scalar>::failure(
          ErrorCode::InvalidDomain,
          "Allan groups require every sample to be valid");
    }
    if (!std::isfinite(rows.at(i, 0U))) {
      return Result<Scalar>::failure(ErrorCode::NonFiniteInput,
                                     "samples must be finite");
    }
    if (i == 0U) {
      continue;
    }
    const Wide elapsed = static_cast<Wide>(times.at(i)) - times.at(0U);
    const Wide expected = static_cast<Wide>(i) * step;
    const Wide tolerance =
        8.0L * std::numeric_limits<Scalar>::epsilon() *
        std::max({static_cast<Wide>(step), elapsed, expected});
    if (times.at(i) <= times.at(i - 1U) || !std::isfinite(elapsed) ||
        !std::isfinite(expected) || std::abs(elapsed - expected) > tolerance) {
      return Result<Scalar>::failure(ErrorCode::InvalidDomain,
                                     "timestamps disagree with cadence");
    }
  }
  return Result<Scalar>::success(step);
}

bool reserveBytes(Index count, Index width, Index& remaining) {
  if (count > remaining / width) {
    return false;
  }
  remaining -= count * width;
  return true;
}

// The count buffer and its owning copy coexist at the return boundary.
bool fitsStorage(Index rows, Index factors, Limits limits) {
  return factors <= limits.elements / 3U &&
         rows < std::vector<Wide>{}.max_size() &&
         factors <= std::min(std::vector<Index>{}.max_size(),
                             std::vector<Scalar>{}.max_size()) &&
         reserveBytes(factors, (2U * sizeof(Scalar)) + (2U * sizeof(Index)),
                      limits.bytes) &&
         reserveBytes(rows + 1U, sizeof(Wide), limits.bytes) &&
         reserveBytes((rows / 2U) + 1U, sizeof(Index), limits.bytes);
}

Wide normalizedSample(ConstMatrixView rows, Index index, int exponent) {
  return std::scalbn(static_cast<Wide>(rows.at(index, 0U)), -exponent);
}

// Pair corresponding samples before summing, so close levels are subtracted
// before they can lose precision in the group totals.
Wide directDifference(ConstMatrixView rows, Index start, Index factor,
                      int exponent) {
  CompensatedSum sum;
  for (Index i = start; i < start + factor; ++i) {
    sum.add(normalizedSample(rows, i + factor, exponent) -
            normalizedSample(rows, i, exponent));
  }
  return sum.value();
}

class ScaledSquares final {
public:
  void add(Wide value) {
    const Wide magnitude = std::abs(value);
    if (magnitude > scale) {
      const Wide ratio = scale / magnitude;
      squares = 1.0L + (squares * ratio * ratio);
      scale = magnitude;
    } else if (magnitude > 0.0L) {
      const Wide ratio = magnitude / scale;
      squares += ratio * ratio;
    }
  }

  [[nodiscard]] Wide rootMeanHalf(Index count) const {
    return scale * std::sqrt((squares / static_cast<Wide>(count)) * 0.5L);
  }

private:
  Wide scale{};
  Wide squares{};
};

Wide estimate(ConstMatrixView rows, std::span<const Wide> prefix, Index factor,
              Index pairs, Index stride, int exponent) {
  // The normalized centered samples have magnitude <= 2. Bound the
  // rounding in the compensated prefixes and their subsequent differences.
  constexpr Wide relativeAllowance = 1e-12L;
  constexpr Wide roundoff = 32.0L * std::numeric_limits<Wide>::epsilon();
  ScaledSquares squares;
  for (Index pair = 0U; pair < pairs; ++pair) {
    const Index start = pair * stride;
    const Index middle = start + factor;
    const Index end = middle + factor;
    Wide difference =
        (prefix[end] - prefix[middle]) - (prefix[middle] - prefix[start]);
    if (std::abs(difference) * relativeAllowance <=
        roundoff * static_cast<Wide>(end)) {
      difference = directDifference(rows, start, factor, exponent);
    }
    squares.add(difference / static_cast<Wide>(factor));
  }
  return std::scalbn(squares.rootMeanHalf(pairs), exponent);
}

} // namespace

Result<AllanResult> allanDeviation(const SeriesView& series,
                                   std::span<const Index> factors,
                                   AllanKind kind, Limits limits) {
  const auto cadence = validateSeries(series);
  if (!cadence) {
    return Result<AllanResult>::failure(
        cadence.status().code(), std::string{cadence.status().message()});
  }
  if (kind != AllanKind::overlapping && kind != AllanKind::nonoverlapping) {
    return Result<AllanResult>::failure(ErrorCode::InvalidDomain,
                                        "unknown Allan grouping convention");
  }
  const auto rows = series.rows();
  const Index size = rows.rows();
  if (factors.empty()) {
    return Result<AllanResult>::success({});
  }
  for (const Index factor : factors) {
    if (factor == 0U) {
      return Result<AllanResult>::failure(ErrorCode::InvalidDomain,
                                          "Allan factor must be positive");
    }
    if (factor > size / 2U) {
      return Result<AllanResult>::failure(
          ErrorCode::InsufficientSamples,
          "Allan factor requires two full groups");
    }
  }
  if (!fitsStorage(size, factors.size(), limits)) {
    return Result<AllanResult>::failure(
        ErrorCode::ResourceLimit, "Allan output and scratch exceed limits");
  }

  const auto scalarMax = static_cast<Wide>(std::numeric_limits<Scalar>::max());
  Scalar maxMagnitude = 0.0;
  bool constant = true;
  const Scalar first = rows.at(0U, 0U);
  for (Index i = 0U; i < size; ++i) {
    const Scalar value = rows.at(i, 0U);
    maxMagnitude = std::max(maxMagnitude, std::abs(value));
    constant = constant && value == first;
  }
  int exponent = 0;
  std::frexp(maxMagnitude, &exponent);
  std::vector<Wide> prefix(size + 1U);
  if (!constant) {
    const Wide origin = normalizedSample(rows, 0U, exponent);
    CompensatedSum sum;
    for (Index i = 0U; i < size; ++i) {
      sum.add(normalizedSample(rows, i, exponent) - origin);
      prefix[i + 1U] = sum.value();
    }
  }

  AllanResult result{.interval = Vector(factors.size()),
                     .deviation = Vector(factors.size()),
                     .eligible_pairs = {},
                     .intervals = {}};
  std::vector<Index> counts(factors.size());
  std::vector<Index> cached((size / 2U) + 1U, factors.size());
  for (Index i = 0U; i < factors.size(); ++i) {
    const Index factor = factors[i];
    if (cached[factor] != factors.size()) {
      const Index previous = cached[factor];
      result.interval.at(i) = result.interval.at(previous);
      result.deviation.at(i) = result.deviation.at(previous);
      counts[i] = counts[previous];
      continue;
    }
    const bool overlapping = kind == AllanKind::overlapping;
    const Index pairs =
        overlapping ? size - (2U * factor) + 1U : (size / factor) - 1U;
    const Wide interval = static_cast<Wide>(cadence.value()) * factor;
    const Wide deviation = constant
                               ? 0.0L
                               : estimate(rows, prefix, factor, pairs,
                                          overlapping ? 1U : factor, exponent);
    if (!std::isfinite(interval) || interval > scalarMax ||
        !std::isfinite(deviation) || deviation > scalarMax) {
      return Result<AllanResult>::failure(
          ErrorCode::NonFiniteResult, "Allan result is outside scalar range");
    }
    result.interval.at(i) = static_cast<Scalar>(interval);
    result.deviation.at(i) = static_cast<Scalar>(deviation);
    counts[i] = pairs;
    cached[factor] = i;
  }
  auto pairs = Array<Index>::copy(counts, limits);
  if (!pairs) {
    return Result<AllanResult>::failure(pairs.status().code(),
                                        std::string{pairs.status().message()});
  }
  result.eligible_pairs = std::move(pairs).value();
  return Result<AllanResult>::success(std::move(result));
}

} // namespace vss::math::signal
