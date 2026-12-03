#include "../internal/ArrayBuilder.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/signal/ChangePoint.hpp>
#include <vss/math/statistics/Bootstrap.hpp>
#include <vss/math/statistics/Inference.hpp>

namespace vss::math::signal {
namespace {

template <class T> Result<T> fail(ErrorCode code, const char* message) {
  return Result<T>::failure(code, message);
}

bool finite(ConstVectorView values) noexcept {
  for (Index index = 0U; index < values.size(); ++index) {
    if (!std::isfinite(values.at(index))) {
      return false;
    }
  }
  return true;
}

bool checkedMultiply(std::size_t count, std::size_t width,
                     std::size_t& bytes) noexcept {
  if (width != 0U && count > std::numeric_limits<std::size_t>::max() / width) {
    return false;
  }
  bytes = count * width;
  return true;
}

bool checkedAdd(std::size_t value, std::size_t& total) noexcept {
  if (value > std::numeric_limits<std::size_t>::max() - total) {
    return false;
  }
  total += value;
  return true;
}

bool cusumFits(Index count, Limits limits) noexcept {
  if (count > limits.elements / 2U) {
    return false;
  }
  std::size_t outputBytes = 0U;
  std::size_t peakBytes = sizeof(ChangePoints);
  return checkedMultiply(count, sizeof(Index), outputBytes) &&
         checkedAdd(outputBytes, peakBytes) &&
         checkedMultiply(count, sizeof(Scalar), outputBytes) &&
         checkedAdd(outputBytes, peakBytes) && peakBytes <= limits.bytes;
}

struct CusumScale final {
  long double scale{};
  Scalar target{};
  long double allowance{};
  long double threshold{};
};

long double scaledDifference(Scalar left, Scalar right,
                             long double scale) noexcept {
  const bool sameSign =
      (left >= 0.0 && right >= 0.0) || (left <= 0.0 && right <= 0.0);
  if (sameSign) {
    return static_cast<long double>(left - right) / scale;
  }
  return (static_cast<long double>(left) / scale) -
         (static_cast<long double>(right) / scale);
}

CusumScale makeCusumScale(ConstVectorView values, Scalar target,
                          Scalar allowance, Scalar threshold) noexcept {
  long double scale = std::max({std::abs(static_cast<long double>(target)),
                                std::abs(static_cast<long double>(allowance)),
                                std::abs(static_cast<long double>(threshold))});
  for (Index index = 0U; index < values.size(); ++index) {
    scale =
        std::max(scale, std::abs(static_cast<long double>(values.at(index))));
  }
  if (scale == 0.0L) {
    scale = 1.0L;
  }
  return {.scale = scale,
          .target = target,
          .allowance = static_cast<long double>(allowance) / scale,
          .threshold = static_cast<long double>(threshold) / scale};
}

template <class Emit>
Result<Index> scanCusum(ConstVectorView values, const CusumScale& scale,
                        Emit emit) {
  long double positive = 0.0L;
  long double negative = 0.0L;
  Index alarms = 0U;
  const auto maxScalar =
      static_cast<long double>(std::numeric_limits<Scalar>::max());
  for (Index index = 0U; index < values.size(); ++index) {
    const long double delta =
        scaledDifference(values.at(index), scale.target, scale.scale);
    positive = std::max(0.0L, positive + delta - scale.allowance);
    negative = std::max(0.0L, negative - delta - scale.allowance);
    const long double statistic = std::max(positive, negative);
    if (statistic >= scale.threshold) {
      if (statistic > maxScalar / scale.scale) {
        return fail<Index>(ErrorCode::NonFiniteResult,
                           "CUSUM alarm statistic is not representable");
      }
      const auto output = static_cast<Scalar>(statistic * scale.scale);
      if (!std::isfinite(output)) {
        return fail<Index>(ErrorCode::NonFiniteResult,
                           "CUSUM alarm statistic is not finite");
      }
      emit(index, output, alarms);
      ++alarms;
      positive = 0.0L;
      negative = 0.0L;
    }
  }
  return Result<Index>::success(alarms);
}

struct SplitScore final {
  long double statistic{};
};

SplitScore maximumSplitScore(ConstVectorView values,
                             const std::vector<Index>& order,
                             Index minimumSegment) {
  const auto count = static_cast<Index>(order.size());
  const Scalar origin = values.at(order[0U]);
  long double scale = 0.0L;
  for (const auto index : order) {
    scale =
        std::max(scale, std::abs(static_cast<long double>(values.at(index))));
  }
  if (scale == 0.0L) {
    return {};
  }

  long double total = 0.0L;
  for (const auto index : order) {
    total += scaledDifference(values.at(index), origin, scale);
  }
  const long double mean = total / static_cast<long double>(count);
  long double deviationScale = 0.0L;
  for (const auto index : order) {
    deviationScale = std::max(
        deviationScale,
        std::abs(scaledDifference(values.at(index), origin, scale) - mean));
  }
  if (deviationScale == 0.0L) {
    return {};
  }

  long double centeredTotal = 0.0L;
  long double squaredDeviation = 0.0L;
  for (const auto index : order) {
    const long double centered =
        (scaledDifference(values.at(index), origin, scale) - mean) /
        deviationScale;
    centeredTotal += centered;
    squaredDeviation += centered * centered;
  }
  const long double standardDeviation =
      std::sqrt(squaredDeviation / static_cast<long double>(count));
  if (standardDeviation == 0.0L) {
    return {};
  }

  long double leftSum = 0.0L;
  long double maximum = 0.0L;
  for (Index split = 1U; split < count; ++split) {
    leftSum +=
        (scaledDifference(values.at(order[split - 1U]), origin, scale) - mean) /
        deviationScale;
    if (split < minimumSegment || count - split < minimumSegment) {
      continue;
    }
    const long double leftMean = leftSum / static_cast<long double>(split);
    const long double rightMean =
        (centeredTotal - leftSum) / static_cast<long double>(count - split);
    const long double splitScale =
        std::sqrt(static_cast<long double>(split) *
                  static_cast<long double>(count - split) /
                  static_cast<long double>(count));
    maximum = std::max(maximum, std::abs(leftMean - rightMean) * splitScale /
                                    standardDeviation);
  }
  return {maximum};
}

std::uint64_t boundedIndex(probability::Rng& rng,
                           std::uint64_t bound) noexcept {
  const std::uint64_t threshold = (std::uint64_t{0U} - bound) % bound;
  for (;;) {
    const std::uint64_t value = rng.next();
    if (value >= threshold) {
      return value % bound;
    }
  }
}

bool validPolicy(const statistics::BootstrapPolicy& policy,
                 Index count) noexcept {
  if (policy.draws == 0U || !std::isfinite(policy.confidence) ||
      policy.confidence <= 0.0 || policy.confidence >= 1.0 ||
      policy.interval != statistics::QuantileInterval::percentile ||
      policy.invalid != statistics::InvalidDraw::reject) {
    return false;
  }
  switch (policy.kind) {
  case statistics::BootstrapKind::iid:
    return policy.block_length == 1U;
  case statistics::BootstrapKind::moving_block:
  case statistics::BootstrapKind::circular_block:
    return policy.block_length > 0U && policy.block_length <= count;
  }
  return false;
}

bool changePointFits(Index count, std::size_t methodLength,
                     Limits limits) noexcept {
  constexpr std::size_t resultScalars = 3U;
  if (limits.elements < resultScalars) {
    return false;
  }
  std::size_t orderBytes = 0U;
  std::size_t peakBytes = sizeof(statistics::TestResult);
  return checkedAdd(methodLength, peakBytes) && checkedAdd(1U, peakBytes) &&
         checkedMultiply(count, sizeof(Index), orderBytes) &&
         checkedAdd(orderBytes, peakBytes) && peakBytes <= limits.bytes;
}

void fillOrder(std::vector<Index>& order) {
  for (Index index = 0U; index < order.size(); ++index) {
    order[index] = index;
  }
}

void resampleBlock(std::vector<Index>& order, Index count, Index blockLength,
                   statistics::BootstrapKind kind, probability::Rng& rng) {
  const Index originCount = kind == statistics::BootstrapKind::moving_block
                                ? count - blockLength + 1U
                                : count;
  Index position = 0U;
  while (position < count) {
    const auto origin = static_cast<Index>(
        boundedIndex(rng, static_cast<std::uint64_t>(originCount)));
    for (Index offset = 0U; offset < blockLength && position < count;
         ++offset) {
      Index source = origin + offset;
      if (kind == statistics::BootstrapKind::circular_block) {
        source %= count;
      }
      order[position] = source;
      ++position;
    }
  }
}

} // namespace

Result<ChangePoints> cusum(ConstVectorView values, Scalar target,
                           Scalar allowance, Scalar threshold, Limits limits) {
  if (!std::isfinite(target) || !std::isfinite(allowance) ||
      !std::isfinite(threshold)) {
    return fail<ChangePoints>(ErrorCode::NonFiniteInput,
                              "CUSUM parameters must be finite");
  }
  if (allowance < 0.0 || threshold <= 0.0) {
    return fail<ChangePoints>(ErrorCode::InvalidDomain,
                              "CUSUM allowance or threshold is invalid");
  }
  if (!finite(values)) {
    return fail<ChangePoints>(ErrorCode::NonFiniteInput,
                              "CUSUM observations must be finite");
  }
  if (!cusumFits(values.size(), limits)) {
    return fail<ChangePoints>(ErrorCode::ResourceLimit,
                              "CUSUM worst-case alarm storage exceeds limits");
  }

  const auto scale = makeCusumScale(values, target, allowance, threshold);
  const auto countResult =
      scanCusum(values, scale, [](Index, Scalar, Index&) noexcept {});
  if (!countResult.hasValue()) {
    return fail<ChangePoints>(countResult.status().code(),
                              "CUSUM result is not representable");
  }
  const Index count = countResult.value();
  auto indicesResult =
      array_internal::ArrayBuilder<Index>::create(count, limits);
  if (!indicesResult.hasValue()) {
    return fail<ChangePoints>(indicesResult.status().code(),
                              "CUSUM alarm index output exceeds limits");
  }
  auto indices = std::move(indicesResult).value();
  Vector statisticsValues(count, 0.0);
  const auto fillResult = scanCusum(
      values, scale,
      [&indices, &statisticsValues](Index sampleIndex, Scalar statisticValue,
                                    Index& alarmIndex) {
        array_internal::ArrayBuilder<Index>::set(indices, alarmIndex,
                                                 sampleIndex);
        statisticsValues.at(alarmIndex) = statisticValue;
      });
  if (!fillResult.hasValue()) {
    return fail<ChangePoints>(fillResult.status().code(),
                              "CUSUM result is not representable");
  }
  return Result<ChangePoints>::success(
      {.indices = std::move(indices),
       .statistics = std::move(statisticsValues)});
}

Result<statistics::TestResult>
changePointTest(ConstVectorView values, const ChangeTestSpec& specification,
                probability::Rng& rng, Limits limits) {
  const Index count = values.size();
  if (specification.minimum_segment == 0U ||
      !validPolicy(specification.calibration, count)) {
    return fail<statistics::TestResult>(
        ErrorCode::InvalidDomain,
        "change-point segment or calibration policy is invalid");
  }
  if (specification.minimum_segment > count / 2U) {
    return fail<statistics::TestResult>(
        ErrorCode::InsufficientSamples,
        "series cannot provide two minimum-length segments");
  }
  if (!finite(values)) {
    return fail<statistics::TestResult>(ErrorCode::NonFiniteInput,
                                        "change-point data must be finite");
  }
  const auto& policy = specification.calibration;
  if (policy.draws > limits.evaluations) {
    return fail<statistics::TestResult>(ErrorCode::ResourceLimit,
                                        "change-point draws exceed limit");
  }
  if (policy.draws == std::numeric_limits<Index>::max()) {
    return fail<statistics::TestResult>(ErrorCode::ResourceLimit,
                                        "change-point draw count is too large");
  }

  std::string_view methodName;
  switch (policy.kind) {
  case statistics::BootstrapKind::iid:
    methodName = "iid_fisher_yates_permutation";
    break;
  case statistics::BootstrapKind::moving_block:
    methodName = "moving_block_bootstrap";
    break;
  case statistics::BootstrapKind::circular_block:
    methodName = "circular_block_bootstrap";
    break;
  }
  if (!changePointFits(count, methodName.size(), limits)) {
    return fail<statistics::TestResult>(
        ErrorCode::ResourceLimit, "change-point workspace exceeds limits");
  }

  std::string method(methodName);
  std::vector<Index> order(count);
  fillOrder(order);
  const long double observed =
      maximumSplitScore(values, order, specification.minimum_segment).statistic;
  std::uint64_t exceedances = 0U;
  for (Index draw = 0U; draw < policy.draws; ++draw) {
    if (policy.kind == statistics::BootstrapKind::iid) {
      fillOrder(order);
      for (Index remaining = count; remaining > 1U; --remaining) {
        const auto selected = static_cast<Index>(
            boundedIndex(rng, static_cast<std::uint64_t>(remaining)));
        std::swap(order[remaining - 1U], order[selected]);
      }
    } else {
      resampleBlock(order, count, policy.block_length, policy.kind, rng);
    }
    const long double replicate =
        maximumSplitScore(values, order, specification.minimum_segment)
            .statistic;
    if (replicate >= observed) {
      ++exceedances;
    }
  }

  const auto draws = static_cast<long double>(policy.draws);
  const long double q = static_cast<long double>(exceedances) / draws;
  const long double p =
      (static_cast<long double>(exceedances) + 1.0L) / (draws + 1.0L);
  const long double samplingError = std::sqrt(q * (1.0L - q) / draws);
  const statistics::TestResult result{
      .statistic = static_cast<Scalar>(observed),
      .p_value = static_cast<Scalar>(p),
      .effective_df = std::nullopt,
      .sampling_error = static_cast<Scalar>(samplingError),
      .calibration_method = std::move(method)};
  if (!std::isfinite(result.statistic) || !result.p_value.has_value() ||
      !std::isfinite(*result.p_value) || !result.sampling_error.has_value() ||
      !std::isfinite(*result.sampling_error)) {
    return fail<statistics::TestResult>(
        ErrorCode::NonFiniteResult,
        "change-point statistic or calibration is not representable");
  }
  return Result<statistics::TestResult>::success(result);
}

} // namespace vss::math::signal
