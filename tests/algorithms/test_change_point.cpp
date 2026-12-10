#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/signal/ChangePoint.hpp>
#include <vss/math/statistics/Bootstrap.hpp>
#include <vss/math/statistics/Inference.hpp>

namespace {

using namespace vss::math;
using namespace vss::math::signal;

constexpr Limits ample{.elements = 100'000U,
                       .bytes = std::size_t{8U} * 1024U * 1024U,
                       .evaluations = 10'000U};

statistics::BootstrapPolicy permutationPolicy(Index draws = 127U) {
  return {.kind = statistics::BootstrapKind::iid,
          .block_length = 1U,
          .draws = draws,
          .confidence = 0.95,
          .interval = statistics::QuantileInterval::percentile,
          .invalid = statistics::InvalidDraw::reject};
}

void cusumEmitsChronologicalAlarmsAndResetsBothDirections() {
  const Vector values{std::array<Scalar, 4U>{1.0, -1.0, 1.0, -1.0}};
  const auto detected = cusum(values.view(), 0.0, 0.0, 1.0, ample);
  VSS_CHECK(detected.hasValue());
  const auto indices = detected.value().indices.view();
  VSS_CHECK(indices.size() == 4U);
  for (Index index = 0U; index < indices.size(); ++index) {
    VSS_CHECK(indices[index] == index);
  }
  VSS_CHECK(detected.value().statistics.size() == indices.size());
  for (Index index = 0U; index < indices.size(); ++index) {
    VSS_CHECK(detected.value().statistics.at(index) == 1.0);
  }
}

// CASE-C058.cusum.reset
void cusumMatchesAcceptedResetFixture() {
  const Vector values{std::array<Scalar, 4U>{-2.0, -2.0, 2.0, 2.0}};
  const auto detected = cusum(values.view(), 0.0, 0.0, 2.0, ample);
  VSS_CHECK(detected.hasValue());
  const auto indices = detected.value().indices.view();
  VSS_CHECK(indices.size() == 4U);
  for (Index index = 0U; index < indices.size(); ++index) {
    VSS_CHECK(indices[index] == index);
    VSS_CHECK(detected.value().statistics.at(index) == 2.0);
  }
}

void cusumHandlesEmptyAndRejectsInvalidInputsAndLimits() {
  const Vector empty;
  const auto noAlarms = cusum(empty.view(), 0.0, 0.0, 1.0, ample);
  VSS_CHECK(noAlarms.hasValue());
  VSS_CHECK(noAlarms.value().indices.view().empty());
  VSS_CHECK(noAlarms.value().statistics.empty());

  const Vector one{std::array<Scalar, 1U>{0.5}};
  VSS_CHECK(cusum(one.view(), 0.0, -1.0, 1.0, ample).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(cusum(one.view(), 0.0, 0.0, 0.0, ample).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(cusum(one.view(), std::numeric_limits<Scalar>::infinity(), 0.0, 1.0,
                  ample)
                .status()
                .code() == ErrorCode::NonFiniteInput);

  const Vector four{std::array<Scalar, 4U>{1.0, -1.0, 1.0, -1.0}};
  VSS_CHECK(
      cusum(four.view(), 0.0, 0.0, 1.0,
            Limits{.elements = 0U, .bytes = ample.bytes, .evaluations = 0U})
          .status()
          .code() == ErrorCode::ResourceLimit);
  VSS_CHECK(
      cusum(four.view(), 0.0, 0.0, 1.0,
            Limits{.elements = ample.elements, .bytes = 1U, .evaluations = 0U})
          .status()
          .code() == ErrorCode::ResourceLimit);

  const Scalar maximum = std::numeric_limits<Scalar>::max();
  const Vector extreme{std::array<Scalar, 1U>{maximum}};
  VSS_CHECK(cusum(extreme.view(), -maximum, 0.0, 1.0, ample).status().code() ==
            ErrorCode::NonFiniteResult);
}

void cusumPreflightsOnlyItsOwnedAlarmBuffers() {
  const Vector values{std::array<Scalar, 4U>{1.0, -1.0, 1.0, -1.0}};
  constexpr std::size_t count = 4U;
  constexpr std::size_t exactOutputBytes =
      sizeof(ChangePoints) + (count * (sizeof(Index) + sizeof(Scalar)));
  const auto exact = cusum(values.view(), 0.0, 0.0, 1.0,
                           Limits{.elements = 2U * count,
                                  .bytes = exactOutputBytes,
                                  .evaluations = 0U});
  VSS_CHECK(exact.hasValue());
  VSS_CHECK(exact.value().indices.view().size() == count);
  VSS_CHECK(exact.value().statistics.size() == count);

  const auto insufficientElements = cusum(values.view(), 0.0, 0.0, 1.0,
                                          Limits{.elements = (2U * count) - 1U,
                                                 .bytes = exactOutputBytes,
                                                 .evaluations = 0U});
  VSS_CHECK(insufficientElements.status().code() == ErrorCode::ResourceLimit);
}

std::pair<Index, Index> exactBalancedPermutationTail() {
  constexpr Index count = 6U;
  constexpr Index minimumSegment = 2U;
  constexpr Scalar standardDeviation = 0.5;
  constexpr Scalar observed = 2.4494897427831780982;
  Index exceedances = 0U;
  Index arrangements = 0U;
  for (Index first = 0U; first < 4U; ++first) {
    for (Index second = first + 1U; second < 5U; ++second) {
      for (Index third = second + 1U; third < count; ++third) {
        std::array<Scalar, count> arrangement{};
        arrangement.at(first) = 1.0;
        arrangement.at(second) = 1.0;
        arrangement.at(third) = 1.0;
        Scalar leftSum = 0.0;
        Scalar maximum = 0.0;
        for (Index split = 1U; split < count; ++split) {
          leftSum += arrangement.at(split - 1U);
          if (split < minimumSegment || count - split < minimumSegment) {
            continue;
          }
          const Scalar leftMean = leftSum / static_cast<Scalar>(split);
          const Scalar rightMean =
              (3.0 - leftSum) / static_cast<Scalar>(count - split);
          const Scalar scale =
              std::sqrt(static_cast<Scalar>(split * (count - split)) /
                        static_cast<Scalar>(count));
          maximum = std::max(maximum, std::abs(leftMean - rightMean) * scale /
                                          standardDeviation);
        }
        ++arrangements;
        exceedances += maximum >= observed - 1.0e-12 ? 1U : 0U;
      }
    }
  }
  return {exceedances, arrangements};
}

void permutationChangePointTestMatchesExactLevelShiftOracle() {
  const Vector values{std::array<Scalar, 6U>{0.0, 0.0, 0.0, 1.0, 1.0, 1.0}};
  probability::Rng rng(41U);
  const auto result = changePointTest(
      values.view(),
      {.minimum_segment = 2U, .calibration = permutationPolicy()}, rng, ample);
  VSS_CHECK(result.hasValue());
  VSS_CHECK(std::abs(result.value().statistic - std::sqrt(6.0)) <= 1.0e-12);
  const auto [exactExceedances, distinctArrangements] =
      exactBalancedPermutationTail();
  VSS_CHECK(distinctArrangements == 20U);
  VSS_CHECK(exactExceedances == 2U);
  VSS_CHECK(static_cast<Scalar>(exactExceedances) /
                static_cast<Scalar>(distinctArrangements) ==
            0.1);
  VSS_CHECK(result.value().p_value.has_value());
  VSS_CHECK(result.value().effective_df == std::nullopt);
  VSS_CHECK(result.value().sampling_error.has_value());
  const Scalar estimated =
      result.value().p_value.value_or(std::numeric_limits<Scalar>::quiet_NaN());
  VSS_CHECK(estimated >= 1.0 / 128.0);
  VSS_CHECK(estimated <= 1.0);
  VSS_CHECK(std::abs((((estimated * 128.0) - 1.0) / 127.0) - 0.1) <= 0.2);
  VSS_CHECK(std::abs((estimated * 128.0) - std::round(estimated * 128.0)) <=
            1.0e-12);

  const Scalar largeLevel = 1.0e300;
  const Scalar adjacentLevel =
      std::nextafter(largeLevel, std::numeric_limits<Scalar>::infinity());
  const Vector largeOffset{
      std::array<Scalar, 6U>{largeLevel, largeLevel, largeLevel, adjacentLevel,
                             adjacentLevel, adjacentLevel}};
  probability::Rng largeRng(41U);
  const auto scaled = changePointTest(
      largeOffset.view(),
      {.minimum_segment = 2U, .calibration = permutationPolicy()}, largeRng,
      ample);
  VSS_CHECK(scaled.hasValue());
  VSS_CHECK(std::abs(scaled.value().statistic - std::sqrt(6.0)) <= 1.0e-12);
}

void changePointTestHandlesConstantDataAndRejectsInvalidRequests() {
  const Vector constant(6U, 3.0);
  probability::Rng rng(9U);
  const auto result = changePointTest(
      constant.view(),
      {.minimum_segment = 2U, .calibration = permutationPolicy()}, rng, ample);
  VSS_CHECK(result.hasValue());
  VSS_CHECK(result.value().statistic == 0.0);
  VSS_CHECK(result.value().p_value == 1.0);
  VSS_CHECK(result.value().sampling_error == 0.0);

  const Vector tooShort{std::array<Scalar, 3U>{0.0, 1.0, 1.0}};
  VSS_CHECK(changePointTest(
                tooShort.view(),
                {.minimum_segment = 2U, .calibration = permutationPolicy()},
                rng, ample)
                .status()
                .code() == ErrorCode::InsufficientSamples);
  VSS_CHECK(changePointTest(
                constant.view(),
                {.minimum_segment = 0U, .calibration = permutationPolicy()},
                rng, ample)
                .status()
                .code() == ErrorCode::InvalidDomain);
  VSS_CHECK(changePointTest(
                constant.view(),
                {.minimum_segment = 2U, .calibration = permutationPolicy(0U)},
                rng, ample)
                .status()
                .code() == ErrorCode::InvalidDomain);
  VSS_CHECK(
      changePointTest(
          constant.view(),
          {.minimum_segment = 2U,
           .calibration = {.kind = statistics::BootstrapKind::moving_block,
                           .block_length = 7U,
                           .draws = 127U,
                           .confidence = 0.95,
                           .interval = statistics::QuantileInterval::percentile,
                           .invalid = statistics::InvalidDraw::reject}},
          rng, ample)
          .status()
          .code() == ErrorCode::InvalidDomain);
  VSS_CHECK(
      changePointTest(
          constant.view(),
          {.minimum_segment = 2U,
           .calibration = {.kind = statistics::BootstrapKind::iid,
                           .block_length = 1U,
                           .draws = 127U,
                           .confidence = 1.0,
                           .interval = statistics::QuantileInterval::percentile,
                           .invalid = statistics::InvalidDraw::reject}},
          rng, ample)
          .status()
          .code() == ErrorCode::InvalidDomain);
  auto nonCanonical = permutationPolicy();
  nonCanonical.interval = statistics::QuantileInterval::basic;
  VSS_CHECK(
      changePointTest(constant.view(),
                      {.minimum_segment = 2U, .calibration = nonCanonical}, rng,
                      ample)
          .status()
          .code() == ErrorCode::InvalidDomain);
  nonCanonical = permutationPolicy();
  nonCanonical.invalid = statistics::InvalidDraw::report_conditional;
  VSS_CHECK(
      changePointTest(constant.view(),
                      {.minimum_segment = 2U, .calibration = nonCanonical}, rng,
                      ample)
          .status()
          .code() == ErrorCode::InvalidDomain);
  const Scalar nan = std::numeric_limits<Scalar>::quiet_NaN();
  const Vector nonFinite{std::array<Scalar, 6U>{0.0, 0.0, 0.0, nan, 1.0, 1.0}};
  VSS_CHECK(changePointTest(
                nonFinite.view(),
                {.minimum_segment = 2U, .calibration = permutationPolicy()},
                rng, ample)
                .status()
                .code() == ErrorCode::NonFiniteInput);
}

void changePointTestPreflightsWorkStorageAndSupportsBlockDesigns() {
  const Vector values{std::array<Scalar, 6U>{0.0, 0.0, 0.0, 1.0, 1.0, 1.0}};
  probability::Rng limitedRng(17U);
  probability::Rng referenceRng(17U);
  const auto denied = changePointTest(
      values.view(),
      {.minimum_segment = 2U, .calibration = permutationPolicy()}, limitedRng,
      Limits{.elements = ample.elements,
             .bytes = ample.bytes,
             .evaluations = 126U});
  VSS_CHECK(denied.status().code() == ErrorCode::ResourceLimit);
  const auto afterDenial = changePointTest(
      values.view(),
      {.minimum_segment = 2U, .calibration = permutationPolicy()}, limitedRng,
      ample);
  const auto reference = changePointTest(
      values.view(),
      {.minimum_segment = 2U, .calibration = permutationPolicy()}, referenceRng,
      ample);
  VSS_CHECK(afterDenial.hasValue());
  VSS_CHECK(reference.hasValue());
  VSS_CHECK(afterDenial.value().p_value == reference.value().p_value);

  probability::Rng storageLimitedRng(31U);
  probability::Rng storageReferenceRng(31U);
  const auto storageDenied = changePointTest(
      values.view(),
      {.minimum_segment = 2U, .calibration = permutationPolicy()},
      storageLimitedRng,
      Limits{.elements = 2U,
             .bytes = ample.bytes,
             .evaluations = ample.evaluations});
  VSS_CHECK(storageDenied.status().code() == ErrorCode::ResourceLimit);
  const auto afterStorageDenial = changePointTest(
      values.view(),
      {.minimum_segment = 2U, .calibration = permutationPolicy()},
      storageLimitedRng, ample);
  const auto storageReference = changePointTest(
      values.view(),
      {.minimum_segment = 2U, .calibration = permutationPolicy()},
      storageReferenceRng, ample);
  VSS_CHECK(afterStorageDenial.hasValue());
  VSS_CHECK(storageReference.hasValue());
  VSS_CHECK(afterStorageDenial.value().p_value ==
            storageReference.value().p_value);

  probability::Rng outputBudgetRng(43U);
  probability::Rng outputBudgetReferenceRng(43U);
  const auto outputBudget = changePointTest(
      values.view(),
      {.minimum_segment = 2U, .calibration = permutationPolicy()},
      outputBudgetRng,
      Limits{.elements = 3U,
             .bytes = ample.bytes,
             .evaluations = ample.evaluations});
  const auto outputBudgetReference = changePointTest(
      values.view(),
      {.minimum_segment = 2U, .calibration = permutationPolicy()},
      outputBudgetReferenceRng, ample);
  VSS_CHECK(outputBudget.hasValue());
  VSS_CHECK(outputBudgetReference.hasValue());
  VSS_CHECK(outputBudget.value().p_value ==
            outputBudgetReference.value().p_value);

  probability::Rng byteLimitedRng(37U);
  probability::Rng byteReferenceRng(37U);
  const auto byteDenied = changePointTest(
      values.view(),
      {.minimum_segment = 2U, .calibration = permutationPolicy()},
      byteLimitedRng,
      Limits{.elements = ample.elements,
             .bytes = 1U,
             .evaluations = ample.evaluations});
  VSS_CHECK(byteDenied.status().code() == ErrorCode::ResourceLimit);
  const auto afterByteDenial = changePointTest(
      values.view(),
      {.minimum_segment = 2U, .calibration = permutationPolicy()},
      byteLimitedRng, ample);
  const auto byteReference = changePointTest(
      values.view(),
      {.minimum_segment = 2U, .calibration = permutationPolicy()},
      byteReferenceRng, ample);
  VSS_CHECK(afterByteDenial.hasValue());
  VSS_CHECK(byteReference.hasValue());
  VSS_CHECK(afterByteDenial.value().p_value == byteReference.value().p_value);

  for (const auto kind : {statistics::BootstrapKind::moving_block,
                          statistics::BootstrapKind::circular_block}) {
    probability::Rng blockRng(23U);
    const statistics::BootstrapPolicy policy{
        .kind = kind,
        .block_length = 2U,
        .draws = 127U,
        .confidence = 0.95,
        .interval = statistics::QuantileInterval::percentile,
        .invalid = statistics::InvalidDraw::reject};
    const auto block = changePointTest(
        values.view(), {.minimum_segment = 2U, .calibration = policy}, blockRng,
        ample);
    VSS_CHECK(block.hasValue());
    VSS_CHECK(block.value().p_value.has_value());
    VSS_CHECK(block.value().p_value.value_or(
                  std::numeric_limits<Scalar>::quiet_NaN()) >= 1.0 / 128.0);
    VSS_CHECK(block.value().p_value.value_or(
                  std::numeric_limits<Scalar>::quiet_NaN()) <= 1.0);
  }
}

} // namespace

int main() { // NOLINT(bugprone-exception-escape): test failures use exit
  cusumEmitsChronologicalAlarmsAndResetsBothDirections();
  cusumMatchesAcceptedResetFixture();
  cusumHandlesEmptyAndRejectsInvalidInputsAndLimits();
  cusumPreflightsOnlyItsOwnedAlarmBuffers();
  permutationChangePointTestMatchesExactLevelShiftOracle();
  changePointTestHandlesConstantDataAndRejectsInvalidRequests();
  changePointTestPreflightsWorkStorageAndSupportsBlockDesigns();
  return 0;
}
