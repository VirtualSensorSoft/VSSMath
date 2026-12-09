#include "vss/math/Core.hpp"
#include "vss/math/Error.hpp"
#include "vss/math/Limits.hpp"
#include "vss/math/Matrix.hpp"
#include "vss/math/Result.hpp"
#include "vss/math/Vector.hpp"
#include "vss/math/signal/Series.hpp"
#include "vss/math/signal/Stability.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numbers>
#include <span>

int main() {
  using namespace vss::math;
  using namespace vss::math::signal;
  const std::array<double, 5U> timeValues{0.0, 1.0, 2.0, 3.0, 4.0};
  const std::array<double, 5U> sampleValues{0.0, 1.0, 4.0, 9.0, 16.0};
  Vector times{std::span<const double>{timeValues}};
  Matrix rows(5U, 1U);
  for (std::size_t i = 0; i < sampleValues.size(); ++i) {
    rows.at(i, 0U) = sampleValues.at(i);
  }
  const SeriesView series(times.view(), rows.view(), {}, 1.0);
  const std::array<Index, 1U> factorValues{2U};
  const std::span<const Index> factors{factorValues};
  constexpr Limits limits{.elements = 128U, .bytes = 8192U, .evaluations = 0U};
  const auto overlapping =
      allanDeviation(series, factors, AllanKind::overlapping, limits);
  const auto nonoverlapping =
      allanDeviation(series, factors, AllanKind::nonoverlapping, limits);
  if (!overlapping || !nonoverlapping ||
      std::abs(overlapping.value().deviation.at(0U) - std::sqrt(34.0)) >
          1e-12 ||
      overlapping.value().eligible_pairs.view()[0U] != 2U ||
      overlapping.value().interval.at(0U) != 2.0 ||
      overlapping.value().intervals.has_value() ||
      std::abs(nonoverlapping.value().deviation.at(0U) - std::sqrt(18.0)) >
          1e-12 ||
      nonoverlapping.value().eligible_pairs.view()[0U] != 1U ||
      nonoverlapping.value().interval.at(0U) != 2.0 ||
      nonoverlapping.value().intervals.has_value()) {
    std::cerr << "C055 Allan deviation ramp fixture failed\n";
    return 1;
  }
  const auto errorIs = [](const Result<AllanResult>& result, ErrorCode code) {
    return !result && result.status().code() == code;
  };
  constexpr auto mode = AllanKind::overlapping;
  const std::array<Index, 1U> zero{0U};
  const std::array<Index, 1U> tooLarge{3U};
  const std::array<std::uint8_t, 5U> gap{1U, 1U, 0U, 1U, 1U};
  const std::array<std::uint8_t, 1U> shortMask{1U};
  const SeriesView missing(times.view(), rows.view(), gap, 1.0);
  const SeriesView wrongExtent(times.view(), rows.view(), shortMask, 1.0);
  const SeriesView wrongCadence(times.view(), rows.view(), {}, 2.0);
  const Vector oneBadInteriorTime{
      std::array<Scalar, 5U>{0.0, 1.0, 2.25, 3.0, 4.0}};
  const SeriesView interiorCadenceMismatch(oneBadInteriorTime.view(),
                                           rows.view(), {}, 1.0);
  if (!errorIs(allanDeviation(series, zero, mode, limits),
               ErrorCode::InvalidDomain) ||
      !errorIs(allanDeviation(series, tooLarge, mode, limits),
               ErrorCode::InsufficientSamples) ||
      !errorIs(allanDeviation(missing, factors, mode, limits),
               ErrorCode::InvalidDomain) ||
      !errorIs(allanDeviation(wrongCadence, {}, mode, limits),
               ErrorCode::InvalidDomain) ||
      !errorIs(allanDeviation(interiorCadenceMismatch, factors, mode, limits),
               ErrorCode::InvalidDomain) ||
      !errorIs(allanDeviation(wrongExtent, factors, mode, limits),
               ErrorCode::DimensionMismatch) ||
      !errorIs(allanDeviation(
                   series, factors, mode,
                   Limits{.elements = 2U, .bytes = 8192U, .evaluations = 0U}),
               ErrorCode::ResourceLimit) ||
      !errorIs(
          allanDeviation(series, factors, mode,
                         Limits{.elements = 128U,
                                .bytes = (2U * sizeof(Scalar)) + sizeof(Index),
                                .evaluations = 0U}),
          ErrorCode::ResourceLimit)) {
    std::cerr << "Allan validation or workspace ceiling failed\n";
    return 1;
  }
  const auto empty = allanDeviation(
      series, {}, mode, Limits{.elements = 0U, .bytes = 0U, .evaluations = 0U});
  if (!empty || !empty.value().interval.empty() ||
      !empty.value().deviation.empty() ||
      !empty.value().eligible_pairs.view().empty() || empty.value().intervals) {
    std::cerr << "Allan empty factors failed\n";
    return 1;
  }

  const std::array<Index, 3U> repeated{2U, 1U, 2U};
  constexpr Scalar offset = 0x1p50;
  for (Index i = 0U; i < timeValues.size(); ++i) {
    rows.at(i, 0U) = offset;
  }
  const auto constant = allanDeviation(series, repeated, mode, limits);
  if (!constant || constant.value().interval.at(0U) != 2.0 ||
      constant.value().interval.at(1U) != 1.0 ||
      constant.value().interval.at(2U) != 2.0 ||
      constant.value().deviation.at(0U) != 0.0 ||
      constant.value().deviation.at(1U) != 0.0 ||
      constant.value().deviation.at(2U) != 0.0) {
    std::cerr << "Allan constant and repeated factors failed\n";
    return 1;
  }
  for (Index i = 0U; i < timeValues.size(); ++i) {
    rows.at(i, 0U) = offset + timeValues.at(i);
  }
  const auto ramp = allanDeviation(series, repeated, mode, limits);
  if (!ramp ||
      std::abs(ramp.value().deviation.at(0U) - std::numbers::sqrt2) > 1e-12 ||
      std::abs(ramp.value().deviation.at(1U) - std::sqrt(0.5)) > 1e-12 ||
      ramp.value().deviation.at(0U) != ramp.value().deviation.at(2U) ||
      ramp.value().eligible_pairs.view()[1U] != 4U) {
    std::cerr << "Allan offset ramp and factor cache failed\n";
    return 1;
  }

  const Vector referenceTimes{std::array<Scalar, 4U>{0.0, 1.0, 2.0, 3.0}};
  Matrix referenceRows(4U, 1U);
  for (Index i = 0U; i < 4U; ++i) {
    referenceRows.at(i, 0U) = static_cast<Scalar>(i);
  }
  const SeriesView referenceRamp(referenceTimes.view(), referenceRows.view(),
                                 {}, 1.0);
  const std::array<Index, 2U> referenceFactors{1U, 2U};
  const auto acceptedRamp = allanDeviation(referenceRamp, referenceFactors,
                                           AllanKind::overlapping, limits);
  if (!acceptedRamp ||
      std::abs(acceptedRamp.value().deviation.at(0U) - std::sqrt(0.5)) >
          1e-12 ||
      std::abs(acceptedRamp.value().deviation.at(1U) - std::numbers::sqrt2) >
          1e-12 ||
      std::abs(acceptedRamp.value().deviation.at(0U) *
                   acceptedRamp.value().deviation.at(0U) -
               0.5) > 1e-12 ||
      std::abs(acceptedRamp.value().deviation.at(1U) *
                   acceptedRamp.value().deviation.at(1U) -
               2.0) > 1e-12 ||
      acceptedRamp.value().eligible_pairs.view()[0U] != 3U ||
      acceptedRamp.value().eligible_pairs.view()[1U] != 1U) {
    std::cerr << "Accepted Allan affine-ramp references failed\n";
    return 1;
  }

  // The common large level cancels. Its magnitude makes prefix subtraction
  // unable to resolve the unit difference between the remaining samples.
  const Vector fourTimes{std::array<Scalar, 4U>{0.0, 1.0, 2.0, 3.0}};
  Matrix fourRows(4U, 1U);
  fourRows.at(0U, 0U) = 0x1p100;
  fourRows.at(1U, 0U) = 1.0;
  fourRows.at(2U, 0U) = 0x1p100;
  fourRows.at(3U, 0U) = 2.0;
  const SeriesView cancellation(fourTimes.view(), fourRows.view(), {}, 1.0);
  const auto resolved = allanDeviation(cancellation, factors, mode, limits);
  if (!resolved ||
      std::abs(resolved.value().deviation.at(0U) - std::sqrt(0.125)) > 1e-12) {
    std::cerr << "Allan direct recomputation lost a resolved difference\n";
    return 1;
  }

  const auto max = std::numeric_limits<Scalar>::max();
  fourRows.at(0U, 0U) = -max;
  fourRows.at(1U, 0U) = -max;
  fourRows.at(2U, 0U) = max;
  fourRows.at(3U, 0U) = max;
  if (!errorIs(allanDeviation(cancellation, factors, mode, limits),
               ErrorCode::NonFiniteResult)) {
    std::cerr << "Allan deviation overflow failed\n";
    return 1;
  }
  fourRows.at(0U, 0U) = std::numeric_limits<Scalar>::infinity();
  if (!errorIs(allanDeviation(cancellation, factors, mode, limits),
               ErrorCode::NonFiniteInput)) {
    std::cerr << "Allan nonfinite samples failed\n";
    return 1;
  }
  return 0;
}
