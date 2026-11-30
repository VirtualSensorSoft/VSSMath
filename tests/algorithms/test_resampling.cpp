#include <array>
#include <iostream>
#include <span>
#include <vss/math/Matrix.hpp>
#include <vss/math/signal/Resampling.hpp>

int main() {
  using namespace vss::math;
  using namespace vss::math::signal;
  const std::array<double, 2U> sourceTimes{0.0, 2.0};
  Vector times{std::span<const double>{sourceTimes}};
  Matrix rows(2U, 1U);
  rows.at(0U, 0U) = 0.0;
  rows.at(1U, 0U) = 4.0;
  SeriesView source(times.view(), rows.view());
  const std::array<double, 1U> targetTimes{1.0};
  Vector targets{std::span<const double>{targetTimes}};
  constexpr Limits limits{.elements = 64U, .bytes = 4096U, .evaluations = 0U};
  const auto result = interpolateIrregular(source, targets.view(), {}, limits);
  if (!result || result.value().times.size() != 1U ||
      result.value().times.at(0U) != 1.0 ||
      result.value().rows.at(0U, 0U) != 2.0 ||
      result.value().valid.view().front() != 1U ||
      result.value().uniform_step) {
    std::cerr << "C054 midpoint interpolation failed\n";
    return 1;
  }
  const std::array<double, 2U> outsideTimes{-1.0, 3.0};
  Vector outside{std::span<const double>{outsideTimes}};
  InterpolateSpec hold{};
  hold.extrapolation = Extrapolation::hold;
  const auto held = interpolateIrregular(source, outside.view(), hold, limits);
  if (!held || held.value().rows.at(0U, 0U) != 0.0 ||
      held.value().rows.at(1U, 0U) != 4.0 ||
      held.value().valid.view()[0] != 1U ||
      held.value().valid.view()[1] != 1U) {
    std::cerr << "C054 hold extrapolation failed\n";
    return 1;
  }
  InterpolateSpec reject{};
  const auto rejected =
      interpolateIrregular(source, outside.view(), reject, limits);
  if (rejected || rejected.status().code() != ErrorCode::InvalidDomain) {
    std::cerr << "C054 reject extrapolation failed\n";
    return 1;
  }

  // An empty target grid is valid and preserves the channel width.
  const std::array<double, 0U> noTimes{};
  Vector noTargets{std::span<const double>{noTimes}};
  const auto emptyTarget =
      interpolateIrregular(source, noTargets.view(), {}, limits);
  if (!emptyTarget || emptyTarget.value().rows.rows() != 0U ||
      emptyTarget.value().rows.columns() != 1U ||
      !emptyTarget.value().valid.view().empty()) {
    std::cerr << "C054 empty target grid failed\n";
    return 1;
  }

  // A nonempty target cannot be serviced by an empty source.
  const std::array<double, 0U> noSourceTimes{};
  Vector noSourceTime{std::span<const double>{noSourceTimes}};
  Matrix noSourceRows(0U, 1U);
  SeriesView noSource(noSourceTime.view(), noSourceRows.view());
  const auto emptySource =
      interpolateIrregular(noSource, targets.view(), {}, limits);
  if (emptySource ||
      emptySource.status().code() != ErrorCode::InsufficientSamples) {
    std::cerr << "C054 empty source did not fail with InsufficientSamples\n";
    return 1;
  }

  // An invalid immediate neighbor masks an interior interpolation, but an
  // exact knot remains readable when its own row is valid.
  const std::array<std::uint8_t, 2U> partialMask{1U, 0U};
  SeriesView partiallyValid(times.view(), rows.view(), partialMask);
  const std::array<double, 2U> knotAndMidpoint{0.0, 1.0};
  Vector knotTargets{std::span<const double>{knotAndMidpoint}};
  const auto masked =
      interpolateIrregular(partiallyValid, knotTargets.view(), {}, limits);
  if (!masked || masked.value().valid.view()[0] != 1U ||
      masked.value().valid.view()[1] != 0U ||
      masked.value().rows.at(1U, 0U) != 0.0 ||
      std::signbit(masked.value().rows.at(1U, 0U))) {
    std::cerr << "C054 mask and exact-knot behavior failed\n";
    return 1;
  }

  // Gap equality is valid; only a strictly wider gap is masked.
  InterpolateSpec gap{};
  gap.maximum_gap = 2.0;
  const auto gapEquality =
      interpolateIrregular(source, targets.view(), gap, limits);
  gap.maximum_gap = 1.0;
  const auto gapExceeded =
      interpolateIrregular(source, targets.view(), gap, limits);
  if (!gapEquality || gapEquality.value().valid.view()[0] != 1U ||
      !gapExceeded || gapExceeded.value().valid.view()[0] != 0U) {
    std::cerr << "C054 maximum-gap boundary failed\n";
    return 1;
  }

  // Invalid policy and validity bytes are diagnosed before producing output.
  InterpolateSpec invalidPolicy{};
  invalidPolicy.extrapolation = static_cast<Extrapolation>(255U);
  const auto badPolicy =
      interpolateIrregular(source, targets.view(), invalidPolicy, limits);
  const std::array<std::uint8_t, 2U> badMask{1U, 2U};
  SeriesView malformedMask(times.view(), rows.view(), badMask);
  const auto badValidity =
      interpolateIrregular(malformedMask, targets.view(), {}, limits);
  if (badPolicy || badPolicy.status().code() != ErrorCode::InvalidDomain ||
      badValidity || badValidity.status().code() != ErrorCode::InvalidDomain) {
    std::cerr << "C054 malformed policy or mask was accepted\n";
    return 1;
  }

  // The byte ceiling includes the result and mask and is checked before
  // allocating the owned result.
  constexpr Limits tinyLimits{.elements = 64U, .bytes = 1U, .evaluations = 0U};
  const auto denied =
      interpolateIrregular(source, targets.view(), {}, tinyLimits);
  if (denied || denied.status().code() != ErrorCode::ResourceLimit) {
    std::cerr << "C054 output resource limit was not enforced\n";
    return 1;
  }

  // Linear extrapolation uses the closest segment and rejects unrepresentable
  // values instead of publishing infinity.
  const std::array<double, 2U> extremeValues{-1.0e308, 1.0e308};
  Matrix extremeRows(2U, 1U);
  extremeRows.at(0U, 0U) = extremeValues[0];
  extremeRows.at(1U, 0U) = extremeValues[1];
  SeriesView extremeSource(times.view(), extremeRows.view());
  const std::array<double, 1U> extremeTarget{3.0};
  Vector extremeTargets{std::span<const double>{extremeTarget}};
  InterpolateSpec linear{};
  linear.extrapolation = Extrapolation::linear;
  const auto overflow = interpolateIrregular(
      extremeSource, extremeTargets.view(), linear, limits);
  if (overflow || overflow.status().code() != ErrorCode::NonFiniteResult) {
    std::cerr << "C054 unrepresentable extrapolation was accepted\n";
    return 1;
  }
  return 0;
}
