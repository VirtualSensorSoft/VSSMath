#include "Test.hpp"
#include "signal/detail/ResponseCertificate.hpp"
#include "vss/math/Core.hpp"
#include "vss/math/Error.hpp"
#include "vss/math/Interpolation.hpp"
#include "vss/math/Limits.hpp"
#include "vss/math/Vector.hpp"
#include "vss/math/VectorView.hpp"
#include "vss/math/signal/Series.hpp"
#include "vss/math/signal/TimeFrequency.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <span>
#include <type_traits>
#include <vss/math/Matrix.hpp>
#include <vss/math/signal/Resampling.hpp>
#include <vss/math/signal/Spectral.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::signal;
void acceptedResamplingContracts() {
  constexpr Limits ample{.elements = 1U << 22U,
                         .bytes = std::size_t{64U} * 1024U * 1024U,
                         .evaluations = 0U};
  const Vector times{std::array<Scalar, 4>{0.0, 1.0, 2.0, 3.0}};
  Matrix rows(4U, 1U);
  for (Index i = 0U; i < 4U; ++i) {
    rows.at(i, 0U) = static_cast<Scalar>(i + 1U);
  }
  const SeriesView source(times.view(), rows.view(), {}, 1.0);
  const Vector identity{std::array<Scalar, 1>{1.0}};
  const ResampleSpec unit{.up = 1U,
                          .down = 1U,
                          .taps = identity.view(),
                          .boundary = Extension::zero,
                          .passband_end = 0.1,
                          .stopband_start = 0.2,
                          .max_ripple = 0.0,
                          .max_stopband_gain = 1.0};
  const auto same = resample(source, unit, ample);
  VSS_CHECK(same && same.value().times.size() == 4U);
  for (Index i = 0U; i < 4U; ++i) {
    VSS_CHECK(same.value().times.at(i) == times.at(i));
    VSS_CHECK(same.value().rows.at(i, 0U) == rows.at(i, 0U));
  }

  const Vector triangle{std::array<Scalar, 3>{0.5, 1.0, 0.5}};
  const ResampleSpec twice{.up = 2U,
                           .down = 1U,
                           .taps = triangle.view(),
                           .boundary = Extension::zero,
                           .passband_end = 0.1,
                           .stopband_start = 0.25,
                           .max_ripple = 0.1,
                           .max_stopband_gain = 0.5};
  const std::array<std::uint8_t, 4> valid{1U, 0U, 1U, 1U};
  const SeriesView masked(times.view(), rows.view(), valid, 1.0);
  const auto phases = resample(masked, twice, ample);
  VSS_CHECK(phases && phases.value().times.size() == 7U);
  constexpr std::array<std::uint8_t, 7> expectedMask{1U, 0U, 0U, 0U,
                                                     1U, 1U, 1U};
  constexpr std::array<Scalar, 7> expectedValues{1.0, 0.0, 0.0, 0.0,
                                                 3.0, 3.5, 4.0};
  for (Index i = 0U; i < 7U; ++i) {
    VSS_CHECK(phases.value().times.at(i) == static_cast<Scalar>(i) / 2.0);
    VSS_CHECK(phases.value().valid.view()[i] == expectedMask.at(i));
    VSS_CHECK(phases.value().rows.at(i, 0U) == expectedValues.at(i));
  }
  auto insufficient = twice;
  insufficient.max_stopband_gain = 0.49;
  const auto rejected = resample(source, insufficient, ample);
  VSS_CHECK(!rejected && rejected.status().code() == ErrorCode::InvalidDomain);

  const Vector binomial{std::array<Scalar, 3>{0.25, 0.5, 0.25}};
  const Vector weak{std::array<Scalar, 3>{0.125, 0.75, 0.125}};
  VSS_CHECK(decimate(source, 2U, binomial.view(), ample));
  const auto weakResult = decimate(source, 2U, weak.view(), ample);
  VSS_CHECK(!weakResult &&
            weakResult.status().code() == ErrorCode::InvalidDomain);
  const Vector interior{std::array<Scalar, 5>{0.125, 0.25, 0.25, 0.25, 0.125}};
  const ResampleSpec interiorStop{.up = 1U,
                                  .down = 2U,
                                  .taps = interior.view(),
                                  .boundary = Extension::reject,
                                  .passband_end = 0.0,
                                  .stopband_start = 0.25,
                                  .max_ripple = 0.2,
                                  .max_stopband_gain = 0.1};
  const auto rejectedInterior = resample(source, interiorStop, ample);
  VSS_CHECK(!rejectedInterior &&
            rejectedInterior.status().code() == ErrorCode::InvalidDomain);
  const auto peak = detail::certifyResponse(interior.view(), 1U, 0.0, 0.3, 0.2,
                                            0.1, true, ample);
  VSS_CHECK(peak.code() == ErrorCode::InvalidDomain);
  const auto exhausted = detail::certifyResponse(interior.view(), 1U, 0.0, 0.3,
                                                 0.2, 0.1, true, ample, 0U);
  VSS_CHECK(exhausted.code() == ErrorCode::NoConvergence);
  // Locate the exact simultaneous allocation threshold for this fixed
  // certificate.
  std::size_t lo = 0U;
  std::size_t hi = ample.bytes;
  while (lo < hi) {
    const auto mid = lo + ((hi - lo) / 2U);
    auto budget = ample;
    budget.bytes = mid;
    const auto status = detail::certifyResponse(binomial.view(), 1U, 0.0, 0.25,
                                                0.0, 0.5, true, budget);
    if (status.ok()) {
      hi = mid;
    } else {
      VSS_CHECK(status.code() == ErrorCode::ResourceLimit);
      lo = mid + 1U;
    }
  }
  VSS_CHECK(lo > 0U);
  auto exact = ample;
  exact.bytes = lo;
  VSS_CHECK(detail::certifyResponse(binomial.view(), 1U, 0.0, 0.25, 0.0, 0.5,
                                    true, exact)
                .ok());
  --exact.bytes;
  VSS_CHECK(detail::certifyResponse(binomial.view(), 1U, 0.0, 0.25, 0.0, 0.5,
                                    true, exact)
                .code() == ErrorCode::ResourceLimit);

  // The public operation charges output and certificate workspace together.
  lo = 0U;
  hi = ample.bytes;
  while (lo < hi) {
    const auto mid = lo + ((hi - lo) / 2U);
    auto budget = ample;
    budget.bytes = mid;
    const auto result = decimate(source, 2U, binomial.view(), budget);
    if (result) {
      hi = mid;
    } else {
      VSS_CHECK(result.status().code() == ErrorCode::ResourceLimit);
      lo = mid + 1U;
    }
  }
  VSS_CHECK(lo > 0U);
  auto combined = ample;
  combined.bytes = lo;
  VSS_CHECK(decimate(source, 2U, binomial.view(), combined));
  --combined.bytes;
  const auto below = decimate(source, 2U, binomial.view(), combined);
  VSS_CHECK(!below && below.status().code() == ErrorCode::ResourceLimit);

  const Vector interiorTimes{std::array<Scalar, 3>{0.0, 2.0, 4.0}};
  Matrix interiorRows(3U, 1U);
  interiorRows.at(0U, 0U) = 0.0;
  interiorRows.at(1U, 0U) = 4.0;
  interiorRows.at(2U, 0U) = 5.0;
  const std::array<std::uint8_t, 3> interiorMask{0U, 1U, 0U};
  const SeriesView interiorSource(interiorTimes.view(), interiorRows.view(),
                                  interiorMask);
  const Vector interiorTarget{std::array<Scalar, 1>{2.0}};
  const auto exactKnot =
      interpolateIrregular(interiorSource, interiorTarget.view(), {}, ample);
  VSS_CHECK(exactKnot && exactKnot.value().valid.view()[0] == 1U);
  VSS_CHECK(exactKnot.value().times.at(0U) == 2.0 &&
            exactKnot.value().rows.at(0U, 0U) == 4.0);

  // A two-point uncertain target time gives a separate moment reference.
  const SeriesView timingSource(interiorTimes.view(), interiorRows.view());
  const Vector timingTargets{std::array<Scalar, 2>{1.5, 2.5}};
  const auto timing =
      interpolateIrregular(timingSource, timingTargets.view(), {}, ample);
  VSS_CHECK(timing);
  VSS_CHECK(timing.value().valid.view()[0] == 1U &&
            timing.value().valid.view()[1] == 1U);
  VSS_CHECK(timing.value().times.at(0U) == 1.5 &&
            timing.value().times.at(1U) == 2.5);
  const Scalar early = timing.value().rows.at(0U, 0U);
  const Scalar late = timing.value().rows.at(1U, 0U);
  VSS_CHECK(early == 3.0 && late == 17.0 / 4.0);
  const Scalar mean = (early + late) / 2.0;
  const Scalar variance =
      ((early - mean) * (early - mean) + (late - mean) * (late - mean)) / 2.0;
  VSS_CHECK(mean == 29.0 / 8.0 && variance == 25.0 / 64.0);

  const Vector knotTimes{std::array<Scalar, 3>{0.0, 1.0, 3.0}};
  Matrix knotRows(3U, 1U);
  knotRows.at(0U, 0U) = 1.0;
  knotRows.at(1U, 0U) = 3.0;
  knotRows.at(2U, 0U) = 7.0;
  const SeriesView knots(knotTimes.view(), knotRows.view());
  const Vector grid{std::array<Scalar, 4>{0.0, 1.0, 2.0, 3.0}};
  const auto interpolated = interpolateIrregular(knots, grid.view(), {}, ample);
  VSS_CHECK(interpolated);
  const Vector expected{std::array<Scalar, 4>{1.0, 3.0, 5.0, 7.0}};
  Vector values(4U);
  for (Index i = 0U; i < 4U; ++i) {
    VSS_CHECK(interpolated.value().times.at(i) == grid.at(i));
    VSS_CHECK(interpolated.value().rows.at(i, 0U) == expected.at(i));
    values.at(i) = interpolated.value().rows.at(i, 0U);
  }
  const Vector rectangular(4U, 1.0);
  const auto spectrum = periodogram(values.view(), 1.0, rectangular.view(),
                                    SpectrumSide::one, Detrend::none, ample);
  VSS_CHECK(spectrum && spectrum.value().power.size() == 3U);
  constexpr std::array<Scalar, 3> density{64.0, 16.0, 4.0};
  Scalar integral = 0.0;
  for (Index i = 0U; i < 3U; ++i) {
    VSS_CHECK(std::abs(spectrum.value().power.at(i) - density.at(i)) < 1.0e-12);
    integral += spectrum.value().power.at(i) * spectrum.value().step;
  }
  VSS_CHECK(std::abs(integral - 21.0) < 1.0e-12);
  const std::array<std::uint8_t, 3> knotMask{0U, 1U, 0U};
  const SeriesView maskedKnots(knotTimes.view(), knotRows.view(), knotMask);
  const Vector middle{std::array<Scalar, 1>{1.0}};
  const auto knot = interpolateIrregular(maskedKnots, middle.view(), {}, ample);
  VSS_CHECK(knot && knot.value().valid.view()[0] == 1U);
  VSS_CHECK(knot.value().times.at(0U) == 1.0 &&
            knot.value().rows.at(0U, 0U) == 3.0);
}
} // namespace

int main() try {
  acceptedResamplingContracts();
  using namespace vss::math;
  using namespace vss::math::signal;
  const std::array<double, 2U> sourceTimes{0.0, 2.0};
  Vector times{std::span<const double>{sourceTimes}};
  Matrix rows(2U, 1U);
  rows.at(0U, 0U) = 0.0;
  rows.at(1U, 0U) = 4.0;
  SeriesView const source(times.view(), rows.view());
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
  const std::array<double, 4U> stridedTimeStorage{0.0, -99.0, 2.0, -99.0};
  const auto stridedTimeView = ConstVectorView::create(
      std::span<const double>{stridedTimeStorage}, 2U, 2U);
  if (!stridedTimeView) {
    std::cerr << "C054 strided time fixture creation failed\n";
    return 1;
  }
  SeriesView const stridedSource(stridedTimeView.value(), rows.view());
  const auto stridedInterpolation =
      interpolateIrregular(stridedSource, targets.view(), {}, limits);
  if (!stridedInterpolation ||
      stridedInterpolation.value().rows.at(0U, 0U) != 2.0) {
    std::cerr << "C054 strided source-time search failed\n";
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
  InterpolateSpec const reject{};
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
  SeriesView const noSource(noSourceTime.view(), noSourceRows.view());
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
  SeriesView const partiallyValid(times.view(), rows.view(), partialMask);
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
  invalidPolicy.extrapolation = std::bit_cast<Extrapolation>(
      static_cast<std::underlying_type_t<Extrapolation>>(255));
  const auto badPolicy =
      interpolateIrregular(source, targets.view(), invalidPolicy, limits);
  const std::array<std::uint8_t, 2U> badMask{1U, 2U};
  SeriesView const malformedMask(times.view(), rows.view(), badMask);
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
  SeriesView const extremeSource(times.view(), extremeRows.view());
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

  // Unit-rate resampling is an identity with an owned uniform time axis.
  const std::array<double, 1U> identityTap{1.0};
  Vector identityTaps{std::span<const double>{identityTap}};
  const std::array<double, 3U> regularTimes{0.0, 1.0, 2.0};
  const std::array<double, 3U> regularValues{3.0, -2.0, 7.0};
  Vector regularTime{std::span<const double>{regularTimes}};
  Matrix regularRows(3U, 1U);
  for (Index i = 0; i < regularValues.size(); ++i) {
    regularRows.at(i, 0U) = regularValues.at(i);
  }
  SeriesView const regular(regularTime.view(), regularRows.view(), {}, 1.0);
  constexpr Limits filterLimits{.elements = 1U << 22U,
                                .bytes = static_cast<std::size_t>(64U) * 1024U *
                                         1024U,
                                .evaluations = 0U};
  ResampleSpec identity{.up = 1U,
                        .down = 1U,
                        .taps = identityTaps.view(),
                        .boundary = Extension::zero,
                        .passband_end = 0.1,
                        .stopband_start = 0.2,
                        .max_ripple = 0.0,
                        .max_stopband_gain = 1.0};
  const auto identityResult = resample(regular, identity, filterLimits);
  if (!identityResult || identityResult.value().times.size() != 3U ||
      identityResult.value().uniform_step != 1.0 ||
      identityResult.value().rows.at(0U, 0U) != 3.0 ||
      identityResult.value().rows.at(1U, 0U) != -2.0 ||
      identityResult.value().rows.at(2U, 0U) != 7.0 ||
      identityResult.value().valid.view()[2] != 1U) {
    if (!identityResult) {
      std::cerr << "identity status "
                << static_cast<int>(identityResult.status().code()) << ' '
                << identityResult.status().message() << '\n';
    }
    std::cerr << "C054 identity resampling failed\n";
    return 1;
  }
  constexpr Limits certificateDeniedLimits{
      .elements = 4U, .bytes = 18U, .evaluations = 0U};
  const auto certificateDenied =
      resample(regular, identity, certificateDeniedLimits);
  if (certificateDenied ||
      certificateDenied.status().code() != ErrorCode::ResourceLimit) {
    std::cerr << "C054 certificate allocation ceiling was not enforced\n";
    return 1;
  }
  const std::array<double, 1U> oneTime{0.0};
  Vector oneTimeVector{std::span<const double>{oneTime}};
  Matrix oneRow(1U, 1U);
  oneRow.at(0U, 0U) = 2.0;
  SeriesView const singleSample(oneTimeVector.view(), oneRow.view(), {}, 1.0);
  ResampleSpec enormousRate = identity;
  enormousRate.up = static_cast<Index>(1'000'000'000'000ULL);
  enormousRate.stopband_start = 1.0e-15;
  const auto emptyPhases = resample(singleSample, enormousRate, filterLimits);
  if (emptyPhases || emptyPhases.status().code() != ErrorCode::InvalidDomain) {
    std::cerr << "C054 empty polyphase branches were not rejected\n";
    return 1;
  }
  const std::array<double, 3U> upsampleTaps{0.5, 1.0, 0.5};
  Vector upsampleFilter{std::span<const double>{upsampleTaps}};
  ResampleSpec const rationalRate{.up = 2U,
                                  .down = 1U,
                                  .taps = upsampleFilter.view(),
                                  .boundary = Extension::zero,
                                  .passband_end = 0.1,
                                  .stopband_start = 0.25,
                                  .max_ripple = 0.1,
                                  .max_stopband_gain = 0.5};
  const auto upsampled = resample(regular, rationalRate, filterLimits);
  if (!upsampled || upsampled.value().times.size() != 5U ||
      upsampled.value().uniform_step != 0.5 ||
      upsampled.value().times.at(4U) != 2.0) {
    if (!upsampled) {
      std::cerr << "rational-rate status "
                << static_cast<int>(upsampled.status().code()) << ' '
                << upsampled.status().message() << '\n';
    }
    std::cerr << "C054 rational resampling cadence failed\n";
    return 1;
  }
  ResampleSpec exactBandEdge = rationalRate;
  exactBandEdge.passband_end = 0.125;
  exactBandEdge.max_ripple = 0.15;
  const auto exactEdgeAccepted = resample(regular, exactBandEdge, filterLimits);
  exactBandEdge.max_ripple = 0.14;
  const auto exactEdgeRejected = resample(regular, exactBandEdge, filterLimits);
  if (!exactEdgeAccepted || exactEdgeRejected ||
      exactEdgeRejected.status().code() != ErrorCode::InvalidDomain) {
    std::cerr << "C054 inclusive passband edge comparison failed\n";
    return 1;
  }
  const std::array<double, 5U> cosineSquaredTaps{0.25, 0.0, 0.5, 0.0, 0.25};
  Vector cosineSquaredFilter{std::span<const double>{cosineSquaredTaps}};
  ResampleSpec eighthTurn{.up = 1U,
                          .down = 1U,
                          .taps = cosineSquaredFilter.view(),
                          .boundary = Extension::zero,
                          .passband_end = 0.125,
                          .stopband_start = 0.3,
                          .max_ripple = 0.5,
                          .max_stopband_gain = 1.0};
  const auto eighthTurnAccepted = resample(regular, eighthTurn, filterLimits);
  eighthTurn.max_ripple = 0.499;
  const auto eighthTurnRejected = resample(regular, eighthTurn, filterLimits);
  if (!eighthTurnAccepted || eighthTurnRejected ||
      eighthTurnRejected.status().code() != ErrorCode::InvalidDomain) {
    std::cerr << "C054 rational cosine endpoint enclosure failed\n";
    return 1;
  }
  const std::array<double, 7U> repeatedStationaryTaps{
      0.0125, -0.075, 0.1875, 0.75, 0.1875, -0.075, 0.0125};
  Vector repeatedStationaryFilter{
      std::span<const double>{repeatedStationaryTaps}};
  ResampleSpec const repeatedStationary{.up = 1U,
                                        .down = 1U,
                                        .taps = repeatedStationaryFilter.view(),
                                        .boundary = Extension::zero,
                                        .passband_end = 0.1,
                                        .stopband_start = 0.2,
                                        .max_ripple = 0.01,
                                        .max_stopband_gain = 1.0};
  const auto repeatedRoot = resample(regular, repeatedStationary, filterLimits);
  if (!repeatedRoot) {
    std::cerr << "C054 repeated stationary endpoint root failed: "
              << repeatedRoot.status().message() << '\n';
    return 1;
  }
  const std::array<double, 2U> largeOriginTimes{1.0e16, 1.0e16 + 2.0};
  Vector largeOrigin{std::span<const double>{largeOriginTimes}};
  Matrix twoRows(2U, 1U);
  twoRows.at(0U, 0U) = 1.0;
  twoRows.at(1U, 0U) = 2.0;
  SeriesView const largeOriginSeries(largeOrigin.view(), twoRows.view(), {},
                                     2.0);
  const auto collapsedTimes =
      resample(largeOriginSeries, rationalRate, filterLimits);
  if (collapsedTimes ||
      collapsedTimes.status().code() != ErrorCode::NonFiniteResult) {
    std::cerr << "C054 timestamp collapse was not rejected\n";
    return 1;
  }
  const std::array<std::uint8_t, 3U> identityMask{1U, 0U, 1U};
  regularRows.at(1U, 0U) = std::numeric_limits<double>::quiet_NaN();
  SeriesView const maskedRegular(regularTime.view(), regularRows.view(),
                                 identityMask, 1.0);
  const auto maskedIdentity = resample(maskedRegular, identity, filterLimits);
  if (!maskedIdentity || maskedIdentity.value().valid.view()[1] != 0U ||
      maskedIdentity.value().rows.at(1U, 0U) != 0.0 ||
      std::signbit(maskedIdentity.value().rows.at(1U, 0U))) {
    std::cerr << "C054 identity read or retained an invalid sample\n";
    return 1;
  }
  regularRows.at(1U, 0U) = regularValues[1];
  identity.stopband_start = identity.passband_end;
  const auto invalidBands = resample(regular, identity, filterLimits);
  if (invalidBands ||
      invalidBands.status().code() != ErrorCode::InvalidDomain) {
    std::cerr << "C054 overlapping response bands were accepted\n";
    return 1;
  }

  // The response must be certified between the band edges, not sampled only
  // at those edges: this symmetric five-tap response peaks at |H|=1/8 inside
  // the requested stopband.
  const std::array<double, 5U> interiorPeakTaps{0.125, 0.25, 0.25, 0.25, 0.125};
  Vector interiorPeak{std::span<const double>{interiorPeakTaps}};
  ResampleSpec const rejectedPeak{.up = 1U,
                                  .down = 1U,
                                  .taps = interiorPeak.view(),
                                  .boundary = Extension::zero,
                                  .passband_end = 0.1,
                                  .stopband_start = 0.3,
                                  .max_ripple = 0.2,
                                  .max_stopband_gain = 0.1};
  const auto badInteriorPeak = resample(regular, rejectedPeak, filterLimits);
  if (badInteriorPeak ||
      badInteriorPeak.status().code() != ErrorCode::InvalidDomain) {
    std::cerr << "C054 interior stopband extremum was not rejected\n";
    return 1;
  }
  const auto cappedCertificate = detail::certifyResponse(
      interiorPeak.view(), 1U, 0.0, 0.3, 0.2, 0.1, true,
      Limits{.elements = 1U << 22U,
             .bytes = static_cast<std::size_t>(64U) * 1024U * 1024U,
             .evaluations = 0U},
      0U);
  if (cappedCertificate.code() != ErrorCode::NoConvergence) {
    std::cerr << "C054 actual refinement-cap refusal was not reported\n";
    return 1;
  }
  const auto memoryDenied = detail::certifyResponse(
      interiorPeak.view(), 1U, 0.0, 0.3, 0.2, 0.1, true,
      Limits{.elements = 1U, .bytes = 1U, .evaluations = 0U});
  if (memoryDenied.code() != ErrorCode::ResourceLimit) {
    std::cerr << "C054 certificate storage denial was not reported\n";
    return 1;
  }

  // A centered binomial anti-alias filter cancels the interior alternating
  // component; reject boundaries mark unsupported outputs invalid.
  const std::array<double, 3U> binomialTaps{0.25, 0.5, 0.25};
  Vector binomial{std::span<const double>{binomialTaps}};
  const std::array<double, 5U> alternating{1.0, -1.0, 1.0, -1.0, 1.0};
  const std::array<double, 5U> fiveTimes{0.0, 1.0, 2.0, 3.0, 4.0};
  Vector fiveTime{std::span<const double>{fiveTimes}};
  Matrix alternatingRows(5U, 1U);
  for (Index i = 0; i < alternating.size(); ++i) {
    alternatingRows.at(i, 0U) = alternating.at(i);
  }
  SeriesView const alternatingSeries(fiveTime.view(), alternatingRows.view(),
                                     {}, 1.0);
  const auto decimated =
      decimate(alternatingSeries, 2U, binomial.view(), filterLimits);
  if (!decimated || decimated.value().times.size() != 3U ||
      decimated.value().uniform_step != 2.0 ||
      decimated.value().valid.view()[0] != 0U ||
      decimated.value().valid.view()[1] != 1U ||
      decimated.value().rows.at(1U, 0U) != 0.0 ||
      decimated.value().valid.view()[2] != 0U) {
    if (decimated) {
      std::cerr << "diag " << decimated.value().times.size() << ' '
                << decimated.value().uniform_step.value_or(-1.0) << ' '
                << static_cast<int>(decimated.value().valid.view()[0]) << ' '
                << static_cast<int>(decimated.value().valid.view()[1]) << ' '
                << decimated.value().rows.at(1U, 0U) << ' '
                << static_cast<int>(decimated.value().valid.view()[2]) << '\n';
    } else {
      std::cerr << "error " << static_cast<int>(decimated.status().code())
                << ' ' << decimated.status().message() << '\n';
    }
    std::cerr << "C054 decimation and alias rejection failed\n";
    return 1;
  }
  const auto factorOne =
      decimate(regular, 1U, identityTaps.view(), filterLimits);
  if (!factorOne || factorOne.value().times.size() != regularTimes.size() ||
      factorOne.value().uniform_step != 1.0) {
    std::cerr << "C054 factor-one DC-only decimation failed\n";
    return 1;
  }
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
