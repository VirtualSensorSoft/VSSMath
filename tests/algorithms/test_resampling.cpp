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
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <span>
#include <type_traits>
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
      std::abs(decimated.value().rows.at(1U, 0U)) > 1.0e-14 ||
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
}
