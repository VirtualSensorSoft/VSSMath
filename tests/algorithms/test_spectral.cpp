#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <complex>
#include <iostream>
#include <limits>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/signal/Spectral.hpp>

namespace {

using vss::math::ErrorCode;
using vss::math::Limits;
using vss::math::Scalar;
using vss::math::Vector;
using vss::math::signal::coherence;
using vss::math::signal::crossSpectrum;
using vss::math::signal::Detrend;
using vss::math::signal::equivalentNoiseBandwidth;
using vss::math::signal::periodogram;
using vss::math::signal::SpectrumSide;
using vss::math::signal::welchPSD;
using vss::math::signal::WelchSpec;
using vss::math::signal::windowGain;

constexpr Limits ample{.elements = 1'000'000U,
                       .bytes = static_cast<std::size_t>(64U) * 1024U * 1024U,
                       .evaluations =
                           std::numeric_limits<std::uint64_t>::max()};

template <class Enum> Enum invalidEnumValue() {
  volatile const std::uint8_t rawValue = 255U;
  // Deliberately construct an out-of-range value for invalid-enumerator tests.
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  return static_cast<Enum>(rawValue);
}

void close(Scalar actual, Scalar expected, Scalar tolerance = 1.0e-12) {
  if (std::abs(actual - expected) > tolerance) {
    std::cerr << "expected " << expected << ", got " << actual << '\n';
    VSS_CHECK(false);
  }
}

void periodogramReturnsOneSidedDensityAndFrequencyMetadata() {
  const Vector wave{std::array<Scalar, 4U>{1.0, 0.0, -1.0, 0.0}};
  const Vector rectangular(4U, 1.0);
  const auto result = periodogram(wave.view(), 4.0, rectangular.view(),
                                  SpectrumSide::one, Detrend::none, ample);
  VSS_CHECK(result.hasValue());
  if (!result) {
    return;
  }
  const auto& spectrum = result.value();
  VSS_CHECK(spectrum.frequencies.size() == 3U);
  VSS_CHECK(spectrum.power.size() == 3U);
  VSS_CHECK(spectrum.side == SpectrumSide::one);
  close(spectrum.step, 1.0);
  close(spectrum.gain, 1.0);
  VSS_CHECK(spectrum.bandwidth.has_value());
  if (spectrum.bandwidth.has_value()) {
    close(*spectrum.bandwidth, 1.0);
  }
  close(spectrum.frequencies.at(0U), 0.0);
  close(spectrum.frequencies.at(1U), 1.0);
  close(spectrum.frequencies.at(2U), 2.0);
  close(spectrum.power.at(0U), 0.0);
  close(spectrum.power.at(1U), 0.5);
  close(spectrum.power.at(2U), 0.0);
  close((spectrum.power.at(0U) * spectrum.step) +
            (spectrum.power.at(1U) * spectrum.step) +
            (spectrum.power.at(2U) * spectrum.step),
        0.5);
}

void periodogramPreservesConstantSignalPower() {
  const Vector constant(4U, 1.0);
  const Vector rectangular(4U, 1.0);
  const auto result = periodogram(constant.view(), 4.0, rectangular.view(),
                                  SpectrumSide::one, Detrend::none, ample);
  VSS_CHECK(result.hasValue());
  if (!result) {
    return;
  }
  close(result.value().power.at(0U), 1.0);
  close(result.value().power.at(1U), 0.0);
  close(result.value().power.at(2U), 0.0);
  close((result.value().power.at(0U) * result.value().step) +
            (result.value().power.at(1U) * result.value().step) +
            (result.value().power.at(2U) * result.value().step),
        1.0);
}

void periodogramPreservesTwoSidedBinsAndDetrendingModes() {
  const Vector wave{std::array<Scalar, 4U>{1.0, 0.0, -1.0, 0.0}};
  const Vector rectangular(4U, 1.0);
  const auto twoSided = periodogram(wave.view(), 4.0, rectangular.view(),
                                    SpectrumSide::two, Detrend::none, ample);
  VSS_CHECK(twoSided.hasValue());
  if (twoSided) {
    VSS_CHECK(twoSided.value().frequencies.size() == 4U);
    close(twoSided.value().frequencies.at(2U), -2.0);
    close(twoSided.value().frequencies.at(3U), -1.0);
    close(twoSided.value().power.at(1U), 0.25);
    close(twoSided.value().power.at(3U), 0.25);
  }

  const Vector constant{std::array<Scalar, 4U>{2.0, 2.0, 2.0, 2.0}};
  const auto demeaned =
      periodogram(constant.view(), 4.0, rectangular.view(), SpectrumSide::one,
                  Detrend::constant, ample);
  VSS_CHECK(demeaned.hasValue());
  if (demeaned) {
    for (std::size_t i = 0U; i < demeaned.value().power.size(); ++i) {
      close(demeaned.value().power.at(i), 0.0);
    }
  }

  const Vector ramp{std::array<Scalar, 4U>{1.0, 2.0, 3.0, 4.0}};
  const auto detrended = periodogram(ramp.view(), 4.0, rectangular.view(),
                                     SpectrumSide::one, Detrend::linear, ample);
  VSS_CHECK(detrended.hasValue());
  if (detrended) {
    for (std::size_t i = 0U; i < detrended.value().power.size(); ++i) {
      close(detrended.value().power.at(i), 0.0);
    }
  }

  const Vector oddImpulse{std::array<Scalar, 5U>{1.0, 0.0, 0.0, 0.0, 0.0}};
  const Vector oddWindow(5U, 1.0);
  const auto odd = periodogram(oddImpulse.view(), 5.0, oddWindow.view(),
                               SpectrumSide::one, Detrend::none, ample);
  VSS_CHECK(odd.hasValue());
  if (odd) {
    VSS_CHECK(odd.value().power.size() == 3U);
    for (std::size_t i = 0U; i < odd.value().power.size(); ++i) {
      close(odd.value().power.at(i), i == 0U ? 0.04 : 0.08);
    }
    close(odd.value().frequencies.at(2U), 2.0);
  }
}

void welchMatchesOneSegmentAndAveragesOnlyCompleteSegments() {
  const Vector rectangular(4U, 1.0);
  const Vector wave{std::array<Scalar, 4U>{1.0, 0.0, -1.0, 0.0}};
  const WelchSpec oneSegment{.window = rectangular.view(),
                             .segment = 4U,
                             .overlap = 0U,
                             .transform = 4U,
                             .side = SpectrumSide::one,
                             .detrend = Detrend::none};
  const auto direct = periodogram(wave.view(), 4.0, rectangular.view(),
                                  SpectrumSide::one, Detrend::none, ample);
  const auto welch = welchPSD(wave.view(), 4.0, oneSegment, ample);
  VSS_CHECK(direct.hasValue());
  VSS_CHECK(welch.hasValue());
  if (direct && welch) {
    for (std::size_t i = 0U; i < direct.value().power.size(); ++i) {
      close(welch.value().power.at(i), direct.value().power.at(i));
    }
  }

  const Vector twoAmplitudes{
      std::array<Scalar, 9U>{1.0, 0.0, -1.0, 0.0, 2.0, 0.0, -2.0, 0.0, 99.0}};
  const WelchSpec twoSegments{.window = rectangular.view(),
                              .segment = 4U,
                              .overlap = 0U,
                              .transform = 4U,
                              .side = SpectrumSide::one,
                              .detrend = Detrend::none};
  const auto average = welchPSD(twoAmplitudes.view(), 4.0, twoSegments, ample);
  VSS_CHECK(average.hasValue());
  if (average) {
    close(average.value().power.at(1U), 1.25);
  }

  const WelchSpec padded{.window = rectangular.view(),
                         .segment = 4U,
                         .overlap = 0U,
                         .transform = 8U,
                         .side = SpectrumSide::one,
                         .detrend = Detrend::none};
  const auto zeroPadded = welchPSD(wave.view(), 4.0, padded, ample);
  VSS_CHECK(zeroPadded.hasValue());
  if (zeroPadded) {
    VSS_CHECK(zeroPadded.value().power.size() == 5U);
    close(zeroPadded.value().step, 0.5);
    close(zeroPadded.value().power.at(1U), 0.25);
    close(zeroPadded.value().power.at(2U), 0.5);
    close(zeroPadded.value().power.at(3U), 0.25);
  }
}

void crossSpectrumUsesConjugateFirstInputAndWelchNormalization() {
  const Vector first{std::array<Scalar, 4U>{1.0, 0.0, -1.0, 0.0}};
  const Vector delayed{std::array<Scalar, 4U>{0.0, 1.0, 0.0, -1.0}};
  const Vector rectangular(4U, 1.0);
  const WelchSpec policy{.window = rectangular.view(),
                         .segment = 4U,
                         .overlap = 0U,
                         .transform = 4U,
                         .side = SpectrumSide::one,
                         .detrend = Detrend::none};
  const auto result =
      crossSpectrum(first.view(), delayed.view(), 4.0, policy, ample);
  VSS_CHECK(result.hasValue());
  if (!result) {
    return;
  }
  VSS_CHECK(result.value().frequencies.size() == 3U);
  VSS_CHECK(result.value().cross.view().size() == 3U);
  close(result.value().frequencies.at(1U), 1.0);
  close(result.value().step, 1.0);
  close(result.value().xx.at(1U), 0.5);
  close(result.value().yy.at(1U), 0.5);
  close(result.value().cross.view()[1U].real(), 0.0);
  close(result.value().cross.view()[1U].imag(), -0.5);

  const auto firstPower = welchPSD(first.view(), 4.0, policy, ample);
  const auto delayedPower = welchPSD(delayed.view(), 4.0, policy, ample);
  VSS_CHECK(firstPower.hasValue());
  VSS_CHECK(delayedPower.hasValue());
  if (firstPower && delayedPower) {
    for (std::size_t i = 0U; i < firstPower.value().power.size(); ++i) {
      close(result.value().xx.at(i), firstPower.value().power.at(i));
      close(result.value().yy.at(i), delayedPower.value().power.at(i));
    }
  }
}

void crossSpectrumAveragesCompleteSegmentsAndConjugatesNegativeBins() {
  const Vector first{
      std::array<Scalar, 7U>{1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 100.0}};
  const Vector delayed{
      std::array<Scalar, 7U>{0.0, 1.0, 0.0, -1.0, 0.0, 1.0, -100.0}};
  const Vector rectangular(4U, 1.0);
  const WelchSpec policy{.window = rectangular.view(),
                         .segment = 4U,
                         .overlap = 2U,
                         .transform = 4U,
                         .side = SpectrumSide::two,
                         .detrend = Detrend::none};
  const auto result =
      crossSpectrum(first.view(), delayed.view(), 4.0, policy, ample);
  VSS_CHECK(result.hasValue());
  if (!result) {
    return;
  }
  VSS_CHECK(result.value().frequencies.size() == 4U);
  close(result.value().frequencies.at(1U), 1.0);
  close(result.value().frequencies.at(3U), -1.0);
  close(result.value().cross.view()[1U].real(), 0.0);
  close(result.value().cross.view()[1U].imag(), -0.25);
  close(result.value().cross.view()[3U].real(), 0.0);
  close(result.value().cross.view()[3U].imag(), 0.25);

  auto inconsistent = result.value();
  inconsistent.frequencies.at(1U) = 0.5;
  VSS_CHECK(coherence(inconsistent, ample).status().code() ==
            ErrorCode::InvalidDomain);
}

void coherenceIsBoundedAndRejectsUndefinedOrInconsistentBins() {
  const Vector pulse{std::array<Scalar, 4U>{1.0, 0.0, 0.0, 0.0}};
  const Vector rectangular(4U, 1.0);
  const WelchSpec policy{.window = rectangular.view(),
                         .segment = 4U,
                         .overlap = 0U,
                         .transform = 4U,
                         .side = SpectrumSide::one,
                         .detrend = Detrend::none};
  auto spectrum = crossSpectrum(pulse.view(), pulse.view(), 4.0, policy, ample);
  VSS_CHECK(spectrum.hasValue());
  if (!spectrum) {
    return;
  }

  const auto identical = coherence(spectrum.value(), ample);
  VSS_CHECK(identical.hasValue());
  if (identical) {
    for (std::size_t i = 0U; i < identical.value().size(); ++i) {
      close(identical.value().at(i), 1.0);
    }
  }

  spectrum.value().xx.at(1U) *=
      1.0 - (16.0 * std::numeric_limits<Scalar>::epsilon());
  const auto roundoffBound = coherence(spectrum.value(), ample);
  VSS_CHECK(roundoffBound.hasValue());
  if (roundoffBound) {
    close(roundoffBound.value().at(1U), 1.0);
  }
  const Vector zeroSignal(4U, 0.0);
  auto zeroPowerSpectrum =
      crossSpectrum(pulse.view(), zeroSignal.view(), 4.0, policy, ample);
  VSS_CHECK(zeroPowerSpectrum.hasValue());
  if (zeroPowerSpectrum) {
    VSS_CHECK(zeroPowerSpectrum.value().xx.at(1U) > 0.0);
    VSS_CHECK(zeroPowerSpectrum.value().yy.at(1U) == 0.0);
    VSS_CHECK(zeroPowerSpectrum.value().cross.view()[1U] ==
              std::complex<Scalar>{});
    VSS_CHECK(coherence(zeroPowerSpectrum.value(), ample).status().code() ==
              ErrorCode::InvalidDomain);
  }
  spectrum.value().xx.at(1U) = 0.0625;
  VSS_CHECK(coherence(spectrum.value(), ample).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(coherence(spectrum.value(),
                      Limits{.elements = 1U, .bytes = 8U, .evaluations = 0U})
                .status()
                .code() == ErrorCode::ResourceLimit);
}

void crossSpectrumRejectsMismatchedAndInvalidWelchInputs() {
  const Vector four{std::array<Scalar, 4U>{1.0, 0.0, -1.0, 0.0}};
  const Vector three{std::array<Scalar, 3U>{1.0, 0.0, -1.0}};
  const Vector invalid{std::array<Scalar, 4U>{
      1.0, 0.0, std::numeric_limits<Scalar>::quiet_NaN(), 0.0}};
  const Vector rectangular(4U, 1.0);
  const Vector shortWindow(3U, 1.0);
  const WelchSpec policy{.window = rectangular.view(),
                         .segment = 4U,
                         .overlap = 0U,
                         .transform = 4U,
                         .side = SpectrumSide::one,
                         .detrend = Detrend::none};
  VSS_CHECK(crossSpectrum(four.view(), three.view(), 4.0, policy, ample)
                .status()
                .code() == ErrorCode::DimensionMismatch);
  VSS_CHECK(crossSpectrum(four.view(), four.view(), 0.0, policy, ample)
                .status()
                .code() == ErrorCode::InvalidDomain);
  VSS_CHECK(crossSpectrum(four.view(), four.view(), 4.0,
                          WelchSpec{.window = rectangular.view(),
                                    .segment = 4U,
                                    .overlap = 4U,
                                    .transform = 4U,
                                    .side = SpectrumSide::one,
                                    .detrend = Detrend::none},
                          ample)
                .status()
                .code() == ErrorCode::InvalidDomain);
  VSS_CHECK(
      crossSpectrum(four.view(), four.view(), 4.0, policy,
                    Limits{.elements = 4U, .bytes = 64U, .evaluations = 0U})
          .status()
          .code() == ErrorCode::ResourceLimit);
  VSS_CHECK(crossSpectrum(three.view(), three.view(), 4.0, policy, ample)
                .status()
                .code() == ErrorCode::InsufficientSamples);
  VSS_CHECK(crossSpectrum(invalid.view(), four.view(), 4.0, policy, ample)
                .status()
                .code() == ErrorCode::NonFiniteInput);
  VSS_CHECK(crossSpectrum(four.view(), four.view(), 4.0,
                          WelchSpec{.window = shortWindow.view(),
                                    .segment = 4U,
                                    .overlap = 0U,
                                    .transform = 4U,
                                    .side = SpectrumSide::one,
                                    .detrend = Detrend::none},
                          ample)
                .status()
                .code() == ErrorCode::DimensionMismatch);
}

void invalidDimensionsDomainsAndBudgetsReturnDiagnostics() {
  const Vector one{std::array<Scalar, 1U>{1.0}};
  const Vector empty;
  const Vector rectangular(4U, 1.0);
  const Vector zeroWindow(4U, 0.0);
  VSS_CHECK(periodogram(empty.view(), 1.0, empty.view(), SpectrumSide::one,
                        Detrend::none, ample)
                .status()
                .code() == ErrorCode::InsufficientSamples);
  VSS_CHECK(periodogram(one.view(), 1.0, rectangular.view(), SpectrumSide::one,
                        Detrend::none, ample)
                .status()
                .code() == ErrorCode::DimensionMismatch);
  VSS_CHECK(periodogram(rectangular.view(), 0.0, rectangular.view(),
                        SpectrumSide::one, Detrend::none, ample)
                .status()
                .code() == ErrorCode::InvalidDomain);
  VSS_CHECK(periodogram(rectangular.view(), 4.0, zeroWindow.view(),
                        SpectrumSide::one, Detrend::none, ample)
                .status()
                .code() == ErrorCode::InvalidDomain);
  VSS_CHECK(periodogram(rectangular.view(), 4.0, rectangular.view(),
                        invalidEnumValue<SpectrumSide>(), Detrend::none, ample)
                .status()
                .code() == ErrorCode::InvalidDomain);
  VSS_CHECK(periodogram(rectangular.view(), 4.0, rectangular.view(),
                        SpectrumSide::one, invalidEnumValue<Detrend>(), ample)
                .status()
                .code() == ErrorCode::InvalidDomain);
  const WelchSpec badOverlap{.window = rectangular.view(),
                             .segment = 4U,
                             .overlap = 4U,
                             .transform = 4U,
                             .side = SpectrumSide::one,
                             .detrend = Detrend::none};
  VSS_CHECK(
      welchPSD(rectangular.view(), 4.0, badOverlap, ample).status().code() ==
      ErrorCode::InvalidDomain);
  const WelchSpec shortTransform{.window = rectangular.view(),
                                 .segment = 4U,
                                 .overlap = 0U,
                                 .transform = 3U,
                                 .side = SpectrumSide::one,
                                 .detrend = Detrend::none};
  VSS_CHECK(welchPSD(rectangular.view(), 4.0, shortTransform, ample)
                .status()
                .code() == ErrorCode::InvalidDomain);
  VSS_CHECK(welchPSD(one.view(), 4.0,
                     WelchSpec{.window = rectangular.view(),
                               .segment = 4U,
                               .overlap = 0U,
                               .transform = 4U,
                               .side = SpectrumSide::one,
                               .detrend = Detrend::none},
                     ample)
                .status()
                .code() == ErrorCode::InsufficientSamples);
  VSS_CHECK(
      periodogram(rectangular.view(), 4.0, rectangular.view(),
                  SpectrumSide::one, Detrend::none,
                  Limits{.elements = 2U, .bytes = 1024U, .evaluations = 0U})
          .status()
          .code() == ErrorCode::ResourceLimit);
}

void windowMetricsMeetTheC086Contract() {
  const Vector rectangular(4U, 1.0);
  const Vector empty;
  const Vector signedZeroSum{std::array<Scalar, 2U>{1.0, -1.0}};
  const Vector nearCancellation{
      std::array<Scalar, 3U>{1.0, -1.0, std::ldexp(1.0, -52)}};
  const Vector large{std::array<Scalar, 2U>{
      std::numeric_limits<Scalar>::max(), std::numeric_limits<Scalar>::max()}};
  const Vector unitPair(2U, 1.0);
  const Vector negativeGain{std::array<Scalar, 2U>{-2.0, -4.0}};
  const Vector nonfinite{
      std::array<Scalar, 2U>{1.0, std::numeric_limits<Scalar>::infinity()}};

  VSS_CHECK(windowGain(empty.view()).status().code() ==
            ErrorCode::InsufficientSamples);
  VSS_CHECK(equivalentNoiseBandwidth(empty.view(), 8.0).status().code() ==
            ErrorCode::InsufficientSamples);
  VSS_CHECK(windowGain(nonfinite.view()).status().code() ==
            ErrorCode::NonFiniteInput);
  VSS_CHECK(equivalentNoiseBandwidth(nonfinite.view(), 8.0).status().code() ==
            ErrorCode::NonFiniteInput);
  VSS_CHECK(equivalentNoiseBandwidth(rectangular.view(), 0.0).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(equivalentNoiseBandwidth(rectangular.view(),
                                     std::numeric_limits<Scalar>::infinity())
                .status()
                .code() == ErrorCode::NonFiniteInput);

  const auto gain = windowGain(rectangular.view());
  const auto rectangularEnbw =
      equivalentNoiseBandwidth(rectangular.view(), 8.0);
  VSS_CHECK(gain.hasValue());
  VSS_CHECK(rectangularEnbw.hasValue());
  if (gain && rectangularEnbw) {
    close(gain.value(), 1.0);
    close(rectangularEnbw.value(), 2.0);
  }

  const auto zeroGain = windowGain(signedZeroSum.view());
  VSS_CHECK(zeroGain.hasValue());
  if (zeroGain) {
    close(zeroGain.value(), 0.0);
  }
  const auto negativeWindowGain = windowGain(negativeGain.view());
  VSS_CHECK(negativeWindowGain.hasValue());
  if (negativeWindowGain) {
    close(negativeWindowGain.value(), -3.0);
  }
  VSS_CHECK(
      equivalentNoiseBandwidth(signedZeroSum.view(), 8.0).status().code() ==
      ErrorCode::InvalidDomain);

  const auto nearCancelledEnbw =
      equivalentNoiseBandwidth(nearCancellation.view(), 1.0);
  VSS_CHECK(nearCancelledEnbw.hasValue());
  if (nearCancelledEnbw) {
    const Scalar expected = std::ldexp(1.0, 105);
    VSS_CHECK(std::abs(nearCancelledEnbw.value() - expected) <=
              expected * 1.0e-12);
  }

  const Vector scaled{std::array<Scalar, 3U>{
      std::ldexp(1.0, 500), std::ldexp(2.0, 500), std::ldexp(3.0, 500)}};
  const Vector unscaled{std::array<Scalar, 3U>{1.0, 2.0, 3.0}};
  const auto baseEnbw = equivalentNoiseBandwidth(unscaled.view(), 12.0);
  const auto scaledEnbw = equivalentNoiseBandwidth(scaled.view(), 12.0);
  VSS_CHECK(baseEnbw.hasValue());
  VSS_CHECK(scaledEnbw.hasValue());
  if (baseEnbw && scaledEnbw) {
    close(scaledEnbw.value(), baseEnbw.value());
  }

  const auto largeGain = windowGain(large.view());
  const auto largeEnbw = equivalentNoiseBandwidth(large.view(), 2.0);
  VSS_CHECK(largeGain.hasValue());
  VSS_CHECK(largeEnbw.hasValue());
  if (largeGain && largeEnbw) {
    VSS_CHECK(largeGain.value() == std::numeric_limits<Scalar>::max());
    close(largeEnbw.value(), 1.0);
  }
  const auto underflow = equivalentNoiseBandwidth(
      unitPair.view(), std::numeric_limits<Scalar>::denorm_min());
  VSS_CHECK(underflow.hasValue());
  if (underflow) {
    VSS_CHECK(underflow.value() == 0.0);
    VSS_CHECK(!std::signbit(underflow.value()));
  }
  VSS_CHECK(equivalentNoiseBandwidth(signedZeroSum.view(),
                                     std::numeric_limits<Scalar>::max())
                .status()
                .code() == ErrorCode::InvalidDomain);
  const Vector overflowingRatio{
      std::array<Scalar, 2U>{1.0, -std::nextafter(1.0, 0.0)}};
  VSS_CHECK(equivalentNoiseBandwidth(overflowingRatio.view(),
                                     std::numeric_limits<Scalar>::max())
                .status()
                .code() == ErrorCode::NonFiniteResult);
  const Vector exactSubnormalResidual{std::array<Scalar, 3U>{
      1.0, -1.0, std::numeric_limits<Scalar>::denorm_min()}};
  VSS_CHECK(equivalentNoiseBandwidth(exactSubnormalResidual.view(), 1.0)
                .status()
                .code() == ErrorCode::NonFiniteResult);

  const Vector impulse{std::array<Scalar, 3U>{1.0, 0.0, 0.0}};
  const auto spectralMetadata =
      periodogram(impulse.view(), 1.0, nearCancellation.view(),
                  SpectrumSide::one, Detrend::none, ample);
  VSS_CHECK(spectralMetadata.hasValue());
  if (spectralMetadata) {
    const auto measuredBandwidth = spectralMetadata.value().bandwidth;
    VSS_CHECK(measuredBandwidth.has_value());
    if (nearCancelledEnbw) {
      close(measuredBandwidth.value_or(0.0), nearCancelledEnbw.value());
    }
  }
}

} // namespace

int main() { // NOLINT(bugprone-exception-escape): test failures use exit
  periodogramReturnsOneSidedDensityAndFrequencyMetadata();
  periodogramPreservesConstantSignalPower();
  periodogramPreservesTwoSidedBinsAndDetrendingModes();
  welchMatchesOneSegmentAndAveragesOnlyCompleteSegments();
  crossSpectrumUsesConjugateFirstInputAndWelchNormalization();
  crossSpectrumAveragesCompleteSegmentsAndConjugatesNegativeBins();
  coherenceIsBoundedAndRejectsUndefinedOrInconsistentBins();
  crossSpectrumRejectsMismatchedAndInvalidWelchInputs();
  invalidDimensionsDomainsAndBudgetsReturnDiagnostics();
  windowMetricsMeetTheC086Contract();
}
