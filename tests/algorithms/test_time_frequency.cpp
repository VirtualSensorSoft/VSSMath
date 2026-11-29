#include "Test.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iostream>
#include <limits>
#include <utility>
#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/linear/Complex.hpp>
#include <vss/math/signal/TimeFrequency.hpp>

namespace {

using vss::math::Array;
using vss::math::Complex;
using vss::math::ErrorCode;
using vss::math::Extent;
using vss::math::Limits;
using vss::math::Scalar;
using vss::math::Vector;
using vss::math::linear::ComplexMatrix;
using vss::math::signal::Extension;
using vss::math::signal::FrameSpec;
using vss::math::signal::FrameSpectrum;
using vss::math::signal::istft;
using vss::math::signal::stft;

constexpr Limits ample{.elements = 1'000'000U,
                       .bytes = 64U * Extent{1024U} * 1024U,
                       .evaluations =
                           std::numeric_limits<std::uint64_t>::max()};

void close(Scalar actual, Scalar expected, Scalar tolerance = 1.0e-12) {
  if (std::abs(actual - expected) > tolerance) {
    std::cerr << "expected " << expected << ", got " << actual << '\n';
    VSS_CHECK(false);
  }
}

FrameSpectrum oneFrame(Extent originalLength, Extension extension,
                       std::array<Complex, 4U> values,
                       std::array<Scalar, 1U> window = {1.0}) {
  auto coefficients = Array<Complex>::copy(values, ample);
  VSS_CHECK(coefficients.hasValue());
  return FrameSpectrum{
      .frames = ComplexMatrix{.rows = 1U,
                              .columns = 4U,
                              .values = std::move(coefficients).value()},
      .window = Vector{window},
      .hop = 1U,
      .fft_length = 4U,
      .original_length = originalLength,
      .extension = extension};
}

void zeroExtensionUsesSpecifiedFrameGridAndReconstructs() {
  const Vector samples{std::array<Scalar, 5U>{1.0, 2.0, 3.0, 4.0, 5.0}};
  const Vector window{std::array<Scalar, 3U>{1.0, 2.0, 1.0}};
  const auto transformed = stft(
      samples.view(), FrameSpec{window.view(), 2U, 4U, Extension::zero}, ample);
  VSS_CHECK(transformed.hasValue());
  if (!transformed) {
    return;
  }

  const auto& result = transformed.value();
  VSS_CHECK(result.frames.rows == 3U);
  VSS_CHECK(result.frames.columns == 4U);
  VSS_CHECK(result.original_length == 5U);
  const auto coefficients = result.frames.values.view();
  const std::array<Complex, 12U> expected{
      Complex{8.0, 0.0},  Complex{-2.0, -4.0}, Complex{0.0, 0.0},
      Complex{-2.0, 4.0}, Complex{16.0, 0.0},  Complex{-2.0, -8.0},
      Complex{0.0, 0.0},  Complex{-2.0, 8.0},  Complex{5.0, 0.0},
      Complex{5.0, 0.0},  Complex{5.0, 0.0},   Complex{5.0, 0.0}};
  auto coefficient = coefficients.begin();
  for (const Complex expectedCoefficient : expected) {
    VSS_CHECK(std::abs(*coefficient - expectedCoefficient) < 1.0e-12);
    ++coefficient;
  }

  const auto reconstructed = istft(result, ample);
  VSS_CHECK(reconstructed.hasValue());
  if (reconstructed) {
    for (Extent i = 0U; i < samples.size(); ++i) {
      close(reconstructed.value().at(i), samples.at(i));
    }
  }
}

void emptyInputPreservesAnEmptyFrameGrid() {
  const Vector empty;
  const Vector window{std::array<Scalar, 2U>{1.0, 1.0}};
  const auto transformed = stft(
      empty.view(), FrameSpec{window.view(), 1U, 4U, Extension::zero}, ample);
  VSS_CHECK(transformed.hasValue());
  if (!transformed) {
    return;
  }
  VSS_CHECK(transformed.value().frames.rows == 0U);
  VSS_CHECK(transformed.value().frames.columns == 4U);
  VSS_CHECK(transformed.value().original_length == 0U);
  const auto reconstructed = istft(transformed.value(), ample);
  VSS_CHECK(reconstructed.hasValue());
  if (reconstructed) {
    VSS_CHECK(reconstructed.value().empty());
  }
}

void fullFrameModeRejectsUncoveredTailDuringInverse() {
  const Vector samples{std::array<Scalar, 5U>{1.0, 2.0, 3.0, 4.0, 5.0}};
  const Vector window{std::array<Scalar, 3U>{1.0, 2.0, 1.0}};
  const auto transformed =
      stft(samples.view(), FrameSpec{window.view(), 3U, 4U, Extension::reject},
           ample);
  VSS_CHECK(transformed.hasValue());
  if (transformed) {
    const auto reconstructed = istft(transformed.value(), ample);
    VSS_CHECK(!reconstructed.hasValue());
    VSS_CHECK(reconstructed.status().code() == ErrorCode::InvalidDomain);
  }
}

void zeroExtensionStillRejectsAnUncoveredSample() {
  const Vector samples{std::array<Scalar, 3U>{1.0, 2.0, 3.0}};
  const Vector window{std::array<Scalar, 3U>{0.0, 1.0, 0.0}};
  const auto transformed = stft(
      samples.view(), FrameSpec{window.view(), 1U, 4U, Extension::zero}, ample);
  VSS_CHECK(transformed.hasValue());
  if (transformed) {
    const auto reconstructed = istft(transformed.value(), ample);
    VSS_CHECK(!reconstructed.hasValue());
    VSS_CHECK(reconstructed.status().code() == ErrorCode::InvalidDomain);
  }
}

void emptyRowsAndMalformedExtentsAreValidated() {
  auto emptyRows = oneFrame(0U, Extension::zero,
                            {Complex{}, Complex{}, Complex{}, Complex{}});
  emptyRows.frames.rows = 0U;
  emptyRows.frames.values = Array<Complex>{};
  const auto emptyResult = istft(emptyRows, ample);
  VSS_CHECK(emptyResult.hasValue());
  if (emptyResult) {
    VSS_CHECK(emptyResult.value().empty());
  }

  auto malformed =
      oneFrame(1U, Extension::zero,
               {Complex{1.0, 0.0}, Complex{}, Complex{}, Complex{}});
  malformed.frames.columns = 5U;
  const auto result = istft(malformed, ample);
  VSS_CHECK(!result.hasValue());
  VSS_CHECK(result.status().code() == ErrorCode::DimensionMismatch);
}

void inverseRejectsNonfiniteAndNonsymmetricCoefficients() {
  auto nonfinite =
      oneFrame(1U, Extension::zero,
               {Complex{1.0, 0.0}, Complex{}, Complex{},
                Complex{std::numeric_limits<Scalar>::infinity(), 0.0}});
  const auto nonfiniteResult = istft(nonfinite, ample);
  VSS_CHECK(!nonfiniteResult.hasValue());
  VSS_CHECK(nonfiniteResult.status().code() == ErrorCode::NonFiniteInput);

  auto nonsymmetric =
      oneFrame(1U, Extension::zero,
               {Complex{1.0, 1.0e-4}, Complex{}, Complex{}, Complex{}});
  const auto symmetryResult = istft(nonsymmetric, ample);
  VSS_CHECK(!symmetryResult.hasValue());
  VSS_CHECK(symmetryResult.status().code() == ErrorCode::InvalidDomain);
}

void forwardValidatesInputsAndPreflightsOwnedFrames() {
  const Vector samples{std::array<Scalar, 3U>{
      1.0, 2.0, std::numeric_limits<Scalar>::infinity()}};
  const Vector window{std::array<Scalar, 2U>{1.0, 1.0}};
  const FrameSpec zero{window.view(), 1U, 4U, Extension::zero};
  const auto nonfinite = stft(samples.view(), zero, ample);
  VSS_CHECK(!nonfinite.hasValue());
  VSS_CHECK(nonfinite.status().code() == ErrorCode::NonFiniteInput);

  const Vector finiteSamples{std::array<Scalar, 3U>{1.0, 2.0, 3.0}};
  const auto limited =
      stft(finiteSamples.view(), zero,
           Limits{.elements = 2U, .bytes = 1024U, .evaluations = 0U});
  VSS_CHECK(!limited.hasValue());
  VSS_CHECK(limited.status().code() == ErrorCode::ResourceLimit);
}

void unsupportedModesAndInvalidFrameParametersAreRejected() {
  const Vector samples{std::array<Scalar, 2U>{1.0, 2.0}};
  const Vector window{std::array<Scalar, 1U>{1.0}};
  const auto unsupported =
      stft(samples.view(),
           FrameSpec{window.view(), 1U, 1U, Extension::periodic}, ample);
  VSS_CHECK(!unsupported.hasValue());
  VSS_CHECK(unsupported.status().code() == ErrorCode::InvalidDomain);

  const auto zeroHop = stft(
      samples.view(), FrameSpec{window.view(), 0U, 1U, Extension::zero}, ample);
  VSS_CHECK(!zeroHop.hasValue());
  VSS_CHECK(zeroHop.status().code() == ErrorCode::InvalidDomain);

  const Vector zeroWindow{std::array<Scalar, 2U>{0.0, 0.0}};
  const auto noWeight =
      stft(samples.view(),
           FrameSpec{zeroWindow.view(), 1U, 2U, Extension::zero}, ample);
  VSS_CHECK(!noWeight.hasValue());
  VSS_CHECK(noWeight.status().code() == ErrorCode::InvalidDomain);

  const Vector nonfiniteWindow{
      std::array<Scalar, 2U>{1.0, std::numeric_limits<Scalar>::quiet_NaN()}};
  const auto nonfinite =
      stft(samples.view(),
           FrameSpec{nonfiniteWindow.view(), 1U, 2U, Extension::zero}, ample);
  VSS_CHECK(!nonfinite.hasValue());
  VSS_CHECK(nonfinite.status().code() == ErrorCode::NonFiniteInput);

  const auto shortFft =
      stft(samples.view(),
           FrameSpec{zeroWindow.view(), 1U, 1U, Extension::zero}, ample);
  VSS_CHECK(!shortFft.hasValue());
  VSS_CHECK(shortFft.status().code() == ErrorCode::InvalidDomain);
}

} // namespace

int main() { // NOLINT(bugprone-exception-escape): test failures use exit
  zeroExtensionUsesSpecifiedFrameGridAndReconstructs();
  emptyInputPreservesAnEmptyFrameGrid();
  fullFrameModeRejectsUncoveredTailDuringInverse();
  zeroExtensionStillRejectsAnUncoveredSample();
  emptyRowsAndMalformedExtentsAreValidated();
  inverseRejectsNonfiniteAndNonsymmetricCoefficients();
  forwardValidatesInputsAndPreflightsOwnedFrames();
  unsupportedModesAndInvalidFrameParametersAreRejected();
}
