#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/linear/Complex.hpp>
#include <vss/math/signal/FilterDesign.hpp>
#include <vss/math/signal/Fourier.hpp>
#include <vss/math/signal/Spectral.hpp>

namespace {
using vss::math::Array;
using vss::math::Complex;
using vss::math::ErrorCode;
using vss::math::Limits;
using vss::math::Scalar;
using vss::math::Vector;
using vss::math::signal::BandKind;
using vss::math::signal::BandSpec;
using vss::math::signal::CrossSpectrum;
using vss::math::signal::WindowConvention;
using vss::math::signal::WindowKind;

template <class Enum> Enum invalidEnumValue() {
  volatile const std::uint8_t rawValue = 255U;
  // Deliberately construct an out-of-range value for invalid-enumerator tests.
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  return static_cast<Enum>(rawValue);
}

constexpr Limits ample{.elements = 100000U,
                       .bytes = static_cast<std::size_t>(16U) * 1024U * 1024U,
                       .evaluations =
                           std::numeric_limits<std::uint64_t>::max()};

void checkWindowConventions() {
  for (const auto kind :
       {WindowKind::hann, WindowKind::hamming, WindowKind::blackman}) {
    for (const auto convention :
         {WindowConvention::symmetric, WindowConvention::periodic}) {
      const auto singleton =
          vss::math::signal::windowCoefficients(1U, kind, convention, ample);
      VSS_CHECK(singleton.hasValue());
      if (singleton.hasValue()) {
        VSS_CHECK(singleton.value().size() == 1U);
        VSS_CHECK(singleton.value().at(0U) == 1.0);
      }
    }
  }
  const auto symmetric = vss::math::signal::windowCoefficients(
      3U, WindowKind::hann, WindowConvention::symmetric, ample);
  VSS_CHECK(symmetric.hasValue());
  if (symmetric.hasValue()) {
    VSS_CHECK(symmetric.value().size() == 3U);
    VSS_CHECK(std::abs(symmetric.value().at(0U)) <= 1.0e-14);
    VSS_CHECK(std::abs(symmetric.value().at(1U) - 1.0) <= 1.0e-14);
    VSS_CHECK(std::abs(symmetric.value().at(2U)) <= 1.0e-14);
  }

  const auto hamming = vss::math::signal::windowCoefficients(
      3U, WindowKind::hamming, WindowConvention::symmetric, ample);
  VSS_CHECK(hamming.hasValue());
  if (hamming.hasValue()) {
    VSS_CHECK(std::abs(hamming.value().at(0U) - 0.08) < 1e-14);
    VSS_CHECK(std::abs(hamming.value().at(1U) - 1.0) < 1e-14);
  }
  const auto blackman = vss::math::signal::windowCoefficients(
      5U, WindowKind::blackman, WindowConvention::symmetric, ample);
  VSS_CHECK(blackman.hasValue());
  if (blackman.hasValue()) {
    VSS_CHECK(std::abs(blackman.value().at(2U) - 1.0) < 1e-14);
    VSS_CHECK(blackman.value().at(0U) == blackman.value().at(4U));
  }
  // At length three the symmetric endpoint has cos(pi)=-1 and
  // the periodic interior has cos(2*pi/3)=-1/2.
  for (const auto kind :
       {WindowKind::hann, WindowKind::hamming, WindowKind::blackman}) {
    const Scalar a = kind == WindowKind::hann      ? 0.5
                     : kind == WindowKind::hamming ? 0.54
                                                   : 0.42;
    const Scalar b = kind == WindowKind::hann      ? 0.5
                     : kind == WindowKind::hamming ? 0.46
                                                   : 0.5;
    const Scalar c = kind == WindowKind::blackman ? 0.08 : 0.0;
    for (const auto convention :
         {WindowConvention::symmetric, WindowConvention::periodic}) {
      const auto window =
          vss::math::signal::windowCoefficients(3U, kind, convention, ample);
      VSS_CHECK(window);
      if (!window) {
        continue;
      }
      const std::array<Scalar, 3> expected =
          convention == WindowConvention::symmetric
              ? std::array<Scalar, 3>{a - b + c, a + b + c, a - b + c}
              : std::array<Scalar, 3>{a - b + c, a + b / 2.0 - c / 2.0,
                                      a + b / 2.0 - c / 2.0};
      for (std::size_t j = 0; j < expected.size(); ++j) {
        VSS_CHECK(std::abs(window.value().at(j) - expected.at(j)) < 1e-14);
      }
    }
  }
  const auto invalidKind = vss::math::signal::windowCoefficients(
      3U, invalidEnumValue<WindowKind>(), WindowConvention::symmetric, ample);
  VSS_CHECK(!invalidKind.hasValue());
  VSS_CHECK(invalidKind.status().code() == ErrorCode::InvalidDomain);
  const auto invalidConvention = vss::math::signal::windowCoefficients(
      3U, WindowKind::hann, invalidEnumValue<WindowConvention>(), ample);
  VSS_CHECK(!invalidConvention.hasValue());
  VSS_CHECK(invalidConvention.status().code() == ErrorCode::InvalidDomain);
  const auto noWindow = vss::math::signal::windowCoefficients(
      0U, WindowKind::hann, WindowConvention::symmetric, ample);
  VSS_CHECK(!noWindow.hasValue());
  VSS_CHECK(noWindow.status().code() == ErrorCode::InvalidExtent);
  const auto limitedWindow = vss::math::signal::windowCoefficients(
      4U, WindowKind::hann, WindowConvention::symmetric,
      Limits{.elements = 100U, .bytes = 1U, .evaluations = 0U});
  VSS_CHECK(!limitedWindow.hasValue());
  VSS_CHECK(limitedWindow.status().code() == ErrorCode::ResourceLimit);
  const auto periodicBlackman = vss::math::signal::windowCoefficients(
      3U, WindowKind::blackman, WindowConvention::periodic, ample);
  VSS_CHECK(periodicBlackman.hasValue());
  if (periodicBlackman.hasValue()) {
    const Scalar expected =
        (0.42 - (0.5 * std::cos(2.0 * std::numbers::pi_v<Scalar> / 3.0))) +
        (0.08 * std::cos(4.0 * std::numbers::pi_v<Scalar> / 3.0));
    VSS_CHECK(std::abs(periodicBlackman.value().at(1U) - expected) < 1e-14);
  }

  const auto periodic = vss::math::signal::windowCoefficients(
      3U, WindowKind::hann, WindowConvention::periodic, ample);
  VSS_CHECK(periodic.hasValue());
  if (periodic.hasValue()) {
    VSS_CHECK(periodic.value().size() == 3U);
    VSS_CHECK(std::abs(periodic.value().at(0U)) <= 1.0e-14);
    VSS_CHECK(std::abs(periodic.value().at(1U) - 0.75) <= 1.0e-14);
    VSS_CHECK(std::abs(periodic.value().at(2U) - 0.75) <= 1.0e-14);
  }
}

void checkWindowedFirDesign() {
  const std::array<Scalar, 3> flat{1.0, 1.0, 1.0};
  const Vector window{std::span<const Scalar>{flat}};
  const auto low = vss::math::signal::designWindowedFIR(
      3U, BandSpec{.kind = BandKind::low, .low = 0.25, .high = std::nullopt},
      window.view(), ample);
  VSS_CHECK(low.hasValue());
  if (low.hasValue()) {
    const auto values = low.value().view();
    VSS_CHECK(values.size() == 3U);
    VSS_CHECK(values.at(0U) == values.at(2U));
    VSS_CHECK(std::abs(values.at(0U) -
                       (2.0 / (4.0 + std::numbers::pi_v<Scalar>))) < 1e-12);
    VSS_CHECK(std::abs(values.at(1U) - (std::numbers::pi_v<Scalar> /
                                        (4.0 + std::numbers::pi_v<Scalar>))) <
              1e-12);
    VSS_CHECK(std::abs(values.at(0U) + values.at(1U) + values.at(2U) - 1.0) <
              1e-12);
  }

  const auto high = vss::math::signal::designWindowedFIR(
      3U, BandSpec{.kind = BandKind::high, .low = 0.25, .high = std::nullopt},
      window.view(), ample);
  VSS_CHECK(high.hasValue());
  if (high.hasValue()) {
    const auto values = high.value().view();
    VSS_CHECK(values.at(0U) == values.at(2U));
    VSS_CHECK(std::abs(values.at(1U) - values.at(0U) - values.at(2U) - 1.0) <
              1e-12);
  }

  const auto pass = vss::math::signal::designWindowedFIR(
      3U, BandSpec{.kind = BandKind::pass, .low = 0.125, .high = 0.375},
      window.view(), ample);
  VSS_CHECK(pass.hasValue());
  if (pass.hasValue()) {
    const auto values = pass.value().view();
    VSS_CHECK(std::abs(values.at(0U)) < 1e-12);
    VSS_CHECK(std::abs(values.at(1U) - 1.0) < 1e-12);
    VSS_CHECK(std::abs(values.at(2U)) < 1e-12);
    const Scalar gain =
        values.at(1U) + ((2.0 * values.at(0U)) *
                         std::cos(2.0 * std::numbers::pi_v<Scalar> * 0.25));
    VSS_CHECK(std::abs(gain - 1.0) < 1e-12);
  }

  const auto even = vss::math::signal::designWindowedFIR(
      2U, BandSpec{.kind = BandKind::low, .low = 0.25, .high = std::nullopt},
      window.view(), ample);
  VSS_CHECK(!even.hasValue());
  VSS_CHECK(even.status().code() == ErrorCode::InvalidExtent);
  const auto zeroWindow = Vector(3U);
  const auto zero = vss::math::signal::designWindowedFIR(
      3U, BandSpec{.kind = BandKind::low, .low = 0.25, .high = std::nullopt},
      zeroWindow.view(), ample);
  VSS_CHECK(!zero.hasValue());
  VSS_CHECK(zero.status().code() == ErrorCode::InvalidDomain);

  const auto wrongExtent = vss::math::signal::designWindowedFIR(
      5U, BandSpec{.kind = BandKind::low, .low = 0.25, .high = std::nullopt},
      window.view(), ample);
  VSS_CHECK(!wrongExtent.hasValue());
  VSS_CHECK(wrongExtent.status().code() == ErrorCode::DimensionMismatch);
  const auto invalidBand = vss::math::signal::designWindowedFIR(
      3U, BandSpec{.kind = BandKind::pass, .low = 0.375, .high = 0.125},
      window.view(), ample);
  VSS_CHECK(!invalidBand.hasValue());
  VSS_CHECK(invalidBand.status().code() == ErrorCode::InvalidDomain);
  const auto nonfiniteCutoff = vss::math::signal::designWindowedFIR(
      3U,
      BandSpec{.kind = BandKind::low,
               .low = std::numeric_limits<Scalar>::quiet_NaN(),
               .high = std::nullopt},
      window.view(), ample);
  VSS_CHECK(!nonfiniteCutoff.hasValue());
  VSS_CHECK(nonfiniteCutoff.status().code() == ErrorCode::NonFiniteInput);
  const std::array<Scalar, 3> asymmetricValues{1.0, 0.5, 0.9};
  const Vector asymmetric{std::span<const Scalar>{asymmetricValues}};
  const auto asymmetricResult = vss::math::signal::designWindowedFIR(
      3U, BandSpec{.kind = BandKind::low, .low = 0.25, .high = std::nullopt},
      asymmetric.view(), ample);
  VSS_CHECK(!asymmetricResult.hasValue());
  VSS_CHECK(asymmetricResult.status().code() == ErrorCode::InvalidDomain);
  const std::array<Scalar, 3> nearSymmetricValues{1.0, 0.5, 1.0 + 1.0e-11};
  const Vector nearSymmetric{std::span<const Scalar>{nearSymmetricValues}};
  const auto averaged = vss::math::signal::designWindowedFIR(
      3U, BandSpec{.kind = BandKind::low, .low = 0.25, .high = std::nullopt},
      nearSymmetric.view(), ample);
  VSS_CHECK(averaged.hasValue());
  if (averaged.hasValue()) {
    VSS_CHECK(averaged.value().at(0U) == averaged.value().at(2U));
  }
  const std::array<Scalar, 3> nonfiniteValues{
      1.0, std::numeric_limits<Scalar>::infinity(), 1.0};
  const Vector nonfiniteWindow{std::span<const Scalar>{nonfiniteValues}};
  const auto nonfinite = vss::math::signal::designWindowedFIR(
      3U, BandSpec{.kind = BandKind::low, .low = 0.25, .high = std::nullopt},
      nonfiniteWindow.view(), ample);
  VSS_CHECK(!nonfinite.hasValue());
  VSS_CHECK(nonfinite.status().code() == ErrorCode::NonFiniteInput);
  const auto denied = vss::math::signal::designWindowedFIR(
      3U, BandSpec{.kind = BandKind::low, .low = 0.25, .high = std::nullopt},
      window.view(), Limits{.elements = 2U, .bytes = 1024U, .evaluations = 0U});
  VSS_CHECK(!denied.hasValue());
  VSS_CHECK(denied.status().code() == ErrorCode::ResourceLimit);
}

void checkTransferEstimate() {
  const std::array<Scalar, 2> frequencies{0.0, 0.25};
  const std::array<Scalar, 2> inputPower{4.0, 2.0};
  const std::array<Scalar, 2> outputPower{1.0, 8.0};
  const std::array<Complex, 2> cross{Complex{2.0, 0.0}, Complex{0.0, -4.0}};
  CrossSpectrum spectrum{};
  spectrum.frequencies = Vector{std::span<const Scalar>{frequencies}};
  spectrum.xx = Vector{std::span<const Scalar>{inputPower}};
  spectrum.yy = Vector{std::span<const Scalar>{outputPower}};
  spectrum.cross =
      Array<Complex>::copy(std::span<const Complex>{cross}, ample).value();
  const auto result = vss::math::signal::estimateTransfer(spectrum, ample);
  VSS_CHECK(result.hasValue());
  if (result.hasValue()) {
    const auto omega = result.value().angular_frequency.view();
    const auto response = result.value().response.view();
    VSS_CHECK(omega.size() == 2U && response.size() == 2U);
    VSS_CHECK(omega.at(0U) == 0.0);
    VSS_CHECK(std::abs(omega.at(1U) - (std::numbers::pi_v<Scalar> / 2.0)) <
              1e-12);
    VSS_CHECK(response[0].real() == 0.5 && response[0].imag() == 0.0);
    VSS_CHECK(response[1].real() == 0.0 && response[1].imag() == -2.0);
  }

  spectrum.xx =
      Vector(std::span<const Scalar>{std::array<Scalar, 2>{4.0, 0.0}});
  const auto zeroPower = vss::math::signal::estimateTransfer(spectrum, ample);
  VSS_CHECK(!zeroPower.hasValue());
  VSS_CHECK(zeroPower.status().code() == ErrorCode::InvalidDomain);

  const std::array<Scalar, 1> tiny{std::numeric_limits<Scalar>::denorm_min()};
  const std::array<Complex, 1> tinyCross{Complex{tiny[0], 0.0}};
  CrossSpectrum subnormal{};
  subnormal.frequencies = Vector(std::span<const Scalar>{tiny});
  subnormal.xx = Vector(std::span<const Scalar>{tiny});
  subnormal.yy = Vector(std::span<const Scalar>{tiny});
  subnormal.cross =
      Array<Complex>::copy(std::span<const Complex>{tinyCross}, ample).value();
  const auto tinyResult = vss::math::signal::estimateTransfer(subnormal, ample);
  VSS_CHECK(tinyResult.hasValue());
  if (tinyResult.hasValue()) {
    VSS_CHECK(tinyResult.value().response.view()[0].real() == 1.0);
    VSS_CHECK(tinyResult.value().response.view()[0].imag() == 0.0);
    VSS_CHECK(tinyResult.value().angular_frequency.view().at(0U) ==
              2.0 * std::numbers::pi_v<Scalar> * tiny[0]);
  }
  subnormal.xx = Vector(std::span<const Scalar>{tiny});
  const std::array<Complex, 1> ratioCross{Complex{1.0, 0.0}};
  subnormal.cross =
      Array<Complex>::copy(std::span<const Complex>{ratioCross}, ample).value();
  const auto ratioOverflow =
      vss::math::signal::estimateTransfer(subnormal, ample);
  VSS_CHECK(!ratioOverflow &&
            ratioOverflow.status().code() == ErrorCode::NonFiniteResult);
  const std::array<Scalar, 1> infinity{std::numeric_limits<Scalar>::infinity()};
  subnormal.xx = Vector(std::span<const Scalar>{infinity});
  const auto infiniteInput =
      vss::math::signal::estimateTransfer(subnormal, ample);
  VSS_CHECK(!infiniteInput &&
            infiniteInput.status().code() == ErrorCode::NonFiniteInput);
  const std::array<Scalar, 2> negativeOutputPower{1.0, -1.0};
  spectrum.yy = Vector{std::span<const Scalar>{negativeOutputPower}};
  const auto negative = vss::math::signal::estimateTransfer(spectrum, ample);
  VSS_CHECK(!negative.hasValue());
  VSS_CHECK(negative.status().code() == ErrorCode::InvalidDomain);

  const std::array<Scalar, 2> negativeInputPower{4.0, -1.0};
  spectrum.xx = Vector{std::span<const Scalar>{negativeInputPower}};
  spectrum.yy = Vector{std::span<const Scalar>{outputPower}};
  const auto negativeInput =
      vss::math::signal::estimateTransfer(spectrum, ample);
  VSS_CHECK(!negativeInput.hasValue());
  VSS_CHECK(negativeInput.status().code() == ErrorCode::InvalidDomain);

  spectrum.xx = Vector{std::span<const Scalar>{inputPower}};
  const std::array<Complex, 2> nonfiniteCross{
      Complex{2.0, 0.0},
      Complex{std::numeric_limits<Scalar>::quiet_NaN(), 0.0}};
  spectrum.cross =
      Array<Complex>::copy(std::span<const Complex>{nonfiniteCross}, ample)
          .value();
  const auto nonfinite = vss::math::signal::estimateTransfer(spectrum, ample);
  VSS_CHECK(!nonfinite.hasValue());
  VSS_CHECK(nonfinite.status().code() == ErrorCode::NonFiniteInput);

  spectrum.cross =
      Array<Complex>::copy(std::span<const Complex>{cross}, ample).value();
  spectrum.yy = Vector{std::span<const Scalar>{outputPower}};
  const std::array<Scalar, 2> duplicateFrequencies{0.25, 0.25};
  spectrum.frequencies = Vector{std::span<const Scalar>{duplicateFrequencies}};
  const auto unordered = vss::math::signal::estimateTransfer(spectrum, ample);
  VSS_CHECK(!unordered.hasValue());
  VSS_CHECK(unordered.status().code() == ErrorCode::InvalidDomain);

  const CrossSpectrum empty{};
  const auto emptyResult = vss::math::signal::estimateTransfer(empty, ample);
  VSS_CHECK(emptyResult.hasValue());
  if (emptyResult.hasValue()) {
    VSS_CHECK(emptyResult.value().angular_frequency.empty());
    VSS_CHECK(emptyResult.value().response.view().empty());
  }

  spectrum.frequencies = Vector{std::span<const Scalar>{frequencies}};
  spectrum.xx = Vector{std::span<const Scalar>{inputPower}};
  spectrum.yy = Vector(1U);
  const auto mismatch = vss::math::signal::estimateTransfer(spectrum, ample);
  VSS_CHECK(!mismatch.hasValue());
  VSS_CHECK(mismatch.status().code() == ErrorCode::DimensionMismatch);

  const std::array<Scalar, 1> hugeFrequency{std::numeric_limits<Scalar>::max()};
  const std::array<Scalar, 1> unitPower{1.0};
  const std::array<Complex, 1> unitCross{Complex{1.0, 0.0}};
  CrossSpectrum overflow{};
  overflow.frequencies = Vector{std::span<const Scalar>{hugeFrequency}};
  overflow.xx = Vector{std::span<const Scalar>{unitPower}};
  overflow.yy = Vector{std::span<const Scalar>{unitPower}};
  overflow.cross =
      Array<Complex>::copy(std::span<const Complex>{unitCross}, ample).value();
  const auto angularOverflow =
      vss::math::signal::estimateTransfer(overflow, ample);
  VSS_CHECK(!angularOverflow.hasValue());
  VSS_CHECK(angularOverflow.status().code() == ErrorCode::NonFiniteResult);

  spectrum.yy = Vector{std::span<const Scalar>{outputPower}};
  const auto denied = vss::math::signal::estimateTransfer(
      spectrum, Limits{.elements = 100U, .bytes = 1U, .evaluations = 0U});
  VSS_CHECK(!denied.hasValue());
  VSS_CHECK(denied.status().code() == ErrorCode::ResourceLimit);
}
} // namespace

int main() { // NOLINT(bugprone-exception-escape): test failures use exit
  checkWindowConventions();
  checkWindowedFirDesign();
  checkTransferEstimate();
}
