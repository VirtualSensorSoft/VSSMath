#include "Test.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <limits>
#include <numbers>
#include <span>
#include <vector>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/signal/Fourier.hpp>

namespace {

using vss::math::ErrorCode;
using vss::math::Limits;
using vss::math::Scalar;
using vss::math::signal::Complex;
using vss::math::signal::fft;
using vss::math::signal::ifft;
using vss::math::signal::irfft;
using vss::math::signal::rfft;

constexpr Scalar pi = std::numbers::pi_v<Scalar>;

Limits generousLimits() {
  return {.elements = 1'000'000U,
          .bytes = std::size_t{64U} * 1024U * 1024U,
          .evaluations = std::numeric_limits<std::uint64_t>::max()};
}

void checkNear(Complex actual, Complex expected, Scalar tolerance = 1.0e-12) {
  if (std::abs(actual - expected) > tolerance) {
    std::cerr << "complex mismatch: actual=" << actual
              << " expected=" << expected << " tolerance=" << tolerance << '\n';
  }
  VSS_CHECK(std::abs(actual - expected) <= tolerance);
}

std::vector<Complex> directDft(std::span<const Complex> input, bool inverse) {
  std::vector<Complex> output(input.size());
  const Scalar sign = inverse ? 1.0 : -1.0;
  for (std::size_t k = 0; k < input.size(); ++k) {
    Complex sum{};
    for (std::size_t j = 0; j < input.size(); ++j) {
      const Scalar phase = sign * 2.0 * pi * static_cast<Scalar>(j) *
                           static_cast<Scalar>(k) /
                           static_cast<Scalar>(input.size());
      sum += input[j] * Complex{std::cos(phase), std::sin(phase)};
    }
    output[k] = inverse ? sum / static_cast<Scalar>(input.size()) : sum;
  }
  return output;
}

void complexTransformsMatchDirectDftAndParseval() {
  for (const std::size_t n : {1U, 3U, 4U, 7U, 8U}) {
    std::vector<Complex> input(n);
    for (std::size_t i = 0; i < n; ++i) {
      input[i] = {static_cast<Scalar>(i + 1U) / 3.0,
                  static_cast<Scalar>(static_cast<int>(i % 3U) - 1) / 5.0};
    }
    const auto expected = directDft(input, false);
    const auto transformed = fft(input, generousLimits());
    VSS_CHECK(transformed.hasValue());
    if (!transformed) {
      continue;
    }
    Scalar inputEnergy = 0.0;
    Scalar outputEnergy = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
      checkNear(transformed.value().view()[k], expected[k]);
      inputEnergy += std::norm(input[k]);
      outputEnergy += std::norm(transformed.value().view()[k]);
    }
    VSS_CHECK(std::abs(outputEnergy / static_cast<Scalar>(n) - inputEnergy) <
              1.0e-11);
    const auto restored = ifft(transformed.value().view(), generousLimits());
    VSS_CHECK(restored.hasValue());
    if (restored) {
      for (std::size_t i = 0; i < n; ++i) {
        checkNear(restored.value().view()[i], input[i]);
      }
    }
  }
}

void realTransformsPreserveOddAndEvenPackedConventions() {
  const std::array<Scalar, 3> odd{{1.0, 2.0, 3.0}};
  const auto packedOdd = rfft(odd, generousLimits());
  VSS_CHECK(packedOdd.hasValue());
  if (packedOdd) {
    VSS_CHECK(packedOdd.value().view().size() == 2U);
    checkNear(packedOdd.value().view()[0U], {6.0, 0.0});
    checkNear(packedOdd.value().view()[1U],
              {-1.5, std::numbers::sqrt3_v<Scalar> / 2.0});
    const auto restored = irfft(packedOdd.value().view(), 3U, generousLimits());
    VSS_CHECK(restored.hasValue());
    if (restored) {
      for (std::size_t i = 0; i < odd.size(); ++i) {
        VSS_CHECK(std::abs(restored.value().at(i) - odd.at(i)) < 1.0e-12);
      }
    }
  }

  const std::array<Scalar, 4> even{{1.0, -1.0, 1.0, -1.0}};
  const auto packedEven = rfft(even, generousLimits());
  VSS_CHECK(packedEven.hasValue());
  if (packedEven) {
    VSS_CHECK(packedEven.value().view().size() == 3U);
    checkNear(packedEven.value().view()[0U], {});
    checkNear(packedEven.value().view()[1U], {});
    checkNear(packedEven.value().view()[2U], {4.0, 0.0});
    const auto restored =
        irfft(packedEven.value().view(), 4U, generousLimits());
    VSS_CHECK(restored.hasValue());
    if (restored) {
      for (std::size_t i = 0U; i < even.size(); ++i) {
        VSS_CHECK(std::abs(restored.value().at(i) - even.at(i)) < 1.0e-12);
      }
    }
  }

  const Scalar endpointTolerance =
      64.0 * std::numeric_limits<Scalar>::epsilon();
  const std::array<Complex, 3U> endpointsAtTolerance{
      Complex{1.0, endpointTolerance}, Complex{},
      Complex{1.0, -endpointTolerance}};
  const auto acceptedEndpoints =
      irfft(endpointsAtTolerance, 4U, generousLimits());
  VSS_CHECK(acceptedEndpoints.hasValue());
  const std::array<Complex, 3U> endpointBeyondTolerance{
      Complex{1.0, std::nextafter(endpointTolerance,
                                  std::numeric_limits<Scalar>::infinity())},
      Complex{}, Complex{1.0, 0.0}};
  const auto rejectedEndpoint =
      irfft(endpointBeyondTolerance, 4U, generousLimits());
  VSS_CHECK(!rejectedEndpoint.hasValue());
  VSS_CHECK(rejectedEndpoint.status().code() == ErrorCode::InvalidDomain);
}

void malformedAndOverBudgetInputsFailBeforePublishingResults() {
  const std::span<const Complex> empty;
  const auto emptyForward = fft(empty, generousLimits());
  VSS_CHECK(!emptyForward.hasValue());
  VSS_CHECK(emptyForward.status().code() == ErrorCode::InsufficientSamples);

  const std::array<Complex, 2> nonfinite{
      {{std::numeric_limits<Scalar>::infinity(), 0.0}, {1.0, 0.0}}};
  const auto invalid = fft(nonfinite, generousLimits());
  VSS_CHECK(!invalid.hasValue());
  VSS_CHECK(invalid.status().code() == ErrorCode::NonFiniteInput);

  const std::array<Complex, 2> overflow{
      {{std::numeric_limits<Scalar>::max(), 0.0},
       {std::numeric_limits<Scalar>::max(), 0.0}}};
  const auto unrepresentable = fft(overflow, generousLimits());
  VSS_CHECK(!unrepresentable.hasValue());
  VSS_CHECK(unrepresentable.status().code() == ErrorCode::NonFiniteResult);
  const std::array<Scalar, 2U> realOverflow{std::numeric_limits<Scalar>::max(),
                                            std::numeric_limits<Scalar>::max()};
  const auto unrepresentableReal = rfft(realOverflow, generousLimits());
  VSS_CHECK(!unrepresentableReal.hasValue());
  VSS_CHECK(unrepresentableReal.status().code() == ErrorCode::NonFiniteResult);

  const std::array<Complex, 1> shortBins{{{1.0, 0.1}}};
  const auto wrongSize = irfft(shortBins, 4U, generousLimits());
  VSS_CHECK(!wrongSize.hasValue());
  VSS_CHECK(wrongSize.status().code() == ErrorCode::DimensionMismatch);

  const std::array<Complex, 3> badEndpoints{{{1.0, 0.1}, {}, {2.0, 0.1}}};
  const auto badDc = irfft(badEndpoints, 4U, generousLimits());
  VSS_CHECK(!badDc.hasValue());
  VSS_CHECK(badDc.status().code() == ErrorCode::InvalidDomain);
  const std::array<Complex, 3> badNyquist{{{1.0, 0.0}, {}, {2.0, 0.1}}};
  const auto invalidNyquist = irfft(badNyquist, 4U, generousLimits());
  VSS_CHECK(!invalidNyquist.hasValue());
  VSS_CHECK(invalidNyquist.status().code() == ErrorCode::InvalidDomain);

  const std::array<Complex, 2> two{{{1.0, 0.0}, {1.0, 0.0}}};
  const auto byteCap = fft(
      two,
      {.elements = 8U, .bytes = 2U * sizeof(Complex) - 1U, .evaluations = 0U});
  VSS_CHECK(!byteCap.hasValue());
  VSS_CHECK(byteCap.status().code() == ErrorCode::ResourceLimit);
}

void bluesteinHandlesLongPrimeLengthAndHonorsPaddedExtentLimit() {
  constexpr std::size_t padded = 262'144U;
  const std::array<Complex, 10> highPrecisionReference{{
      {0.0, 3.0},
      {2.88287752352646604796e-4, 3.00220485364885311259},
      {-1.09855418262915649116, -1.69201077012314927166e-1},
      {2.0, -7.0},
      {-2.86954943523064469970e-4, 2.99779465918653861368},
      {0.0, 3.0},
      {2.88283343331071475524e-4, 3.00220482000969099908},
      {-1.09903225313651936024, -1.68529298196043233431e-1},
      {2.00014364190227278501, -6.99889740725721680389},
      {-2.86950575174654438718e-4, 2.99779469284056747039},
  }};
  for (const std::size_t n : {65'536U, 65'537U}) {
    constexpr std::size_t origin = 3U;
    const Scalar stages = n == 65'536U ? 16.0 : 18.0;
    const Scalar impulseBound =
        128.0 * std::numeric_limits<Scalar>::epsilon() * (1.0 + stages);
    std::vector<Complex> impulse(n);
    impulse[origin] = {1.0, 0.0};
    const auto transformed = fft(impulse, generousLimits());
    VSS_CHECK(transformed.hasValue());
    if (!transformed) {
      continue;
    }
    for (std::size_t k = 0; k < n; ++k) {
      const Scalar phase = -2.0 * pi * static_cast<Scalar>(origin) *
                           static_cast<Scalar>(k) / static_cast<Scalar>(n);
      checkNear(transformed.value().view()[k],
                {std::cos(phase), std::sin(phase)}, impulseBound);
    }

    std::vector<Complex> mixed(n);
    mixed[0U] = {1.0, -2.0};
    mixed[7U] = {-3.0, 1.0};
    mixed[n - 1U] = {2.0, 4.0};
    const auto mixedTransform = fft(mixed, generousLimits());
    VSS_CHECK(mixedTransform.hasValue());
    if (mixedTransform) {
      const std::array<std::size_t, 5> bins{0U, 1U, n / 3U, n / 2U, n - 1U};
      const Scalar envelope =
          impulseBound * (std::sqrt(5.0) + std::sqrt(10.0) + std::sqrt(20.0));
      const std::size_t offset = n == 65'536U ? 0U : 5U;
      for (std::size_t i = 0U; i < bins.size(); ++i) {
        const auto actual = std::next(mixedTransform.value().view().begin(),
                                      static_cast<std::ptrdiff_t>(bins.at(i)));
        const Complex& reference = highPrecisionReference.at(offset + i);
        checkNear(*actual, reference, envelope);
      }
    }

    std::vector<Complex> frequencyImpulse(n);
    frequencyImpulse[origin] = {1.0, 0.0};
    const auto inverse = ifft(frequencyImpulse, generousLimits());
    VSS_CHECK(inverse.hasValue());
    if (inverse) {
      for (std::size_t j = 0; j < n; ++j) {
        const Scalar phase = 2.0 * pi * static_cast<Scalar>(origin) *
                             static_cast<Scalar>(j) / static_cast<Scalar>(n);
        checkNear(inverse.value().view()[j],
                  {std::cos(phase) / static_cast<Scalar>(n),
                   std::sin(phase) / static_cast<Scalar>(n)},
                  impulseBound / static_cast<Scalar>(n));
      }
    }

    if (n == 65'537U) {
      const auto denied = fft(
          impulse, {.elements = padded - 1U,
                    .bytes = 64'000'000U,
                    .evaluations = std::numeric_limits<std::uint64_t>::max()});
      VSS_CHECK(!denied.hasValue());
      VSS_CHECK(denied.status().code() == ErrorCode::ResourceLimit);
      const auto byteDenied = fft(
          impulse, {.elements = padded,
                    .bytes = n * sizeof(Complex) - 1U,
                    .evaluations = std::numeric_limits<std::uint64_t>::max()});
      VSS_CHECK(!byteDenied.hasValue());
      VSS_CHECK(byteDenied.status().code() == ErrorCode::ResourceLimit);

      const std::size_t peakComplex =
          2U * padded > padded + n ? 2U * padded : padded + n;
      const std::size_t peakBytes = peakComplex * sizeof(Complex);
      const auto peakBudgetAccepted = fft(
          impulse, {.elements = padded,
                    .bytes = peakBytes,
                    .evaluations = std::numeric_limits<std::uint64_t>::max()});
      VSS_CHECK(peakBudgetAccepted.hasValue());
      const auto oneByteBelowPeak = fft(
          impulse, {.elements = padded,
                    .bytes = peakBytes - 1U,
                    .evaluations = std::numeric_limits<std::uint64_t>::max()});
      VSS_CHECK(!oneByteBelowPeak.hasValue());
      VSS_CHECK(oneByteBelowPeak.status().code() == ErrorCode::ResourceLimit);
    }
  }
}

} // namespace

int main() {
  complexTransformsMatchDirectDftAndParseval();
  realTransformsPreserveOddAndEvenPackedConventions();
  malformedAndOverBudgetInputsFailBeforePublishingResults();
  bluesteinHandlesLongPrimeLengthAndHonorsPaddedExtentLimit();
}
