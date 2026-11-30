#include "Test.hpp"
#include "signal/ConvolutionDetail.hpp"
#include "vss/math/Core.hpp"
#include "vss/math/Error.hpp"
#include "vss/math/Limits.hpp"
#include "vss/math/Vector.hpp"
#include "vss/math/signal/Filtering.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace {
using namespace vss::math;
using namespace vss::math::signal;

constexpr Limits ample{.elements = 32'768U,
                       .bytes = std::size_t{4U} * 1024U * 1024U,
                       .evaluations = 0U};

void directConvolutionUsesSpecifiedCropsAndOrder() {
  const Vector x(std::array<Scalar, 2U>{1.0, 2.0});
  const Vector h(std::array<Scalar, 2U>{3.0, 4.0});

  const auto full = convolve(x.view(), h.view(), ConvolutionMode::full, ample);
  const auto same = convolve(x.view(), h.view(), ConvolutionMode::same, ample);
  const auto valid =
      convolve(x.view(), h.view(), ConvolutionMode::valid, ample);

  VSS_CHECK(full && full.value().size() == 3U);
  VSS_CHECK(full.value().at(0U) == 3.0);
  VSS_CHECK(full.value().at(1U) == 10.0);
  VSS_CHECK(full.value().at(2U) == 8.0);
  VSS_CHECK(same && same.value().size() == 2U);
  VSS_CHECK(same.value().at(0U) == 3.0);
  VSS_CHECK(same.value().at(1U) == 10.0);
  VSS_CHECK(valid && valid.value().size() == 1U);
  VSS_CHECK(valid.value().at(0U) == 10.0);
}

void correlationReversesSecondInputAndReturnsAlignedLagMetadata() {
  const Vector x(std::array<Scalar, 2U>{1.0, 2.0});
  const Vector y(std::array<Scalar, 2U>{3.0, 4.0});

  const auto result =
      correlate(x.view(), y.view(), ConvolutionMode::full, ample);

  VSS_CHECK(result && result.value().values().size() == 3U);
  VSS_CHECK(result.value().values().at(0U) == 4.0);
  VSS_CHECK(result.value().values().at(1U) == 11.0);
  VSS_CHECK(result.value().values().at(2U) == 6.0);
  const std::array<std::pair<std::int64_t, Index>, 3U> expected{
      {{-1, 1U}, {0, 2U}, {1, 1U}}};
  auto actualLag = result.value().lags().begin();
  auto actualCount = result.value().counts().begin();
  for (const auto& [expectedLag, expectedCount] : expected) {
    VSS_CHECK(*actualLag == expectedLag);
    VSS_CHECK(*actualCount == expectedCount);
    ++actualLag;
    ++actualCount;
  }

  const auto valid =
      correlate(x.view(), y.view(), ConvolutionMode::valid, ample);
  VSS_CHECK(valid && valid.value().lags().size() == 1U);
  VSS_CHECK(valid.value().lags()[0U] == 0);
  VSS_CHECK(valid.value().counts()[0U] == 2U);
  VSS_CHECK(valid.value().values().at(0U) == 11.0);
}

void oddKernelSameAndValidCropsKeepCorrelationMetadataAligned() {
  const Vector x(std::array<Scalar, 3U>{1.0, 2.0, 3.0});
  const Vector kernel(std::array<Scalar, 3U>{1.0, 2.0, 3.0});
  const auto same =
      convolve(x.view(), kernel.view(), ConvolutionMode::same, ample);
  VSS_CHECK(same && same.value().size() == 3U);
  VSS_CHECK(same.value().at(0U) == 4.0);
  VSS_CHECK(same.value().at(1U) == 10.0);
  VSS_CHECK(same.value().at(2U) == 12.0);

  const auto correlation =
      correlate(x.view(), kernel.view(), ConvolutionMode::same, ample);
  VSS_CHECK(correlation && correlation.value().values().size() == 3U);
  VSS_CHECK(correlation.value().values().at(0U) == 8.0);
  VSS_CHECK(correlation.value().values().at(1U) == 14.0);
  VSS_CHECK(correlation.value().values().at(2U) == 8.0);
  VSS_CHECK(correlation.value().lags()[0U] == -1);
  VSS_CHECK(correlation.value().lags()[1U] == 0);
  VSS_CHECK(correlation.value().lags()[2U] == 1);
  VSS_CHECK(correlation.value().counts()[0U] == 2U);
  VSS_CHECK(correlation.value().counts()[1U] == 3U);
  VSS_CHECK(correlation.value().counts()[2U] == 2U);

  const auto valid =
      correlate(x.view(), kernel.view(), ConvolutionMode::valid, ample);
  VSS_CHECK(valid && valid.value().values().size() == 1U);
  VSS_CHECK(valid.value().values().at(0U) == 14.0);
  VSS_CHECK(valid.value().lags()[0U] == 0);
  VSS_CHECK(valid.value().counts()[0U] == 3U);
}

void directPathPreservesSmallResolvedSignsAndSubnormals() {
  const Scalar justAboveOne = std::nextafter(1.0, 2.0);
  const Vector x(std::array<Scalar, 2U>{1.0, 1.0});
  const Vector h(std::array<Scalar, 2U>{-1.0, justAboveOne});
  const auto cancellation =
      convolve(x.view(), h.view(), ConvolutionMode::full, ample);
  VSS_CHECK(cancellation && cancellation.value().at(1U) > 0.0);
  VSS_CHECK(cancellation.value().at(1U) ==
            std::numeric_limits<Scalar>::epsilon());

  const Vector one(std::array<Scalar, 1U>{1.0});
  const Vector tiny(
      std::array<Scalar, 1U>{std::numeric_limits<Scalar>::denorm_min()});
  const auto subnormal =
      convolve(one.view(), tiny.view(), ConvolutionMode::full, ample);
  VSS_CHECK(subnormal && subnormal.value().at(0U) > 0.0);
  VSS_CHECK(subnormal.value().at(0U) ==
            std::numeric_limits<Scalar>::denorm_min());
}

void invalidInputsAndResourceRefusalReturnDocumentedErrors() {
  const Vector empty;
  const Vector one(std::array<Scalar, 1U>{1.0});
  VSS_CHECK(convolve(empty.view(), one.view(), ConvolutionMode::full, ample)
                .status()
                .code() == ErrorCode::InsufficientSamples);
  VSS_CHECK(correlate(one.view(), empty.view(), ConvolutionMode::full, ample)
                .status()
                .code() == ErrorCode::InsufficientSamples);

  const Vector nonfinite(
      std::array<Scalar, 2U>{1.0, std::numeric_limits<Scalar>::infinity()});
  VSS_CHECK(convolve(nonfinite.view(), one.view(), ConvolutionMode::full, ample)
                .status()
                .code() == ErrorCode::NonFiniteInput);
  VSS_CHECK(
      correlate(one.view(), nonfinite.view(), ConvolutionMode::full, ample)
          .status()
          .code() == ErrorCode::NonFiniteInput);

  const auto unknown = std::bit_cast<ConvolutionMode>(std::uint8_t{255U});
  VSS_CHECK(convolve(one.view(), one.view(), unknown, ample).status().code() ==
            ErrorCode::InvalidDomain);
  const Vector shorter(std::array<Scalar, 1U>{1.0});
  const Vector longer(std::array<Scalar, 2U>{1.0, 2.0});
  VSS_CHECK(
      convolve(shorter.view(), longer.view(), ConvolutionMode::valid, ample)
          .status()
          .code() == ErrorCode::InvalidDomain);

  constexpr Limits tooSmall{
      .elements = 2U, .bytes = 2U * sizeof(Scalar), .evaluations = 0U};
  VSS_CHECK(
      convolve(longer.view(), longer.view(), ConvolutionMode::full, tooSmall)
          .status()
          .code() == ErrorCode::ResourceLimit);
}

void finiteRangeOverflowIsRejectedWithoutPartialOutput() {
  const Vector maximum(
      std::array<Scalar, 1U>{std::numeric_limits<Scalar>::max()});
  const Vector two(std::array<Scalar, 1U>{2.0});
  VSS_CHECK(convolve(maximum.view(), two.view(), ConvolutionMode::full, ample)
                .status()
                .code() == ErrorCode::NonFiniteResult);
  VSS_CHECK(correlate(maximum.view(), two.view(), ConvolutionMode::full, ample)
                .status()
                .code() == ErrorCode::NonFiniteResult);
}

void longConvolutionAndCorrelationUseCertifiedFftResults() {
  constexpr Extent length = 4096U;
  const Vector units(length, 1.0);
  const auto convolution =
      convolve(units.view(), units.view(), ConvolutionMode::full, ample);
  const auto correlation =
      correlate(units.view(), units.view(), ConvolutionMode::full, ample);
  VSS_CHECK(convolution && convolution.value().size() == 2U * length - 1U);
  VSS_CHECK(correlation &&
            correlation.value().values().size() == 2U * length - 1U);

  const Scalar envelope = 512.0 * std::numeric_limits<Scalar>::epsilon() *
                          15.0 * static_cast<Scalar>(length * length);
  for (Extent k = 0U; k < 2U * length - 1U; ++k) {
    const auto expected =
        static_cast<Scalar>(k < length ? k + 1U : 2U * length - 1U - k);
    VSS_CHECK(std::abs(convolution.value().at(k) - expected) <= envelope);
    VSS_CHECK(std::abs(correlation.value().values().at(k) - expected) <=
              envelope);
    VSS_CHECK(correlation.value().counts()[k] == static_cast<Index>(expected));
    VSS_CHECK(correlation.value().lags()[k] ==
              static_cast<std::int64_t>(k) -
                  static_cast<std::int64_t>(length - 1U));
  }
}

void backendInstrumentationConfirmsFftAndDirectBudgetFallback() {
  constexpr Extent length = 4096U;
  const Vector units(length, 1.0);
  detail::ConvolutionBackend backend = detail::ConvolutionBackend::direct;
  const auto fft =
      detail::convolveImpl(units.view(), units.view(), ConvolutionMode::full,
                           ample, false, false, &backend);
  VSS_CHECK(fft && backend == detail::ConvolutionBackend::fft);

  constexpr std::size_t outputSize = 2U * length - 1U;
  constexpr Limits outputBudget{.elements = outputSize,
                                .bytes = outputSize * sizeof(Scalar),
                                .evaluations = 0U};
  const auto direct =
      detail::convolveImpl(units.view(), units.view(), ConvolutionMode::full,
                           outputBudget, false, false, &backend);
  VSS_CHECK(direct && backend == detail::ConvolutionBackend::direct);
  for (Extent k = 0U; k < outputSize; ++k) {
    const auto expected =
        static_cast<Scalar>(k < length ? k + 1U : 2U * length - 1U - k);
    VSS_CHECK(direct.value().at(k) == expected);
    VSS_CHECK(std::abs(direct.value().at(k) - fft.value().at(k)) <=
              1.0e-10 + 1.0e-10 * std::abs(expected));
  }
}

} // namespace

int main() {
  directConvolutionUsesSpecifiedCropsAndOrder();
  correlationReversesSecondInputAndReturnsAlignedLagMetadata();
  oddKernelSameAndValidCropsKeepCorrelationMetadataAligned();
  directPathPreservesSmallResolvedSignsAndSubnormals();
  invalidInputsAndResourceRefusalReturnDocumentedErrors();
  finiteRangeOverflowIsRejectedWithoutPartialOutput();
  longConvolutionAndCorrelationUseCertifiedFftResults();
  backendInstrumentationConfirmsFftAndDirectBudgetFallback();
}
