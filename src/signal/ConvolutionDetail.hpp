#ifndef VSS_MATH_SIGNAL_CONVOLUTION_DETAIL_HPP
#define VSS_MATH_SIGNAL_CONVOLUTION_DETAIL_HPP

#include "vss/math/signal/Filtering.hpp"

namespace vss::math::signal::detail {

/// @brief Actual backend selected by the C053 implementation.
enum class ConvolutionBackend : std::uint8_t { direct, fft };

/// @brief Shared implementation entry used by the public API and tests.
/// @param reverseSecond Reverse the second operand for correlation.
/// @param includeLagMetadata Include lag/count bytes in resource preflight.
/// @param backend Optional private instrumentation output.
[[nodiscard]] Result<Vector> convolveImpl(ConstVectorView x, ConstVectorView h,
                                          ConvolutionMode mode, Limits limits,
                                          bool reverseSecond,
                                          bool includeLagMetadata,
                                          ConvolutionBackend* backend);

} // namespace vss::math::signal::detail

#endif // VSS_MATH_SIGNAL_CONVOLUTION_DETAIL_HPP
