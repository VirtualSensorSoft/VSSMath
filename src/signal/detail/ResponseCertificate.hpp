#ifndef VSS_MATH_SIGNAL_DETAIL_RESPONSE_CERTIFICATE_HPP
#define VSS_MATH_SIGNAL_DETAIL_RESPONSE_CERTIFICATE_HPP

#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>

namespace vss::math::signal::detail {

/// Certifies the exact symmetric FIR response over the requested bands.
[[nodiscard]] Status certifyResponse(ConstVectorView taps, Index up,
                                     Scalar passbandEnd, Scalar stopbandStart,
                                     Scalar maxRipple, Scalar maxStopbandGain,
                                     bool checkStop, Limits certificateLimits,
                                     std::size_t refinementLimit = 16384U);

} // namespace vss::math::signal::detail

#endif
