#ifndef VSS_MATH_SIGNAL_DETAIL_STATE_CERTIFICATE_HPP
#define VSS_MATH_SIGNAL_DETAIL_STATE_CERTIFICATE_HPP

#include <optional>
#include <vss/math/Limits.hpp>
#include <vss/math/MatrixView.hpp>
#include <vss/math/Result.hpp>

namespace vss::math::signal::detail {

/// @brief Verifies a candidate inverse and bounds the inverse infinity norm.
/// @details Forms an outward-rounded enclosure of I - matrix*candidateInverse.
///          If its induced infinity norm is strictly below one, the returned
///          scalar bounds the exact inverse norm by the Neumann lemma. Failure
///          does not imply singularity. Both views are borrowed for this call.
[[nodiscard]] Result<Scalar>
verifiedInverseInfinityNorm(ConstMatrixView matrix,
                            ConstMatrixView candidateInverse, Limits limits);

/// @brief Classifies an exact real block-upper-triangular matrix with 1x1/2x2
///        diagonal blocks using outward enclosures of the strict Schur test.
/// @return Engaged only when this structure proves stable or unstable; an
///         empty result means the structure or strict sign could not decide.
[[nodiscard]] std::optional<bool>
classifyBlockUpperTriangularStability(ConstMatrixView matrix);

} // namespace vss::math::signal::detail

#endif
