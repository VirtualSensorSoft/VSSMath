#ifndef VSS_MATH_LINEAR_INVERSE_DIFFERENTIAL_HPP
#define VSS_MATH_LINEAR_INVERSE_DIFFERENTIAL_HPP

#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/MatrixView.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/linear/SolvePolicy.hpp>

namespace vss::math::linear {

/// @brief Inputs for the locally fixed-selection truncated inverse.
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)
struct FixedRankInverseRequest final {
  /// @brief Finite m by n response matrix.
  ConstMatrixView response;
  /// @brief Finite length-m observation vector.
  ConstVectorView observed;
  /// @brief Covariance of row-major response entries followed by observations.
  ConstMatrixView joint_covariance;
  /// @brief Nonnegative strict singular-value cutoff in response units.
  Scalar absolute_cutoff{};
  /// @brief Nonnegative spectral-norm bound on response perturbations.
  Scalar response_perturbation_radius{};
  /// @brief Decomposition iteration and covariance validation policy.
  SolvePolicy solve;
};
// NOLINTEND(cppcoreguidelines-pro-type-member-init)

/// @brief Value and first-order uncertainty with fixed singular-value
/// selection.
struct FixedRankInverseDifferential final {
  /// @brief Truncated inverse applied to observations.
  Vector value;
  /// @brief Derivative in row-major response and then observation coordinates.
  Matrix jacobian;
  /// @brief First-order covariance in output coordinates.
  Matrix covariance;
  /// @brief Number of retained singular directions.
  Index retained_rank{};
  /// @brief Positive lower bound on distance to cutoff after radius expansion.
  Scalar certified_cutoff_gap{};
};

/// @brief Differentiates the absolute-cutoff pseudoinverse applied to
/// observations.
/// @details Singular values strictly above the cutoff are retained. The
/// response
///          radius is a spectral-norm perturbation bound used to certify
///          selection. Jacobian columns follow row-major response entries, then
///          observations. Covariance is the local first-order J Sigma
///          J-transpose, including cross terms. Selection must be separated
///          from the cutoff throughout the specified radius. No partial result
///          is returned on failure.
/// @param input Borrowed response, observations, joint covariance and policies.
/// @param limits Peak output and workspace ceilings.
/// @return The differential or a domain, numerical, covariance or resource
/// error.
[[nodiscard]] Result<FixedRankInverseDifferential>
fixedRankInverseDifferential(const FixedRankInverseRequest& input,
                             Limits limits);

} // namespace vss::math::linear
#endif
