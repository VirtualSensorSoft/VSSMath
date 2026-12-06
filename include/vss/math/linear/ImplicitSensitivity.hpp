#ifndef VSS_MATH_LINEAR_IMPLICIT_SENSITIVITY_HPP
#define VSS_MATH_LINEAR_IMPLICIT_SENSITIVITY_HPP

#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/MatrixView.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/linear/SolvePolicy.hpp>

namespace vss::math::linear {

/// @brief Computes the derivative of an identified implicit solution.
/// @details For a square state Jacobian K of shape k×k and a data Jacobian G
///          of shape k×m, computes the unique identified derivative D
///          satisfying K D = −G. Identification, rank cutoff and reciprocal
///          condition follow `policy`; a minimum-norm answer from deficient K
///          is rejected because it does not define a unique derivative. Each
///          right-hand-side residual is checked against
///          `policy.iteration.abs + policy.iteration.rel * ||G_j||₂`, matching
///          the library's factorized-solve residual convention. `stateJacobian`
///          and `dataJacobian` are borrowed only for this call. The result
///          owns its storage and no input view is retained. Zero data columns
///          return an owned k×0 matrix after K is validated and identified.
///          Storage is O(k²+km); dense work is O(k³+k²m).
/// @param stateJacobian Finite k×k derivative with respect to solved state.
/// @param dataJacobian Finite k×m derivative with respect to external data.
/// @param policy Rank cutoff, reciprocal condition floor, and residual policy.
/// @param limits Peak output and workspace limits for the complete solve.
/// @return The owned k×m derivative, or a failure without partial output.
///         Failures include dimension, finite-input, tolerance, rank,
///         conditioning, convergence, resource, and representability errors.
/// @throws std::bad_alloc if storage within `limits` cannot be allocated.
[[nodiscard]] Result<Matrix> implicitSensitivity(ConstMatrixView stateJacobian,
                                                 ConstMatrixView dataJacobian,
                                                 SolvePolicy policy,
                                                 Limits limits);

} // namespace vss::math::linear

#endif // VSS_MATH_LINEAR_IMPLICIT_SENSITIVITY_HPP
