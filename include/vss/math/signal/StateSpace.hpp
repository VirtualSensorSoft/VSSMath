#ifndef VSS_MATH_SIGNAL_STATE_SPACE_HPP
#define VSS_MATH_SIGNAL_STATE_SPACE_HPP

#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/MatrixView.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/linear/SolvePolicy.hpp>

namespace vss::math::signal {

/// @brief An owned state mean and its covariance in the same coordinate order.
/// @details The covariance is finite, symmetric, and positive semidefinite for
///          values returned by this library. Construction is intentionally
///          passive; operation entry points validate caller-created values.
struct StateEstimate final {
  Vector state;      ///< State mean, with one entry per state coordinate.
  Matrix covariance; ///< State covariance, with shape state.size()².
};

/// @brief Owned innovation diagnostics for one observation update.
/// @details `whitened` contains the residual on the retained support of the
///          innovation covariance. `squared_mahalanobis` is its squared
///          Euclidean norm. The baseline C057 operation does not assume a
///          Gaussian likelihood, so `log_likelihood` is disengaged.
struct InnovationStats final {
  Vector residual;              ///< Original residual `z - H*x`.
  Matrix covariance;            ///< Innovation covariance `H*P*Hᵀ+R`.
  Vector whitened;              ///< Residual whitened on retained support.
  Scalar squared_mahalanobis{}; ///< Squared whitened residual norm.
  Index rank{}; ///< Retained numerical rank of innovation covariance.
  std::optional<Scalar> log_likelihood; ///< Empty unless a model declares one.
};

/// @brief Posterior estimate and diagnostics from an innovation update.
struct Innovation final {
  StateEstimate posterior;     ///< Updated state and Joseph-form covariance.
  InnovationStats diagnostics; ///< Innovation evidence used by the update.
};

/// @brief Predicts an affine state through a finite discrete transition.
/// @details For input estimate `(x,P)`, finite `F` of shape q×n, offset `b`
///          of length q, and independent centered process noise covariance
///          `Q` of shape q×q, returns mean `F*x+b` and covariance
///          `F*P*Fᵀ+Q`. `P` and `Q` are independently validated as positive
///          semidefinite under C014. Singular covariances and zero extents are
///          supported. Products use deterministic accumulation and reject
///          unrepresentable required results. Input objects are borrowed only
///          for the call; the result owns all storage. Complexity is
///          O((n+q)³) time and O(n²+nq+q²) bounded storage. No callbacks are
///          invoked.
/// @param prior Finite state mean and covariance with matching extents.
/// @param transition Finite q×n transition matrix.
/// @param offset Finite q-coordinate affine offset.
/// @param processCovariance Finite symmetric PSD q×q process covariance.
/// @param limits Simultaneous element and byte ceilings for output and scratch.
/// @return An owned prediction or a diagnostic error without partial output.
[[nodiscard]] Result<StateEstimate>
stateSpacePredict(const StateEstimate& prior, ConstMatrixView transition,
                  ConstVectorView offset, ConstMatrixView processCovariance,
                  Limits limits);

/// @brief Computes innovation diagnostics without updating the state estimate.
/// @details Forms `v=z-H*x` and `S=H*P*Hᵀ+R`, validates `P` and `R` as
///          positive semidefinite, and applies C016 support-aware whitening.
///          Strict rank policy rejects loss of covariance rank; permissive
///          policies admit only residuals within retained support. The original
///          residual and covariance are retained, and the squared Mahalanobis
///          value is the squared norm of the whitened residual. No Gaussian
///          likelihood is assumed, so `log_likelihood` is disengaged. Inputs
///          are borrowed for this call and all returned data own their storage.
///          Dense work is O((n+m)^3) time and O((n+m)^2) peak storage, subject
///          to `limits`; errors return no partial result.
/// @param observation Finite observation vector `z` of length m.
/// @param observationMatrix Finite observation model `H` with shape m×n.
/// @param prior Finite estimate with symmetric PSD covariance `P`.
/// @param observationCovariance Finite symmetric PSD covariance `R` of shape
///        m×m.
/// @param policy C016 numerical-rank, support, and condition policy.
/// @param limits Simultaneous element and byte ceilings for operation storage.
/// @return Original residual and covariance, whitened residual, squared score,
///         retained rank, and no likelihood assumption, or a diagnostic error.
[[nodiscard]] Result<InnovationStats> innovationStatistics(
    ConstVectorView observation, ConstMatrixView observationMatrix,
    const StateEstimate& prior, ConstMatrixView observationCovariance,
    SolvePolicy policy, Limits limits);

/// @brief Applies a finite linear observation and returns its posterior.
/// @details For prior `(x,P)`, observation `z`, model `H`, and independent
///          centered observation error covariance `R`, forms residual
///          `v=z-H*x` and innovation covariance `S=H*P*Hᵀ+R`. C016 validates
///          and whitens `v` on the retained support of `S`; an inconsistent
///          residual in discarded support fails with `InvalidDomain`. The
///          posterior uses `K=P*Hᵀ*S⁺`, state `x+K*v`, and Joseph covariance
///          `(I-KH)P(I-KH)ᵀ+K*R*Kᵀ`. Exact zero posterior directions are
///          retained when certified; no diagonal jitter is introduced. A
///          zero-length observation leaves the prior unchanged. The result
///          owns its values; all inputs are synchronous borrows. No Gaussian
///          likelihood is assumed and the returned optional likelihood is
///          disengaged. Dense work is O((n+m)³) time and O((n+m)²) peak
///          storage, subject to `limits`.
/// @param prior Finite state estimate with symmetric PSD covariance.
/// @param observation Finite observation vector `z` of length m.
/// @param observationMatrix Finite observation model `H` with shape m×n.
/// @param observationCovariance Finite symmetric PSD covariance `R` of shape
///        m×m.
/// @param policy C016 numerical-rank, support and condition policy.
/// @param limits Simultaneous element and byte ceilings for output and scratch.
/// @return The posterior plus original and whitened innovation diagnostics, or
///         a diagnostic failure without partial output.
[[nodiscard]] Result<Innovation>
innovationUpdate(const StateEstimate& prior, ConstVectorView observation,
                 ConstMatrixView observationMatrix,
                 ConstMatrixView observationCovariance, SolvePolicy policy,
                 Limits limits);

} // namespace vss::math::signal

#endif // VSS_MATH_SIGNAL_STATE_SPACE_HPP
