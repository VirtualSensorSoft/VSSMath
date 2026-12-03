#ifndef VSS_MATH_SIGNAL_DETAIL_STATE_CERTIFICATE_HPP
#define VSS_MATH_SIGNAL_DETAIL_STATE_CERTIFICATE_HPP

#include <limits>
#include <optional>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/MatrixView.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/VectorView.hpp>

namespace vss::math::signal::detail {

/// @brief Outward enclosure of cosine and sine for an exact binary64 phase.
struct PhaseTrigEnclosure final {
  long double cosine{};
  long double cosineRadius{};
  long double sine{};
  long double sineRadius{};
};

/// @brief Certifies exp(i*omega*delay) after exact dyadic phase formation and
///        bounded Machin-pi reduction.
[[nodiscard]] Result<PhaseTrigEnclosure>
certifiedPhaseTrig(Scalar omega, Scalar delay, Limits limits);

/// @brief Private, unverified real-Schur candidate for subsequent
/// certification.
struct SchurCandidate final {
  Matrix q;
  Matrix t;
  int scaleExponent{};
  Extent sweeps{};
};

/// @brief Verified eigenvalue counts for the original matrix's stability
/// circle.
struct StateProof final {
  Extent inside{};
  Extent outside{};
  Extent boundary{};
  Scalar similarityError{};
  Extent bisections{};
};

/// @brief Constructs a bounded Hessenberg/Francis candidate without certifying
/// it.
[[nodiscard]] Result<SchurCandidate>
makeSchurCandidate(ConstMatrixView matrix, Limits limits,
                   Extent sweepCap = std::numeric_limits<Extent>::max());

/// @brief Verifies a Schur candidate and transfers its root count to A.
/// @details `candidateInverseQ` is a point inverse candidate and is verified
///          against Q. The rational unit-circle charts are subdivided until
///          every arc proves resolvent separation or the global cap is hit.
[[nodiscard]] Result<StateProof>
verifySchurCandidate(ConstMatrixView original, const SchurCandidate& candidate,
                     ConstMatrixView candidateInverseQ, Limits limits,
                     Extent bisectionCap = 8192U);

/// @brief Verifies a candidate inverse and bounds the inverse infinity norm.
/// @details Forms an outward-rounded enclosure of I - matrix*candidateInverse.
///          If its induced infinity norm is strictly below one, the returned
///          scalar bounds the exact inverse norm by the Neumann lemma. Failure
///          does not imply singularity. Both views are borrowed for this call.
[[nodiscard]] Result<Scalar>
verifiedInverseInfinityNorm(ConstMatrixView matrix,
                            ConstMatrixView candidateInverse, Limits limits,
                            Scalar inputRadius = 0.0);

/// @brief Bounds the infinity norm of Mx-b for an interval matrix centered on
///        `matrix`, with a uniform absolute coefficient radius.
[[nodiscard]] Result<Scalar>
verifiedResidualInfinityNorm(ConstMatrixView matrix, ConstVectorView candidate,
                             ConstVectorView rightHandSide,
                             Scalar inputRadius = 0.0);

/// @brief Bounds the similarity error for a candidate Schur decomposition.
/// @details Verifies a supplied inverse of `candidateQ`, encloses
///          `original*candidateQ - candidateQ*candidateT` from the original
///          matrix entries, and bounds its induced infinity norm after the
///          inverse-basis correction. This private seam makes no eigenvalue
///          classification claim.
[[nodiscard]] Result<Scalar> verifiedSimilarityErrorInfinityNorm(
    ConstMatrixView original, ConstMatrixView candidateQ,
    ConstMatrixView candidateInverseQ, ConstMatrixView candidateT,
    Limits limits, Scalar originalEntryRadius = 0.0);

/// @brief Classifies an exact real block-upper-triangular matrix with 1x1/2x2
///        diagonal blocks using outward enclosures of the strict Schur test.
/// @return Engaged only when this structure proves stable or unstable; an
///         empty result means the structure or strict sign could not decide.
[[nodiscard]] Result<std::optional<bool>>
classifyBlockUpperTriangularStability(ConstMatrixView matrix, Limits limits);

/// @brief Proves stability when an outward-enclosed power has norm below one.
/// @return `true` when proved, `false` when inconclusive; never classifies an
///         inconclusive matrix as unstable.
[[nodiscard]] Result<bool> certifyContractivePower(ConstMatrixView matrix,
                                                   Limits limits);

/// @brief Classifies strict stability of a real state-transition matrix using
///        the same budgeted C100 Schur certificate used by timing analysis.
/// @return An engaged value only when stable or unstable is certified.
[[nodiscard]] Result<std::optional<bool>>
certifyStateStability(ConstMatrixView state, Limits limits,
                      Extent sweepCap = std::numeric_limits<Extent>::max());

} // namespace vss::math::signal::detail

#endif
