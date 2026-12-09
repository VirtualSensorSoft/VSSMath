#ifndef VSS_MATH_STATISTICS_MISSING_INTERNAL_HPP
#define VSS_MATH_STATISTICS_MISSING_INTERNAL_HPP

#include <cstdint>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/SampleView.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/statistics/Missing.hpp>

namespace vss::math::statistics::detail {

/// @brief One Gaussian-EM update and its independently testable diagnostics.
/// @details This internal seam is compiled only from the source tree; it is not
///          part of the installed or exported VSSMath API.
struct GaussianEmStepEvidence final {
  Vector mean;
  Matrix covariance;
  Scalar log_likelihood_before{};
  Scalar log_likelihood_after{};
  long double mean_score_norm{};
  long double covariance_score_norm{};
  Index effective_rows{};
  std::uint64_t evaluations{};
};

/// @brief Runs the same E/M update and score evaluation used by
/// covarianceWithMissing.
[[nodiscard]] Result<GaussianEmStepEvidence>
inspectGaussianEmStep(const SampleView& sample, const MissingPolicy& policy,
                      Limits limits);

/// @brief Applies the EM observed-likelihood monotonicity tolerance.
[[nodiscard]] bool
gaussianEmLikelihoodNondecreasing(long double current, long double candidate,
                                  Scalar absolute_tolerance,
                                  Scalar relative_tolerance) noexcept;

} // namespace vss::math::statistics::detail

#endif // VSS_MATH_STATISTICS_MISSING_INTERNAL_HPP
