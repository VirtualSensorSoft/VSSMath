#ifndef VSS_MATH_SIGNAL_CHANGE_POINT_HPP
#define VSS_MATH_SIGNAL_CHANGE_POINT_HPP

#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/statistics/Bootstrap.hpp>
#include <vss/math/statistics/Inference.hpp>

namespace vss::math::signal {

/// @brief Ordered CUSUM alarms and their threshold-crossing statistics.
/// @details `indices` are zero-based input positions in chronological order.
///          The statistic at each position is the larger of the positive and
///          negative one-sided accumulators immediately before both reset.
struct ChangePoints final {
  /// @brief Zero-based samples that reached or exceeded the CUSUM threshold.
  Array<Index> indices;
  /// @brief Maximum one-sided CUSUM statistic at each alarm.
  Vector statistics;
};

/// @brief Segment and calibration settings for an offline change-point test.
struct ChangeTestSpec final {
  /// @brief Smallest allowed number of observations on either side of a split.
  Index minimum_segment{};
  /// @brief Exchangeability or block-resampling calibration design.
  statistics::BootstrapPolicy calibration{};
};

/// @brief Finds reset-on-alarm positive and negative CUSUM threshold crossings.
/// @details Starting from zero, the recurrences are
///          `S+ = max(0, S+ + x - target - allowance)` and
///          `S- = max(0, S- - (x - target) - allowance)`. Reaching the
///          threshold emits one alarm and resets both accumulators. The
///          threshold is an operating rule, not a significance or average
///          run-length guarantee. Finite inputs whose alarm statistic cannot
///          be represented return `NonFiniteResult`.
/// @param values Finite scalar observations; input storage is borrowed.
/// @param target Reference level subtracted from each observation.
/// @param allowance Nonnegative per-observation drift allowance.
/// @param threshold Positive alarm threshold.
/// @param limits Peak output and workspace resource limits.
/// @return Chronological alarms, empty for an empty or alarm-free series.
[[nodiscard]] Result<ChangePoints> cusum(ConstVectorView values, Scalar target,
                                         Scalar allowance, Scalar threshold,
                                         Limits limits);

/// @brief Tests one offline mean change using a maximum standardized split.
/// @details For every split with at least `minimum_segment` observations on
///          each side, evaluates
///          `|mean_left-mean_right| sqrt(j(n-j)/n) / s`, where `s` is the
///          full-series empirical standard deviation with divisor `n`, and
///          returns the maximum. A constant series has statistic zero. IID
///          calibration uses unbiased Fisher--Yates permutations of complete
///          observations; moving and circular block calibrations preserve the
///          selected blocks but do not claim exact exchangeability. The
///          Monte Carlo upper-tail estimate is `(1+K)/(B+1)` and includes
///          equality. The result carries Monte Carlo sampling error and no
///          effective degrees of freedom. It does not imply a local-split
///          p-value or a model for irregular timing.
/// @param values Complete finite scalar series; input storage is borrowed.
/// @param specification Minimum segment and required resampling policy.
/// @param rng Caller-owned reproducible generator; it is consumed only after
///        work and storage preflight succeeds.
/// @param limits Peak storage and randomization-evaluation limits.
/// @return Maximum split statistic and the selected calibration result.
[[nodiscard]] Result<statistics::TestResult>
changePointTest(ConstVectorView values, const ChangeTestSpec& specification,
                probability::Rng& rng, Limits limits);

} // namespace vss::math::signal

#endif // VSS_MATH_SIGNAL_CHANGE_POINT_HPP
