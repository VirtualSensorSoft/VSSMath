#ifndef VSS_MATH_COVARIANCE_TAYLOR_CERTIFICATE_HPP
#define VSS_MATH_COVARIANCE_TAYLOR_CERTIFICATE_HPP

#include <optional>
#include <span>
#include <vector>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>

namespace vss::math::covariance {
/// @brief Closed enclosure of a probability.
struct ProbabilityBounds final {
  /// @brief Inclusive lower bound.
  Scalar lower{};
  /// @brief Inclusive upper bound.
  Scalar upper{};
};
/// @brief Certified polynomial probabilities for nested intervals.
struct PolynomialIntervalEvidence final {
  /// @brief Inclusive lower bound.
  Scalar lower{};
  /// @brief Inclusive upper bound.
  Scalar upper{};
  /// @brief Positive expansion and contraction margin.
  Scalar delta{};
  /// @brief Probability enclosure for the contracted interval.
  ProbabilityBounds shrunken;
  /// @brief Probability enclosure for the expanded interval.
  ProbabilityBounds expanded;
};
/// @brief Borrowed support and derivative bounds for a quadratic expansion.
struct TaylorRemainderInput final {
  /// @brief Expansion center in input coordinates.
  ConstVectorView input_center;
  /// @brief Euclidean support-ball radius.
  Scalar support_radius{};
  /// @brief Per-output third-derivative operator norm bounds.
  ConstVectorView third_derivative_bounds;
  /// @brief Per-output standard deviations of the polynomial.
  ConstVectorView polynomial_standard_deviations;
  /// @brief Exterior L2 bounds, absent for support within the ball.
  std::optional<ConstVectorView> exterior_remainder_l2;
  /// @brief Optional interval evidence per output coordinate.
  std::span<const PolynomialIntervalEvidence> intervals;
};
/// @brief Owned outward-rounded error bounds.
struct TaylorRemainderCertificate final {
  /// @brief Owned expansion center.
  Vector input_center;
  /// @brief Euclidean support-ball radius.
  Scalar support_radius{};
  /// @brief Upper L2 remainder bounds.
  Vector remainder_l2;
  /// @brief Absolute mean error bounds.
  Vector mean_absolute_error;
  /// @brief Entrywise absolute covariance error bounds.
  Matrix covariance_absolute_error;
  /// @brief Optional interval probability enclosures.
  std::optional<std::vector<ProbabilityBounds>> interval_probability;
};
/// @brief Certifies consequences of the supplied remainder assumptions.
[[nodiscard]] Result<TaylorRemainderCertificate>
certifyTaylorRemainder(const TaylorRemainderInput& input, Limits limits);
} // namespace vss::math::covariance

#endif
