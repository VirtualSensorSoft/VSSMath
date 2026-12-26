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
struct ProbabilityBounds final {
  Scalar lower{};
  Scalar upper{};
};
struct PolynomialIntervalEvidence final {
  Scalar lower{};
  Scalar upper{};
  Scalar delta{};
  ProbabilityBounds shrunken;
  ProbabilityBounds expanded;
};
struct TaylorRemainderInput final {
  ConstVectorView input_center;
  Scalar support_radius{};
  ConstVectorView third_derivative_bounds;
  ConstVectorView polynomial_standard_deviations;
  // Absent means the entire law is supported in the declared ball.
  std::optional<ConstVectorView> exterior_remainder_l2;
  // Empty or output-dimension entries. One requested interval per output.
  std::span<const PolynomialIntervalEvidence> intervals;
};
struct TaylorRemainderCertificate final {
  Vector input_center;
  Scalar support_radius{};
  Vector remainder_l2;
  Vector mean_absolute_error;
  Matrix covariance_absolute_error;
  std::optional<std::vector<ProbabilityBounds>> interval_probability;
};
[[nodiscard]] Result<TaylorRemainderCertificate>
certifyTaylorRemainder(const TaylorRemainderInput& input, Limits limits);
} // namespace vss::math::covariance

#endif
