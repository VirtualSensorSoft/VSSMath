#include "Test.hpp"

#include <array>
#include <cmath>
#include <vss/math/Core.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/Tensor.hpp>
#include <vss/math/TensorShape.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/signal/Autoregression.hpp>

int main() { // NOLINT(bugprone-exception-escape)
  using namespace vss::math;
  using namespace vss::math::signal;

  Matrix coefficients(2U, 1U);
  coefficients.at(0U, 0U) = 1.0;
  coefficients.at(1U, 0U) = 0.5;
  Matrix history(1U, 1U, 4.0);
  Matrix innovation_covariance(1U, 1U, 2.0);
  constexpr Limits limits{.elements = 128U,
                          .bytes = 8192U,
                          .evaluations = 0U};

  const auto forecast = forecastVAR(coefficients.view(), history.view(),
                                    innovation_covariance.view(), 2U,
                                    SolvePolicy{}, limits);
  VSS_CHECK(forecast.hasValue());
  VSS_CHECK(forecast.value().mean.rows() == 2U);
  VSS_CHECK(forecast.value().mean.columns() == 1U);
  VSS_CHECK(std::abs(forecast.value().mean.at(0U, 0U) - 3.0) <= 1.0e-12);
  VSS_CHECK(std::abs(forecast.value().mean.at(1U, 0U) - 2.5) <= 1.0e-12);
  const auto covariance_shape =
      forecast.value().marginal_covariance.shape().extents();
  VSS_CHECK(covariance_shape.size() == 3U);
  VSS_CHECK(covariance_shape[0U] == 2U);
  VSS_CHECK(covariance_shape[1U] == 1U);
  VSS_CHECK(covariance_shape[2U] == 1U);
  const std::array<Index, 3U> first_covariance{0U, 0U, 0U};
  const std::array<Index, 3U> second_covariance{1U, 0U, 0U};
  VSS_CHECK(std::abs(forecast.value().marginal_covariance.at(first_covariance) -
                     2.0) <= 1.0e-12);
  VSS_CHECK(std::abs(forecast.value().marginal_covariance.at(second_covariance) -
                     2.5) <= 1.0e-12);
  VSS_CHECK(forecast.value().stable_dynamics);
  // C056.forecast.scalar_ar: intercept 1, coefficient 0.5, Q=2, x0=4.
  return 0;
}
