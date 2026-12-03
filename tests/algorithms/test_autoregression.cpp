#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/Tensor.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/signal/Autoregression.hpp>

namespace {

using namespace vss::math;
using namespace vss::math::signal;

SolvePolicy fullRankPolicy() {
  SolvePolicy policy{};
  policy.iteration.max_iterations = 128U;
  policy.rank = RankPolicy::reject;
  return policy;
}

constexpr Limits generousLimits() {
  return {.elements = 100'000U,
          .bytes = std::size_t{8U} * 1024U * 1024U,
          .evaluations = 0U};
}

void fitUnivariateAffineRecurrence() {
  const std::array<Scalar, 6U> samples{0.0, 1.0, 1.5, 1.75, 1.875, 1.9375};
  Vector observations(std::span<const Scalar>{samples});
  const auto estimate =
      fitAR(observations.view(), 1U, fullRankPolicy(), generousLimits());
  VSS_CHECK(estimate.hasValue());
  VSS_CHECK(estimate.value().parameters.rows() == 2U);
  VSS_CHECK(estimate.value().parameters.columns() == 1U);
  VSS_CHECK(std::abs(estimate.value().parameters.at(0U, 0U) - 1.0) <= 1.0e-12);
  VSS_CHECK(std::abs(estimate.value().parameters.at(1U, 0U) - 0.5) <= 1.0e-12);
  VSS_CHECK(estimate.value().rank == 2U);
  VSS_CHECK(estimate.value().residual_norms.size() == 1U);
  VSS_CHECK(estimate.value().residual_norms.at(0U) <= 1.0e-12);
  VSS_CHECK(!estimate.value().covariance.has_value());

  const std::array<Scalar, 6U> geometricSamples{8.0, 4.0, 2.0, 1.0, 0.5, 0.25};
  Vector geometric(std::span<const Scalar>{geometricSamples});
  const auto geometricEstimate =
      fitAR(geometric.view(), 1U, fullRankPolicy(), generousLimits());
  VSS_CHECK(geometricEstimate.hasValue());
  VSS_CHECK(std::abs(geometricEstimate.value().parameters.at(0U, 0U)) <=
            1.0e-12);
  VSS_CHECK(std::abs(geometricEstimate.value().parameters.at(1U, 0U) - 0.5) <=
            1.0e-12);

  Vector secondOrder(10U, 0.0);
  secondOrder.at(1U) = 1.0;
  for (Index row = 2U; row < secondOrder.size(); ++row) {
    secondOrder.at(row) =
        0.75 + 0.5 * secondOrder.at(row - 1U) - 0.25 * secondOrder.at(row - 2U);
  }
  const auto secondOrderEstimate =
      fitAR(secondOrder.view(), 2U, fullRankPolicy(), generousLimits());
  VSS_CHECK(secondOrderEstimate.hasValue());
  VSS_CHECK(std::abs(secondOrderEstimate.value().parameters.at(0U, 0U) -
                     0.75) <= 1.0e-10);
  VSS_CHECK(std::abs(secondOrderEstimate.value().parameters.at(1U, 0U) - 0.5) <=
            1.0e-10);
  VSS_CHECK(std::abs(secondOrderEstimate.value().parameters.at(2U, 0U) +
                     0.25) <= 1.0e-10);
}

void fitVARUsesNewestLagAndInputChannelRows() {
  constexpr double a00 = 0.5;
  constexpr double a01 = 0.2;
  constexpr double a10 = -0.1;
  constexpr double a11 = 0.4;
  Matrix observations(9U, 2U);
  observations.at(0U, 0U) = 2.0;
  observations.at(0U, 1U) = -1.0;
  for (Index row = 1U; row < observations.rows(); ++row) {
    observations.at(row, 0U) = 1.0 + a00 * observations.at(row - 1U, 0U) +
                               a01 * observations.at(row - 1U, 1U);
    observations.at(row, 1U) = -2.0 + a10 * observations.at(row - 1U, 0U) +
                               a11 * observations.at(row - 1U, 1U);
  }
  const auto estimate =
      fitVAR(observations.view(), 1U, fullRankPolicy(), generousLimits());
  VSS_CHECK(estimate.hasValue());
  const Matrix& parameters = estimate.value().parameters;
  VSS_CHECK(parameters.rows() == 3U);
  VSS_CHECK(parameters.columns() == 2U);
  VSS_CHECK(std::abs(parameters.at(0U, 0U) - 1.0) <= 1.0e-11);
  VSS_CHECK(std::abs(parameters.at(0U, 1U) + 2.0) <= 1.0e-11);
  VSS_CHECK(std::abs(parameters.at(1U, 0U) - a00) <= 1.0e-11);
  VSS_CHECK(std::abs(parameters.at(2U, 0U) - a01) <= 1.0e-11);
  VSS_CHECK(std::abs(parameters.at(1U, 1U) - a10) <= 1.0e-11);
  VSS_CHECK(std::abs(parameters.at(2U, 1U) - a11) <= 1.0e-11);
  VSS_CHECK(estimate.value().residual_norms.size() == 2U);
  VSS_CHECK(estimate.value().residual_norms.at(0U) <= 1.0e-11);
  VSS_CHECK(estimate.value().residual_norms.at(1U) <= 1.0e-11);
}

void orderZeroFitsChannelMeansAndInsufficientSupportFails() {
  Matrix observations(3U, 2U);
  observations.at(0U, 0U) = 1.0;
  observations.at(1U, 0U) = 2.0;
  observations.at(2U, 0U) = 3.0;
  observations.at(0U, 1U) = -2.0;
  observations.at(1U, 1U) = 0.0;
  observations.at(2U, 1U) = 2.0;
  const auto estimate =
      fitVAR(observations.view(), 0U, fullRankPolicy(), generousLimits());
  VSS_CHECK(estimate.hasValue());
  VSS_CHECK(estimate.value().parameters.rows() == 1U);
  VSS_CHECK(std::abs(estimate.value().parameters.at(0U, 0U) - 2.0) <= 1.0e-12);
  VSS_CHECK(std::abs(estimate.value().parameters.at(0U, 1U)) <= 1.0e-12);

  const auto insufficient =
      fitVAR(observations.view(), 3U, fullRankPolicy(), generousLimits());
  VSS_CHECK(!insufficient.hasValue());
  VSS_CHECK(insufficient.status().code() == ErrorCode::InsufficientSamples);

  const std::array<Scalar, 5U> constantSamples{2.0, 2.0, 2.0, 2.0, 2.0};
  Vector constant(std::span<const Scalar>{constantSamples});
  const auto deficient =
      fitAR(constant.view(), 1U, fullRankPolicy(), generousLimits());
  VSS_CHECK(!deficient.hasValue());
  VSS_CHECK(deficient.status().code() == ErrorCode::RankDeficient);
  SolvePolicy minimumNorm = fullRankPolicy();
  minimumNorm.rank = RankPolicy::minimum_norm;
  const auto permissive =
      fitAR(constant.view(), 1U, minimumNorm, generousLimits());
  VSS_CHECK(permissive.hasValue());
  VSS_CHECK(permissive.value().rank == 1U);
}

void forecastScalarAndValidateStabilityCovarianceAndResources() {
  Matrix coefficients(2U, 1U);
  coefficients.at(0U, 0U) = 1.0;
  coefficients.at(1U, 0U) = 0.5;
  Matrix history(1U, 1U, 4.0);
  Matrix innovationCovariance(1U, 1U, 2.0);
  constexpr Limits limits{.elements = 128U, .bytes = 8192U, .evaluations = 0U};

  const auto forecast =
      forecastVAR(coefficients.view(), history.view(),
                  innovationCovariance.view(), 2U, SolvePolicy{}, limits);
  VSS_CHECK(forecast.hasValue());
  VSS_CHECK(forecast.value().mean.rows() == 2U);
  VSS_CHECK(forecast.value().mean.columns() == 1U);
  VSS_CHECK(std::abs(forecast.value().mean.at(0U, 0U) - 3.0) <= 1.0e-12);
  VSS_CHECK(std::abs(forecast.value().mean.at(1U, 0U) - 2.5) <= 1.0e-12);
  const auto covarianceShape =
      forecast.value().marginal_covariance.shape().extents();
  VSS_CHECK(covarianceShape.size() == 3U);
  VSS_CHECK(covarianceShape[0U] == 2U);
  VSS_CHECK(covarianceShape[1U] == 1U);
  VSS_CHECK(covarianceShape[2U] == 1U);
  const std::array<Index, 3U> firstCovariance{0U, 0U, 0U};
  const std::array<Index, 3U> secondCovariance{1U, 0U, 0U};
  VSS_CHECK(std::abs(forecast.value().marginal_covariance.at(firstCovariance) -
                     2.0) <= 1.0e-12);
  VSS_CHECK(std::abs(forecast.value().marginal_covariance.at(secondCovariance) -
                     2.5) <= 1.0e-12);
  VSS_CHECK(forecast.value().stable_dynamics);
  // C056.forecast.scalar_ar: intercept 1, coefficient 0.5, Q=2, x0=4.

  Matrix unstableCoefficients(2U, 1U);
  unstableCoefficients.at(0U, 0U) = 1.0;
  unstableCoefficients.at(1U, 0U) = 2.0;
  Matrix unstableHistory(1U, 1U, 4.0);
  Matrix unstableInnovation(1U, 1U, 2.0);
  const auto unstable =
      forecastVAR(unstableCoefficients.view(), unstableHistory.view(),
                  unstableInnovation.view(), 2U, SolvePolicy{}, limits);
  VSS_CHECK(unstable.hasValue());
  VSS_CHECK(!unstable.value().stable_dynamics);
  VSS_CHECK(unstable.value().mean.at(0U, 0U) == 9.0);
  VSS_CHECK(unstable.value().mean.at(1U, 0U) == 19.0);
  const std::array<Index, 3U> unstableSecondVariance{1U, 0U, 0U};
  VSS_CHECK(unstable.value().marginal_covariance.at(unstableSecondVariance) ==
            10.0);

  Matrix indefiniteInnovation(1U, 1U, -1.0);
  const auto invalidCovariance =
      forecastVAR(coefficients.view(), history.view(),
                  indefiniteInnovation.view(), 0U, SolvePolicy{}, limits);
  VSS_CHECK(!invalidCovariance.hasValue());
  VSS_CHECK(invalidCovariance.status().code() ==
            ErrorCode::NotPositiveSemidefinite);

  const auto denied = forecastVAR(
      coefficients.view(), history.view(), innovationCovariance.view(), 2U,
      SolvePolicy{}, Limits{.elements = 1U, .bytes = 8U, .evaluations = 0U});
  VSS_CHECK(!denied.hasValue());
  VSS_CHECK(denied.status().code() == ErrorCode::ResourceLimit);

  Matrix meanOnlyCoefficients(1U, 2U);
  meanOnlyCoefficients.at(0U, 0U) = 2.0;
  meanOnlyCoefficients.at(0U, 1U) = -1.0;
  Matrix noHistory(0U, 2U);
  Matrix multichannelInnovation(2U, 2U);
  multichannelInnovation.at(0U, 0U) = 1.0;
  multichannelInnovation.at(0U, 1U) = 0.25;
  multichannelInnovation.at(1U, 0U) = 0.25;
  multichannelInnovation.at(1U, 1U) = 2.0;
  const auto meanOnly = forecastVAR(
      meanOnlyCoefficients.view(), noHistory.view(),
      multichannelInnovation.view(), 2U, SolvePolicy{}, generousLimits());
  VSS_CHECK(meanOnly.hasValue());
  VSS_CHECK(meanOnly.value().stable_dynamics);
  VSS_CHECK(meanOnly.value().mean.at(0U, 0U) == 2.0);
  VSS_CHECK(meanOnly.value().mean.at(1U, 1U) == -1.0);
  const std::array<Index, 3U> meanOnlyCovariance{1U, 0U, 1U};
  VSS_CHECK(meanOnly.value().marginal_covariance.at(meanOnlyCovariance) ==
            0.25);

  Matrix unresolvedCoefficients(4U, 1U, 0.0);
  unresolvedCoefficients.at(3U, 0U) = 2.0;
  Matrix threeStepHistory(3U, 1U, 0.0);
  Matrix scalarInnovation(1U, 1U, 1.0);
  const auto unresolved =
      forecastVAR(unresolvedCoefficients.view(), threeStepHistory.view(),
                  scalarInnovation.view(), 0U, SolvePolicy{}, generousLimits());
  VSS_CHECK(!unresolved.hasValue());
  VSS_CHECK(unresolved.status().code() == ErrorCode::NoConvergence);

  Matrix secondOrderCoefficients(3U, 1U);
  secondOrderCoefficients.at(0U, 0U) = 1.0;
  secondOrderCoefficients.at(1U, 0U) = 0.5;
  secondOrderCoefficients.at(2U, 0U) = 0.25;
  Matrix oldestFirstHistory(2U, 1U);
  oldestFirstHistory.at(0U, 0U) = 4.0;
  oldestFirstHistory.at(1U, 0U) = 2.0;
  Matrix noInnovation(1U, 1U, 0.0);
  const auto ordered =
      forecastVAR(secondOrderCoefficients.view(), oldestFirstHistory.view(),
                  noInnovation.view(), 2U, fullRankPolicy(), generousLimits());
  VSS_CHECK(ordered.hasValue());
  VSS_CHECK(ordered.value().stable_dynamics);
  VSS_CHECK(std::abs(ordered.value().mean.at(0U, 0U) - 3.0) <= 1.0e-12);
  VSS_CHECK(std::abs(ordered.value().mean.at(1U, 0U) - 3.0) <= 1.0e-12);

  Matrix vectorCoefficients(3U, 2U);
  vectorCoefficients.at(0U, 0U) = 1.0;
  vectorCoefficients.at(0U, 1U) = -1.0;
  vectorCoefficients.at(1U, 0U) = 0.5;
  vectorCoefficients.at(1U, 1U) = 0.1;
  vectorCoefficients.at(2U, 0U) = 0.25;
  vectorCoefficients.at(2U, 1U) = 0.4;
  Matrix vectorHistory(1U, 2U);
  vectorHistory.at(0U, 0U) = 2.0;
  vectorHistory.at(0U, 1U) = 3.0;
  Matrix vectorInnovation(2U, 2U);
  vectorInnovation.at(0U, 0U) = 1.0;
  vectorInnovation.at(0U, 1U) = 0.2;
  vectorInnovation.at(1U, 0U) = 0.2;
  vectorInnovation.at(1U, 1U) = 2.0;
  const auto vectorForecast =
      forecastVAR(vectorCoefficients.view(), vectorHistory.view(),
                  vectorInnovation.view(), 2U, SolvePolicy{}, generousLimits());
  VSS_CHECK(vectorForecast.hasValue());
  VSS_CHECK(std::abs(vectorForecast.value().mean.at(0U, 0U) - 2.75) <= 1.0e-12);
  VSS_CHECK(std::abs(vectorForecast.value().mean.at(0U, 1U) - 0.4) <= 1.0e-12);
  const std::array<Index, 3U> covariance00{1U, 0U, 0U};
  const std::array<Index, 3U> covariance01{1U, 0U, 1U};
  const std::array<Index, 3U> covariance11{1U, 1U, 1U};
  VSS_CHECK(
      std::abs(vectorForecast.value().marginal_covariance.at(covariance00) -
               1.425) <= 1.0e-12);
  VSS_CHECK(
      std::abs(vectorForecast.value().marginal_covariance.at(covariance01) -
               0.495) <= 1.0e-12);
  VSS_CHECK(
      std::abs(vectorForecast.value().marginal_covariance.at(covariance11) -
               2.346) <= 1.0e-12);

  const Scalar maximum = std::numeric_limits<Scalar>::max();
  Matrix cancellationCoefficients(3U, 2U, 0.0);
  cancellationCoefficients.at(1U, 0U) = maximum;
  cancellationCoefficients.at(2U, 0U) = maximum;
  Matrix cancellationHistory(1U, 2U);
  cancellationHistory.at(0U, 0U) = 1.0;
  cancellationHistory.at(0U, 1U) = -1.0;
  Matrix zeroInnovation(2U, 2U, 0.0);
  const auto cancelled = forecastVAR(
      cancellationCoefficients.view(), cancellationHistory.view(),
      zeroInnovation.view(), 1U, fullRankPolicy(), generousLimits());
  VSS_CHECK(cancelled.hasValue());
  VSS_CHECK(cancelled.value().mean.at(0U, 0U) == 0.0);

  cancellationHistory.at(0U, 1U) = 1.0;
  const auto unrepresentable = forecastVAR(
      cancellationCoefficients.view(), cancellationHistory.view(),
      zeroInnovation.view(), 1U, fullRankPolicy(), generousLimits());
  VSS_CHECK(!unrepresentable.hasValue());
  VSS_CHECK(unrepresentable.status().code() == ErrorCode::NonFiniteResult);
}

} // namespace

int main() { // NOLINT(bugprone-exception-escape)
  fitUnivariateAffineRecurrence();
  fitVARUsesNewestLagAndInputChannelRows();
  orderZeroFitsChannelMeansAndInsufficientSupportFails();
  forecastScalarAndValidateStabilityCovarianceAndResources();
  return 0;
}
