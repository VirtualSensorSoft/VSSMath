#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <numbers>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/MatrixView.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/covariance/Covariance.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/signal/StateSpace.hpp>

namespace {

using namespace vss::math;
using namespace vss::math::signal;

constexpr Limits ample{.elements = 100'000U,
                       .bytes = std::size_t{8U} * 1024U * 1024U,
                       .evaluations = 10'000U};

SolvePolicy solvePolicy(RankPolicy rank = RankPolicy::reject) {
  SolvePolicy policy{};
  policy.iteration.abs = 1.0e-12;
  policy.iteration.rel = 1.0e-10;
  policy.iteration.max_iterations = 64U;
  policy.iteration.max_evaluations = 10'000U;
  policy.rank_rel = 1.0e-12;
  policy.rank = rank;
  return policy;
}

void close(Scalar actual, Scalar expected) {
  const Scalar tolerance = 1.0e-12 + 1.0e-10 * std::abs(expected);
  VSS_CHECK(std::isfinite(actual));
  if (std::abs(actual - expected) > tolerance) {
    std::cerr << "actual=" << actual << " expected=" << expected << '\n';
  }
  VSS_CHECK(std::abs(actual - expected) <= tolerance);
}

template <class T> void fails(const T& result, ErrorCode expected) {
  VSS_CHECK(!result.hasValue());
  VSS_CHECK(result.status().code() == expected);
}

void predictionMatchesScalarAndRectangularContracts() {
  const StateEstimate prior{Vector(1U, 1.0), Matrix(1U, 1U, 2.0)};
  const Matrix transition(1U, 1U, 2.0);
  const Vector offset(1U, 1.0);
  const Matrix process(1U, 1U, 1.0);
  const auto scalar = stateSpacePredict(prior, transition.view(), offset.view(),
                                        process.view(), ample);
  VSS_CHECK(scalar.hasValue());
  close(scalar.value().state.at(0U), 3.0);
  close(scalar.value().covariance.at(0U, 0U), 9.0);

  Matrix expansion(2U, 1U, 0.0);
  expansion.at(0U, 0U) = 1.0;
  expansion.at(1U, 0U) = 2.0;
  const auto rectangular =
      stateSpacePredict(prior, expansion.view(), Vector(2U, 0.0).view(),
                        Matrix(2U, 2U, 0.0).view(), ample);
  VSS_CHECK(rectangular.hasValue());
  close(rectangular.value().state.at(0U), 1.0);
  close(rectangular.value().state.at(1U), 2.0);
  close(rectangular.value().covariance.at(0U, 0U), 2.0);
  close(rectangular.value().covariance.at(0U, 1U), 4.0);
  close(rectangular.value().covariance.at(1U, 0U), 4.0);
  close(rectangular.value().covariance.at(1U, 1U), 8.0);
}

void predictionPreservesDriftCrossCovarianceAndAddsProcessNoiseOnce() {
  const StateEstimate augmented{Vector{std::array<Scalar, 2U>{0.0, 1.0}},
                                Matrix(2U, 2U, 0.0)};
  auto covariance = augmented.covariance;
  covariance.at(0U, 0U) = 1.0;
  covariance.at(0U, 1U) = 0.5;
  covariance.at(1U, 0U) = 0.5;
  covariance.at(1U, 1U) = 4.0;
  const StateEstimate drift{augmented.state, covariance};
  Matrix transition(2U, 2U, 0.0);
  transition.at(0U, 0U) = 1.0;
  transition.at(0U, 1U) = 2.0;
  transition.at(1U, 1U) = 1.0;
  const auto fixed =
      stateSpacePredict(drift, transition.view(), Vector(2U, 0.0).view(),
                        Matrix(2U, 2U, 0.0).view(), ample);
  VSS_CHECK(fixed.hasValue());
  close(fixed.value().state.at(0U), 2.0);
  close(fixed.value().state.at(1U), 1.0);
  close(fixed.value().covariance.at(0U, 0U), 19.0);
  close(fixed.value().covariance.at(0U, 1U), 8.5);
  close(fixed.value().covariance.at(1U, 0U), 8.5);
  close(fixed.value().covariance.at(1U, 1U), 4.0);

  const StateEstimate zero{Vector(2U, 0.0), Matrix(2U, 2U, 0.0)};
  Matrix brownianNoise(2U, 2U, 0.0);
  brownianNoise.at(0U, 0U) = 8.0;
  brownianNoise.at(0U, 1U) = 6.0;
  brownianNoise.at(1U, 0U) = 6.0;
  brownianNoise.at(1U, 1U) = 6.0;
  const auto noisy =
      stateSpacePredict(zero, transition.view(), Vector(2U, 0.0).view(),
                        brownianNoise.view(), ample);
  VSS_CHECK(noisy.hasValue());
  close(noisy.value().covariance.at(0U, 0U), 8.0);
  close(noisy.value().covariance.at(0U, 1U), 6.0);
  close(noisy.value().covariance.at(1U, 0U), 6.0);
  close(noisy.value().covariance.at(1U, 1U), 6.0);
  const auto noiseDiagnostics =
      covariance::analyzeCovariance(noisy.value().covariance.view());
  VSS_CHECK(noiseDiagnostics.hasValue());
  VSS_CHECK(noiseDiagnostics.value().classification() ==
                covariance::CovarianceClassification::PositiveDefinite ||
            noiseDiagnostics.value().classification() ==
                covariance::CovarianceClassification::PositiveSemidefinite);

  Matrix identity(2U, 2U, 0.0);
  identity.at(0U, 0U) = 1.0;
  identity.at(1U, 1U) = 1.0;
  const auto zeroTime =
      stateSpacePredict(drift, identity.view(), Vector(2U, 0.0).view(),
                        Matrix(2U, 2U, 0.0).view(), ample);
  VSS_CHECK(zeroTime.hasValue());
  for (Index row = 0U; row < drift.state.size(); ++row) {
    close(zeroTime.value().state.at(row), drift.state.at(row));
    for (Index column = 0U; column < drift.covariance.columns(); ++column) {
      close(zeroTime.value().covariance.at(row, column),
            drift.covariance.at(row, column));
    }
  }
}

void predictionSupportsZeroExtentStateAndOutput() {
  const StateEstimate empty{Vector{}, Matrix(0U, 0U)};
  const Matrix expansion(2U, 0U, 0.0);
  const Vector offset{std::array<Scalar, 2U>{4.0, -3.0}};
  const auto fromEmpty =
      stateSpacePredict(empty, expansion.view(), offset.view(),
                        Matrix(2U, 2U, 0.0).view(), ample);
  VSS_CHECK(fromEmpty.hasValue());
  close(fromEmpty.value().state.at(0U), 4.0);
  close(fromEmpty.value().state.at(1U), -3.0);
  close(fromEmpty.value().covariance.at(0U, 0U), 0.0);
  close(fromEmpty.value().covariance.at(1U, 1U), 0.0);

  const StateEstimate prior{Vector(2U, 2.0), Matrix(2U, 2U, 0.0)};
  const auto toEmpty =
      stateSpacePredict(prior, Matrix(0U, 2U, 0.0).view(), Vector{}.view(),
                        Matrix(0U, 0U).view(), ample);
  VSS_CHECK(toEmpty.hasValue());
  VSS_CHECK(toEmpty.value().state.empty());
  VSS_CHECK(toEmpty.value().covariance.rows() == 0U);
  VSS_CHECK(toEmpty.value().covariance.columns() == 0U);
}

void driftPredictionComposesAdjacentIntervals() {
  Matrix initialCovariance(2U, 2U, 0.0);
  initialCovariance.at(0U, 0U) = 1.0;
  initialCovariance.at(0U, 1U) = 0.5;
  initialCovariance.at(1U, 0U) = 0.5;
  initialCovariance.at(1U, 1U) = 4.0;
  const StateEstimate fixedDrift{Vector{std::array<Scalar, 2U>{0.0, 1.0}},
                                 initialCovariance};
  Matrix oneUnitTransition(2U, 2U, 0.0);
  oneUnitTransition.at(0U, 0U) = 1.0;
  oneUnitTransition.at(0U, 1U) = 1.0;
  oneUnitTransition.at(1U, 1U) = 1.0;
  Matrix twoUnitTransition(2U, 2U, 0.0);
  twoUnitTransition.at(0U, 0U) = 1.0;
  twoUnitTransition.at(0U, 1U) = 2.0;
  twoUnitTransition.at(1U, 1U) = 1.0;
  const Vector zeroOffset(2U, 0.0);
  const Matrix noNoise(2U, 2U, 0.0);
  const auto fixedFirst =
      stateSpacePredict(fixedDrift, oneUnitTransition.view(), zeroOffset.view(),
                        noNoise.view(), ample);
  VSS_CHECK(fixedFirst.hasValue());
  const auto fixedSecond =
      stateSpacePredict(fixedFirst.value(), oneUnitTransition.view(),
                        zeroOffset.view(), noNoise.view(), ample);
  VSS_CHECK(fixedSecond.hasValue());
  const auto fixedCombined =
      stateSpacePredict(fixedDrift, twoUnitTransition.view(), zeroOffset.view(),
                        noNoise.view(), ample);
  VSS_CHECK(fixedCombined.hasValue());

  for (Index row = 0U; row < fixedCombined.value().state.size(); ++row) {
    close(fixedSecond.value().state.at(row),
          fixedCombined.value().state.at(row));
    for (Index column = 0U; column < fixedCombined.value().covariance.columns();
         ++column) {
      close(fixedSecond.value().covariance.at(row, column),
            fixedCombined.value().covariance.at(row, column));
    }
  }

  Matrix oneUnitBrownianNoise(2U, 2U, 0.0);
  oneUnitBrownianNoise.at(0U, 0U) = 1.0;
  oneUnitBrownianNoise.at(0U, 1U) = 1.5;
  oneUnitBrownianNoise.at(1U, 0U) = 1.5;
  oneUnitBrownianNoise.at(1U, 1U) = 3.0;
  Matrix twoUnitBrownianNoise(2U, 2U, 0.0);
  twoUnitBrownianNoise.at(0U, 0U) = 8.0;
  twoUnitBrownianNoise.at(0U, 1U) = 6.0;
  twoUnitBrownianNoise.at(1U, 0U) = 6.0;
  twoUnitBrownianNoise.at(1U, 1U) = 6.0;
  const StateEstimate zeroState{Vector(2U, 0.0), Matrix(2U, 2U, 0.0)};
  const auto brownianFirst =
      stateSpacePredict(zeroState, oneUnitTransition.view(), zeroOffset.view(),
                        oneUnitBrownianNoise.view(), ample);
  VSS_CHECK(brownianFirst.hasValue());
  const auto brownianSecond =
      stateSpacePredict(brownianFirst.value(), oneUnitTransition.view(),
                        zeroOffset.view(), oneUnitBrownianNoise.view(), ample);
  VSS_CHECK(brownianSecond.hasValue());
  const auto brownianCombined =
      stateSpacePredict(zeroState, twoUnitTransition.view(), zeroOffset.view(),
                        twoUnitBrownianNoise.view(), ample);
  VSS_CHECK(brownianCombined.hasValue());

  for (Index row = 0U; row < brownianCombined.value().state.size(); ++row) {
    close(brownianSecond.value().state.at(row),
          brownianCombined.value().state.at(row));
    for (Index column = 0U;
         column < brownianCombined.value().covariance.columns(); ++column) {
      close(brownianSecond.value().covariance.at(row, column),
            brownianCombined.value().covariance.at(row, column));
    }
  }
}

void predictionPreservesFiniteResultWhenUnscaledProductsOverflow() {
  const StateEstimate prior{Vector(2U, 0.0), Matrix(2U, 2U, 1.0e200)};
  Matrix transition(1U, 2U, 0.0);
  transition.at(0U, 0U) = 1.0e150;
  transition.at(0U, 1U) = -1.0e150;
  const auto prediction =
      stateSpacePredict(prior, transition.view(), Vector(1U, 0.0).view(),
                        Matrix(1U, 1U, 0.0).view(), ample);
  VSS_CHECK(prediction.hasValue());
  close(prediction.value().covariance.at(0U, 0U), 0.0);
  const auto diagnostics =
      covariance::analyzeCovariance(prediction.value().covariance.view());
  VSS_CHECK(diagnostics.hasValue());
  VSS_CHECK(diagnostics.value().classification() ==
            covariance::CovarianceClassification::PositiveSemidefinite);
}

void innovationUpdateUsesJosephCovarianceAndPreservesDiagnostics() {
  const StateEstimate prior{Vector(1U, 3.0), Matrix(1U, 1U, 9.0)};
  const Vector observation(1U, 7.0);
  const Matrix map(1U, 1U, 1.0);
  const Matrix noise(1U, 1U, 3.0);
  const auto update = innovationUpdate(prior, observation.view(), map.view(),
                                       noise.view(), solvePolicy(), ample);
  VSS_CHECK(update.hasValue());
  close(update.value().posterior.state.at(0U), 6.0);
  close(update.value().posterior.covariance.at(0U, 0U), 2.25);
  close(update.value().diagnostics.residual.at(0U), 4.0);
  close(update.value().diagnostics.covariance.at(0U, 0U), 12.0);
  close(update.value().diagnostics.whitened.at(0U), 4.0 / std::sqrt(12.0));
  close(update.value().diagnostics.squared_mahalanobis, 4.0 / 3.0);
  VSS_CHECK(update.value().diagnostics.rank == 1U);
  VSS_CHECK(!update.value().diagnostics.log_likelihood.has_value());
}

void innovationUpdateAcceptsRoundoffAroundSingularJosephPosterior() {
  const Scalar quarterEpsilon =
      std::pow(std::numeric_limits<Scalar>::epsilon(), 0.25);
  const Vector observation(1U, -1.0);
  Matrix observationMap(1U, 2U, 0.0);
  observationMap.at(0U, 0U) = 1.0;
  const Matrix exactObservationNoise(1U, 1U, 0.0);

  for (const Scalar direction : {-1.0, 1.0}) {
    const Scalar variance =
        std::exp(std::numbers::ln2 + direction * quarterEpsilon);
    const StateEstimate prior{Vector(2U, 0.0), Matrix(2U, 2U, variance)};
    const auto update =
        innovationUpdate(prior, observation.view(), observationMap.view(),
                         exactObservationNoise.view(), solvePolicy(), ample);
    VSS_CHECK(update.hasValue());
    const auto& posteriorCovariance = update.value().posterior.covariance;
    const auto posteriorDiagnostics =
        covariance::analyzeCovariance(posteriorCovariance.view());
    VSS_CHECK(posteriorDiagnostics.hasValue());
    VSS_CHECK(posteriorDiagnostics.value().classification() ==
              covariance::CovarianceClassification::PositiveSemidefinite);
    if (direction < 0.0) {
      VSS_CHECK(posteriorCovariance.at(0U, 0U) > 0.0);
    }

    const StateEstimate reused = update.value().posterior;
    Matrix identity(2U, 2U, 0.0);
    identity.at(0U, 0U) = 1.0;
    identity.at(1U, 1U) = 1.0;
    const auto prediction =
        stateSpacePredict(reused, identity.view(), Vector(2U, 0.0).view(),
                          Matrix(2U, 2U, 0.0).view(), ample);
    VSS_CHECK(prediction.hasValue());
    const auto reusedDiagnostics =
        covariance::analyzeCovariance(prediction.value().covariance.view());
    VSS_CHECK(reusedDiagnostics.hasValue());

    for (const int exponent : {-800, -100, 0, 100, 800}) {
      const Scalar scaledVariance = std::scalbn(variance, exponent);
      const StateEstimate scaledPrior{Vector(2U, 0.0),
                                      Matrix(2U, 2U, scaledVariance)};
      const auto scaledUpdate = innovationUpdate(
          scaledPrior, observation.view(), observationMap.view(),
          exactObservationNoise.view(), solvePolicy(), ample);
      VSS_CHECK(scaledUpdate.hasValue());
      const auto scaledDiagnostics = covariance::analyzeCovariance(
          scaledUpdate.value().posterior.covariance.view());
      VSS_CHECK(scaledDiagnostics.hasValue());
      VSS_CHECK(scaledDiagnostics.value().classification() ==
                covariance::CovarianceClassification::PositiveSemidefinite);
    }
  }

  const Scalar variance = std::exp(std::numbers::ln2 - quarterEpsilon);
  Matrix indefiniteCovariance(2U, 2U, variance);
  indefiniteCovariance.at(1U, 1U) -= 1.0e-4;
  const StateEstimate indefinitePrior{Vector(2U, 0.0), indefiniteCovariance};
  fails(innovationUpdate(indefinitePrior, observation.view(),
                         observationMap.view(), exactObservationNoise.view(),
                         solvePolicy(), ample),
        ErrorCode::NotPositiveSemidefinite);
}

void innovationUpdateSupportsRedundantExactObservations() {
  const StateEstimate prior{Vector(1U, 1.0), Matrix(1U, 1U, 2.0)};
  const Vector agreeing{std::array<Scalar, 2U>{3.0, 3.0}};
  const Matrix repeated(2U, 1U, 1.0);
  const Matrix exactNoise(2U, 2U, 0.0);
  const auto update = innovationUpdate(
      prior, agreeing.view(), repeated.view(), exactNoise.view(),
      solvePolicy(RankPolicy::supported_subspace), ample);
  VSS_CHECK(update.hasValue());
  close(update.value().posterior.state.at(0U), 3.0);
  close(update.value().posterior.covariance.at(0U, 0U), 0.0);
  VSS_CHECK(update.value().diagnostics.rank == 1U);
  VSS_CHECK(!update.value().diagnostics.log_likelihood.has_value());

  const Vector contradiction{std::array<Scalar, 2U>{5.0, 1.0}};
  fails(innovationUpdate(prior, contradiction.view(), repeated.view(),
                         exactNoise.view(),
                         solvePolicy(RankPolicy::supported_subspace), ample),
        ErrorCode::InvalidDomain);
}

void innovationUpdateHandlesMixedSupportAndRankZeroCases() {
  Matrix priorCovariance(2U, 2U, 0.0);
  priorCovariance.at(0U, 0U) = 1.0;
  const StateEstimate prior{Vector{std::array<Scalar, 2U>{0.0, 4.0}},
                            priorCovariance};
  Matrix identity(2U, 2U, 0.0);
  identity.at(0U, 0U) = 1.0;
  identity.at(1U, 1U) = 1.0;
  const Matrix exactNoise(2U, 2U, 0.0);
  const auto compatible = innovationUpdate(
      prior, Vector{std::array<Scalar, 2U>{2.0, 4.0}}.view(), identity.view(),
      exactNoise.view(), solvePolicy(RankPolicy::supported_subspace), ample);
  VSS_CHECK(compatible.hasValue());
  VSS_CHECK(compatible.value().diagnostics.rank == 1U);
  close(compatible.value().posterior.state.at(0U), 2.0);
  close(compatible.value().posterior.state.at(1U), 4.0);
  close(compatible.value().posterior.covariance.at(0U, 0U), 0.0);
  close(compatible.value().posterior.covariance.at(1U, 1U), 0.0);

  fails(innovationUpdate(prior, Vector{std::array<Scalar, 2U>{2.0, 5.0}}.view(),
                         identity.view(), exactNoise.view(),
                         solvePolicy(RankPolicy::supported_subspace), ample),
        ErrorCode::InvalidDomain);
  fails(innovationUpdate(prior, Vector{std::array<Scalar, 2U>{2.0, 4.0}}.view(),
                         identity.view(), exactNoise.view(), solvePolicy(),
                         ample),
        ErrorCode::RankDeficient);

  const StateEstimate deterministic{Vector(1U, 7.0), Matrix(1U, 1U, 0.0)};
  const auto noInformation =
      innovationUpdate(deterministic, Vector(1U, 7.0).view(),
                       Matrix(1U, 1U, 1.0).view(), Matrix(1U, 1U, 0.0).view(),
                       solvePolicy(RankPolicy::supported_subspace), ample);
  VSS_CHECK(noInformation.hasValue());
  VSS_CHECK(noInformation.value().diagnostics.rank == 0U);
  close(noInformation.value().diagnostics.squared_mahalanobis, 0.0);
  close(noInformation.value().posterior.state.at(0U), 7.0);
  close(noInformation.value().posterior.covariance.at(0U, 0U), 0.0);
}

void innovationUpdateWithNoObservationsLeavesPriorUnchanged() {
  const StateEstimate prior{Vector{std::array<Scalar, 2U>{2.0, -1.0}},
                            Matrix(2U, 2U, 0.0)};
  const auto update = innovationUpdate(
      prior, Vector(0U, 0.0).view(), Matrix(0U, 2U, 0.0).view(),
      Matrix(0U, 0U, 0.0).view(), solvePolicy(), ample);
  VSS_CHECK(update.hasValue());
  close(update.value().posterior.state.at(0U), 2.0);
  close(update.value().posterior.state.at(1U), -1.0);
  VSS_CHECK(update.value().posterior.covariance.rows() == 2U);
  VSS_CHECK(update.value().diagnostics.residual.empty());
  VSS_CHECK(update.value().diagnostics.rank == 0U);
  close(update.value().diagnostics.squared_mahalanobis, 0.0);
}

void innovationStatisticsMatchesNormalAndRedundantCases() {
  const StateEstimate prior{.state = Vector(1U, 3.0),
                            .covariance = Matrix(1U, 1U, 9.0)};
  const Vector observation(1U, 7.0);
  const Matrix map(1U, 1U, 1.0);
  const Matrix noise(1U, 1U, 3.0);
  const auto statistics =
      innovationStatistics(observation.view(), map.view(), prior, noise.view(),
                           solvePolicy(), ample);
  VSS_CHECK(statistics.hasValue());
  close(statistics.value().residual.at(0U), 4.0);
  close(statistics.value().covariance.at(0U, 0U), 12.0);
  close(statistics.value().whitened.at(0U), 4.0 / std::sqrt(12.0));
  close(statistics.value().squared_mahalanobis, 4.0 / 3.0);
  VSS_CHECK(statistics.value().rank == 1U);
  VSS_CHECK(!statistics.value().log_likelihood.has_value());

  fails(innovationStatistics(Vector(2U, 7.0).view(), map.view(), prior,
                             noise.view(), solvePolicy(), ample),
        ErrorCode::DimensionMismatch);

  const StateEstimate redundantPrior{.state = Vector(1U, 1.0),
                                     .covariance = Matrix(1U, 1U, 2.0)};
  const Vector agreeing{std::array<Scalar, 2U>{3.0, 3.0}};
  const Matrix repeated(2U, 1U, 1.0);
  const Matrix exactNoise(2U, 2U, 0.0);
  const auto redundant = innovationStatistics(
      agreeing.view(), repeated.view(), redundantPrior, exactNoise.view(),
      solvePolicy(RankPolicy::supported_subspace), ample);
  VSS_CHECK(redundant.hasValue());
  VSS_CHECK(redundant.value().rank == 1U);
  close(redundant.value().squared_mahalanobis, 2.0);
  VSS_CHECK(!redundant.value().log_likelihood.has_value());
}

void innovationStatisticsHandlesSupportEmptyAndFailureCases() {
  const StateEstimate prior{.state = Vector(1U, 1.0),
                            .covariance = Matrix(1U, 1U, 2.0)};
  const Matrix repeated(2U, 1U, 1.0);
  const Matrix exactNoise(2U, 2U, 0.0);
  const Vector agreeing{std::array<Scalar, 2U>{3.0, 3.0}};
  fails(innovationStatistics(agreeing.view(), repeated.view(), prior,
                             exactNoise.view(), solvePolicy(), ample),
        ErrorCode::RankDeficient);
  const Vector contradiction{std::array<Scalar, 2U>{3.0, 4.0}};
  fails(innovationStatistics(
            contradiction.view(), repeated.view(), prior, exactNoise.view(),
            solvePolicy(RankPolicy::supported_subspace), ample),
        ErrorCode::InvalidDomain);

  const StateEstimate deterministic{.state = Vector(1U, 7.0),
                                    .covariance = Matrix(1U, 1U, 0.0)};
  const Matrix identity(1U, 1U, 1.0);
  const Matrix noNoise(1U, 1U, 0.0);
  const auto rankZero = innovationStatistics(
      Vector(1U, 7.0).view(), identity.view(), deterministic, noNoise.view(),
      solvePolicy(RankPolicy::supported_subspace), ample);
  VSS_CHECK(rankZero.hasValue());
  VSS_CHECK(rankZero.value().rank == 0U);
  close(rankZero.value().squared_mahalanobis, 0.0);
  fails(innovationStatistics(
            Vector(1U, 8.0).view(), identity.view(), deterministic,
            noNoise.view(), solvePolicy(RankPolicy::supported_subspace), ample),
        ErrorCode::InvalidDomain);

  const auto empty =
      innovationStatistics(Vector{}.view(), Matrix(0U, 1U).view(), prior,
                           Matrix(0U, 0U).view(), solvePolicy(), ample);
  VSS_CHECK(empty.hasValue());
  VSS_CHECK(empty.value().residual.empty());
  VSS_CHECK(empty.value().covariance.rows() == 0U);
  VSS_CHECK(empty.value().whitened.empty());
  VSS_CHECK(empty.value().rank == 0U);
  close(empty.value().squared_mahalanobis, 0.0);

  fails(innovationStatistics(
            Vector(1U, 7.0).view(), identity.view(), prior, noNoise.view(),
            solvePolicy(),
            Limits{.elements = 1U, .bytes = sizeof(Scalar), .evaluations = 0U}),
        ErrorCode::ResourceLimit);
  fails(innovationStatistics(
            Vector(1U, std::numeric_limits<Scalar>::infinity()).view(),
            identity.view(), prior, Matrix(1U, 1U, 1.0).view(), solvePolicy(),
            ample),
        ErrorCode::NonFiniteInput);
  fails(innovationStatistics(Vector(1U, 7.0).view(), identity.view(), prior,
                             Matrix(1U, 1U, -1.0).view(), solvePolicy(), ample),
        ErrorCode::NotPositiveSemidefinite);
  const Scalar maximum = std::numeric_limits<Scalar>::max();
  const StateEstimate extreme{.state = Vector(1U, -maximum),
                              .covariance = Matrix(1U, 1U, 1.0)};
  fails(innovationStatistics(Vector(1U, maximum).view(), identity.view(),
                             extreme, Matrix(1U, 1U, 0.0).view(), solvePolicy(),
                             ample),
        ErrorCode::NonFiniteResult);
}

void stateSpaceValidatesShapesCovariancesFinitenessAndResources() {
  const StateEstimate prior{Vector(1U, 0.0), Matrix(1U, 1U, 1.0)};
  fails(stateSpacePredict(prior, Matrix(2U, 1U, 1.0).view(),
                          Vector(1U, 0.0).view(), Matrix(2U, 2U, 0.0).view(),
                          ample),
        ErrorCode::DimensionMismatch);
  fails(stateSpacePredict(prior, Matrix(1U, 1U, 1.0).view(),
                          Vector(1U, 0.0).view(), Matrix(1U, 1U, -1.0).view(),
                          ample),
        ErrorCode::NotPositiveSemidefinite);
  fails(stateSpacePredict(
            prior,
            Matrix(1U, 1U, std::numeric_limits<Scalar>::infinity()).view(),
            Vector(1U, 0.0).view(), Matrix(1U, 1U, 0.0).view(), ample),
        ErrorCode::NonFiniteInput);
  fails(
      stateSpacePredict(prior, Matrix(1U, 1U, 1.0).view(),
                        Vector(1U, 0.0).view(), Matrix(1U, 1U, 0.0).view(),
                        Limits{.elements = 1U, .bytes = 1U, .evaluations = 0U}),
      ErrorCode::ResourceLimit);
  fails(stateSpacePredict(StateEstimate{Vector(1U, 0.0), Matrix(1U, 1U, -1.0)},
                          Matrix(1U, 1U, 1.0).view(), Vector(1U, 0.0).view(),
                          Matrix(1U, 1U, 0.0).view(), ample),
        ErrorCode::NotPositiveSemidefinite);

  const Vector observation(1U, 2.0);
  fails(innovationUpdate(prior, observation.view(), Matrix(2U, 1U, 1.0).view(),
                         Matrix(1U, 1U, 1.0).view(), solvePolicy(), ample),
        ErrorCode::DimensionMismatch);
  fails(innovationUpdate(prior, observation.view(), Matrix(1U, 1U, 1.0).view(),
                         Matrix(1U, 1U, -1.0).view(), solvePolicy(), ample),
        ErrorCode::NotPositiveSemidefinite);
  fails(
      innovationUpdate(prior, observation.view(), Matrix(1U, 1U, 1.0).view(),
                       Matrix(1U, 1U, 1.0).view(), solvePolicy(),
                       Limits{.elements = 1U, .bytes = 1U, .evaluations = 0U}),
      ErrorCode::ResourceLimit);
  fails(innovationUpdate(
            prior, Vector(1U, std::numeric_limits<Scalar>::infinity()).view(),
            Matrix(1U, 1U, 1.0).view(), Matrix(1U, 1U, 1.0).view(),
            solvePolicy(), ample),
        ErrorCode::NonFiniteInput);
}

void stateSpaceRejectsFiniteInputsWithUnrepresentableResults() {
  const Scalar maximum = std::numeric_limits<Scalar>::max();
  const StateEstimate prior{Vector(1U, 2.0), Matrix(1U, 1U, 0.0)};
  fails(stateSpacePredict(prior, Matrix(1U, 1U, maximum).view(),
                          Vector(1U, 0.0).view(), Matrix(1U, 1U, 0.0).view(),
                          ample),
        ErrorCode::NonFiniteResult);

  const StateEstimate negativeMaximum{Vector(1U, -maximum),
                                      Matrix(1U, 1U, 1.0)};
  fails(innovationUpdate(negativeMaximum, Vector(1U, maximum).view(),
                         Matrix(1U, 1U, 1.0).view(), Matrix(1U, 1U, 1.0).view(),
                         solvePolicy(), ample),
        ErrorCode::NonFiniteResult);
}

} // namespace

int main() try {
  predictionMatchesScalarAndRectangularContracts();
  predictionPreservesDriftCrossCovarianceAndAddsProcessNoiseOnce();
  driftPredictionComposesAdjacentIntervals();
  predictionPreservesFiniteResultWhenUnscaledProductsOverflow();
  predictionSupportsZeroExtentStateAndOutput();
  innovationUpdateUsesJosephCovarianceAndPreservesDiagnostics();
  innovationUpdateAcceptsRoundoffAroundSingularJosephPosterior();
  innovationUpdateSupportsRedundantExactObservations();
  innovationUpdateHandlesMixedSupportAndRankZeroCases();
  innovationUpdateWithNoObservationsLeavesPriorUnchanged();
  innovationStatisticsMatchesNormalAndRedundantCases();
  innovationStatisticsHandlesSupportEmptyAndFailureCases();
  stateSpaceValidatesShapesCovariancesFinitenessAndResources();
  stateSpaceRejectsFiniteInputsWithUnrepresentableResults();
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
