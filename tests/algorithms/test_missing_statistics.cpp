#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <numbers>
#include <optional>
#include <statistics/MissingInternal.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/SampleView.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/statistics/EstimatorDiagnostics.hpp>
#include <vss/math/statistics/Missing.hpp>
#include <vss/math/statistics/Population.hpp>

using namespace vss::math;
using namespace vss::math::statistics;

namespace {

Matrix matrix(std::initializer_list<std::initializer_list<Scalar>> rows) {
  const Extent n = rows.size();
  const Extent d = n == 0U ? 0U : rows.begin()->size();
  Matrix result(n, d, 0.0);
  Extent i = 0U;
  for (const auto& row : rows) {
    VSS_CHECK(row.size() == d);
    Extent j = 0U;
    for (const Scalar value : row) {
      result.at(i, j++) = value;
    }
    ++i;
  }
  return result;
}

Limits ample() {
  return {.elements = std::numeric_limits<std::size_t>::max(),
          .bytes = std::numeric_limits<std::size_t>::max(),
          .evaluations = std::numeric_limits<std::uint64_t>::max()};
}

MissingPolicy selection(MissingMode mode) {
  return {.mode = mode,
          .policy = {},
          .minimum_support = 1U,
          .initial_mean = std::nullopt,
          .initial_covariance = std::nullopt};
}

void selectedSamplesPreserveMaskProvenance() {
  const Matrix values = matrix({{1.0, 1.0},
                                {3.0, std::numeric_limits<Scalar>::quiet_NaN()},
                                {5.0, 5.0}});
  const std::array<std::uint8_t, 6U> mask{1U, 1U, 1U, 0U, 1U, 1U};
  const SampleView x{
      .rows = values.view(), .observation_shape = {}, .valid = mask};

  // VSS-MATH-TRACEABILITY: C043 CASE-C043.sample-complete-rows
  const auto complete =
      sampleWithMissingPolicy(x, selection(MissingMode::complete_row), ample());
  VSS_CHECK(complete.hasValue());
  VSS_CHECK(complete.value().data.rows() == 2U);
  VSS_CHECK(complete.value().source_rows.view()[0U] == 0U);
  VSS_CHECK(complete.value().source_rows.view()[1U] == 2U);
  VSS_CHECK(complete.value().data.at(0U, 0U) == 1.0);
  VSS_CHECK(complete.value().data.at(0U, 1U) == 1.0);
  VSS_CHECK(complete.value().data.at(1U, 0U) == 5.0);
  VSS_CHECK(complete.value().data.at(1U, 1U) == 5.0);
  VSS_CHECK(complete.value().mask.view()[0U] == 1U);

  const auto pairwise =
      sampleWithMissingPolicy(x, selection(MissingMode::pairwise), ample());
  VSS_CHECK(pairwise.hasValue());
  VSS_CHECK(pairwise.value().data.rows() == 3U);
  VSS_CHECK(pairwise.value().data.at(1U, 1U) == 0.0);
  VSS_CHECK(pairwise.value().mask.view()[3U] == 0U);
  VSS_CHECK(pairwise.value().source_rows.view()[2U] == 2U);

  const auto reject =
      sampleWithMissingPolicy(x, selection(MissingMode::reject), ample());
  VSS_CHECK(!reject.hasValue());
  VSS_CHECK(reject.status().code() == ErrorCode::InvalidDomain);
  const auto emSelection =
      sampleWithMissingPolicy(x, selection(MissingMode::gaussian_em), ample());
  VSS_CHECK(!emSelection.hasValue());
  VSS_CHECK(emSelection.status().code() == ErrorCode::InvalidDomain);
}

void empiricalCovarianceModesRetainTheirSupportRules() {
  const Matrix values = matrix({{1.0, 1.0},
                                {3.0, std::numeric_limits<Scalar>::quiet_NaN()},
                                {5.0, 5.0}});
  const std::array<std::uint8_t, 6U> mask{1U, 1U, 1U, 0U, 1U, 1U};
  const SampleView x{
      .rows = values.view(), .observation_shape = {}, .valid = mask};
  auto completePolicy = selection(MissingMode::complete_row);
  completePolicy.minimum_support = 2U;
  // VSS-MATH-TRACEABILITY: C043 CASE-C043.covariance-complete-rows
  const auto complete = covarianceWithMissing(x, completePolicy, ample());
  VSS_CHECK(complete.hasValue());
  VSS_CHECK(std::abs(complete.value().value.at(0U, 0U) - 4.0) < 1.0e-12);
  VSS_CHECK(std::abs(complete.value().value.at(0U, 1U) - 4.0) < 1.0e-12);
  VSS_CHECK(std::abs(complete.value().value.at(1U, 0U) - 4.0) < 1.0e-12);
  VSS_CHECK(std::abs(complete.value().value.at(1U, 1U) - 4.0) < 1.0e-12);
  const Scalar determinant =
      complete.value().value.at(0U, 0U) * complete.value().value.at(1U, 1U) -
      complete.value().value.at(0U, 1U) * complete.value().value.at(1U, 0U);
  VSS_CHECK(determinant >= -1.0e-12);
  VSS_CHECK(complete.value().diagnostics.global.valid == 2U);

  const Matrix disjoint = matrix({{0.0, 0.0, 0.0},
                                  {1.0, 1.0, 0.0},
                                  {0.0, 0.0, 0.0},
                                  {1.0, 0.0, 1.0},
                                  {0.0, 0.0, 1.0},
                                  {0.0, 1.0, 0.0}});
  const std::array<std::uint8_t, 18U> disjointMask{
      1U, 1U, 0U, 1U, 1U, 0U, 1U, 0U, 1U, 1U, 0U, 1U, 0U, 1U, 1U, 0U, 1U, 1U};
  auto pairwisePolicy = selection(MissingMode::pairwise);
  pairwisePolicy.minimum_support = 2U;
  const auto pairwise =
      covarianceWithMissing(SampleView{.rows = disjoint.view(),
                                       .observation_shape = {},
                                       .valid = disjointMask},
                            pairwisePolicy, ample());
  VSS_CHECK(pairwise.hasValue());
  if (!pairwise) {
    return;
  }
  // Each pair uses its own observed rows. The diagonal supports are
  // {0,1,2,3}, {0,1,4,5}, {2,3,4,5}; off-diagonals use {0,1},
  // {2,3}, and {4,5}, respectively.
  // Pair-specific centering on those row sets gives these exact dyadic
  // covariances, including the negative final cross term.
  constexpr std::array<std::array<Scalar, 3U>, 3U> expectedCovariance{
      {{{0.25, 0.25, 0.25}}, {{0.25, 0.25, -0.25}}, {{0.25, -0.25, 0.25}}}};
  for (Index i = 0U; i < 3U; ++i) {
    for (Index j = 0U; j < 3U; ++j) {
      VSS_CHECK(pairwise.value().value.at(i, j) ==
                expectedCovariance.at(i).at(j));
    }
  }
  const auto& diagnostics = pairwise.value().diagnostics;
  const auto tuples = diagnostics.tuple_support.view();
  constexpr std::array<std::array<Index, 2U>, 6U> expectedTuples{
      {{{0U, 0U}}, {{0U, 1U}}, {{0U, 2U}}, {{1U, 1U}}, {{1U, 2U}}, {{2U, 2U}}}};
  constexpr std::array<Index, 6U> expectedCounts{4U, 2U, 2U, 4U, 2U, 4U};
  VSS_CHECK(tuples.size() == expectedTuples.size());
  if (tuples.size() == expectedTuples.size()) {
    for (Index i = 0U; i < tuples.size(); ++i) {
      const auto coordinates = tuples[i].coordinates.view();
      VSS_CHECK(coordinates.size() == 2U);
      if (coordinates.size() == 2U) {
        VSS_CHECK(coordinates[0U] == expectedTuples.at(i).at(0U));
        VSS_CHECK(coordinates[1U] == expectedTuples.at(i).at(1U));
      }
      const auto& support = tuples[i].support;
      VSS_CHECK(support.input == 6U);
      VSS_CHECK(support.valid == expectedCounts.at(i));
      VSS_CHECK(support.positive == expectedCounts.at(i));
      VSS_CHECK(support.weight_mass ==
                static_cast<Scalar>(expectedCounts.at(i)));
      VSS_CHECK(!support.frequency_mass.has_value());
    }
  }
  VSS_CHECK(!diagnostics.global.weight_mass.has_value());
  VSS_CHECK(!diagnostics.global.squared_weight_mass.has_value());
  VSS_CHECK(!diagnostics.global.effective_count.has_value());
  for (const auto& power : diagnostics.global.normalized_weight_powers) {
    VSS_CHECK(!power.has_value());
  }
  bool hasPsdWarning = false;
  for (const ErrorCode warning : pairwise.value().diagnostics.warnings.view()) {
    hasPsdWarning =
        hasPsdWarning || warning == ErrorCode::NotPositiveSemidefinite;
  }
  VSS_CHECK(hasPsdWarning);
  const auto validatedDiagnostics =
      validateEstimatorDiagnostics(pairwise.value().diagnostics);
  VSS_CHECK(validatedDiagnostics.hasValue());
  if (validatedDiagnostics) {
    bool warningPreserved = false;
    for (const ErrorCode warning :
         validatedDiagnostics.value().warnings.view()) {
      warningPreserved =
          warningPreserved || warning == ErrorCode::NotPositiveSemidefinite;
    }
    VSS_CHECK(warningPreserved);
  }

  const auto strict =
      covarianceWithMissing(x, selection(MissingMode::reject), ample());
  VSS_CHECK(!strict.hasValue());
  VSS_CHECK(strict.status().code() == ErrorCode::InvalidDomain);
}

void gaussianEmRequiresIdentifiableConvergedModel() {
  const Matrix values = matrix({{-1.0}, {1.0}});
  auto policy = selection(MissingMode::gaussian_em);
  policy.minimum_support = 2U;
  policy.initial_mean = Vector(1U, 2.0);
  policy.initial_covariance = matrix({{4.0}});
  policy.policy.iteration = {.abs = 1.0e-10,
                             .rel = 1.0e-10,
                             .max_iterations = 1U,
                             .max_evaluations = 100U,
                             .bracket = std::nullopt};
  const auto oneStep = covarianceWithMissing(
      SampleView{.rows = values.view(), .observation_shape = {}, .valid = {}},
      policy, ample());
  VSS_CHECK(!oneStep.hasValue());
  VSS_CHECK(oneStep.status().code() == ErrorCode::NoConvergence);

  // VSS-MATH-TRACEABILITY: C043 CASE-C043.em.stationarity-not-step-only
  policy.policy.iteration.max_iterations = 2U;
  const auto fitted = covarianceWithMissing(
      SampleView{.rows = values.view(), .observation_shape = {}, .valid = {}},
      policy, ample());
  VSS_CHECK(fitted.hasValue());
  VSS_CHECK(std::abs(fitted.value().value.at(0U, 0U) - 1.0) < 1.0e-9);
  VSS_CHECK(fitted.value().diagnostics.global.valid == 2U);

  const Matrix withEmptyRow =
      matrix({{-1.0}, {1.0}, {std::numeric_limits<Scalar>::quiet_NaN()}});
  const std::array<std::uint8_t, 3U> emptyRowMask{1U, 1U, 0U};
  const auto emptyRowFit =
      covarianceWithMissing(SampleView{.rows = withEmptyRow.view(),
                                       .observation_shape = {},
                                       .valid = emptyRowMask},
                            policy, ample());
  VSS_CHECK(emptyRowFit.hasValue());
  VSS_CHECK(std::abs(emptyRowFit.value().value.at(0U, 0U) -
                     fitted.value().value.at(0U, 0U)) < 1.0e-12);

  const Matrix separated = matrix({{1.0, 0.0}, {0.0, 2.0}});
  const std::array<std::uint8_t, 4U> separatedMask{1U, 0U, 0U, 1U};
  // VSS-MATH-TRACEABILITY: C043 CASE-C043.correlation-unidentifiable
  const Matrix independentCovariance = matrix({{1.0, 0.0}, {0.0, 1.0}});
  const Matrix correlatedCovariance = matrix({{1.0, 0.5}, {0.5, 1.0}});
  const auto observedLogLikelihood = [](ConstMatrixView covariance) {
    constexpr std::array<Scalar, 2U> observedValues{1.0, 2.0};
    Scalar likelihood = 0.0;
    for (Index coordinate = 0U; coordinate < observedValues.size();
         ++coordinate) {
      const Scalar variance = covariance.at(coordinate, coordinate);
      likelihood -= 0.5 * (std::log(2.0 * std::numbers::pi * variance) +
                           (observedValues.at(coordinate) *
                            observedValues.at(coordinate) / variance));
    }
    return likelihood;
  };
  VSS_CHECK(observedLogLikelihood(independentCovariance.view()) ==
            observedLogLikelihood(correlatedCovariance.view()));
  policy.initial_mean = Vector(2U, 0.0);
  policy.initial_covariance = matrix({{1.0, 0.0}, {0.0, 1.0}});
  const auto unidentifiable =
      covarianceWithMissing(SampleView{.rows = separated.view(),
                                       .observation_shape = {},
                                       .valid = separatedMask},
                            policy, ample());
  // An unidentifiable model is fatal and publishes no estimate, unlike
  // the defined pairwise covariance with its nonfatal PSD warning.
  VSS_CHECK(!unidentifiable.hasValue());
  VSS_CHECK(unidentifiable.status().code() == ErrorCode::RankDeficient);

  const Matrix connectedChain = matrix(
      {{1.0, 2.0, 0.0}, {0.0, 1.0, 3.0}, {2.0, 0.0, 0.0}, {0.0, 2.0, 1.0}});
  const std::array<std::uint8_t, 12U> chainMask{1U, 1U, 0U, 0U, 1U, 1U,
                                                1U, 1U, 0U, 0U, 1U, 1U};
  policy.initial_mean = Vector(3U, 0.0);
  policy.initial_covariance =
      matrix({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}});
  const auto chainUnidentifiable =
      covarianceWithMissing(SampleView{.rows = connectedChain.view(),
                                       .observation_shape = {},
                                       .valid = chainMask},
                            policy, ample());
  VSS_CHECK(!chainUnidentifiable.hasValue());
  VSS_CHECK(chainUnidentifiable.status().code() == ErrorCode::RankDeficient);

  const std::array<std::uint8_t, 4U> absentMask{1U, 0U, 1U, 0U};
  policy.initial_mean = Vector(
      std::array<Scalar, 2U>{0.0, std::numeric_limits<Scalar>::quiet_NaN()});
  policy.initial_covariance = matrix({{1.0, 0.0}, {0.0, 1.0}});
  // VSS-MATH-TRACEABILITY: C043 CASE-C043.em-whole-channel-absent
  const auto absent = covarianceWithMissing(SampleView{.rows = separated.view(),
                                                       .observation_shape = {},
                                                       .valid = absentMask},
                                            policy, ample());
  VSS_CHECK(!absent.hasValue());
  VSS_CHECK(absent.status().code() == ErrorCode::InsufficientSamples);

  policy.initial_mean = Vector(std::array<Scalar, 2U>{0.0, 1234.0});
  policy.initial_covariance = matrix({{1.0, 0.0}, {0.0, 16.0}});
  const auto absentWithDifferentInitialization =
      covarianceWithMissing(SampleView{.rows = separated.view(),
                                       .observation_shape = {},
                                       .valid = absentMask},
                            policy, ample());
  VSS_CHECK(!absentWithDifferentInitialization.hasValue());
  VSS_CHECK(absentWithDifferentInitialization.status().code() ==
            absent.status().code());
  policy.initial_mean = std::nullopt;
  policy.initial_covariance = std::nullopt;
  const auto absentBeforeInitialization =
      covarianceWithMissing(SampleView{.rows = separated.view(),
                                       .observation_shape = {},
                                       .valid = absentMask},
                            policy, ample());
  VSS_CHECK(!absentBeforeInitialization.hasValue());
  VSS_CHECK(absentBeforeInitialization.status().code() ==
            ErrorCode::InsufficientSamples);

  policy.initial_mean = Vector(1U, 0.0);
  policy.initial_covariance = matrix({{1.0}});
  // VSS-MATH-TRACEABILITY: C043 CASE-C043.em.evaluation-budget
  Limits zeroEvaluations = ample();
  zeroEvaluations.evaluations = 0U;
  const auto zeroBudget = covarianceWithMissing(
      SampleView{.rows = values.view(), .observation_shape = {}, .valid = {}},
      policy, zeroEvaluations);
  VSS_CHECK(!zeroBudget.hasValue());
  VSS_CHECK(zeroBudget.status().code() == ErrorCode::ResourceLimit);
  Limits capped = ample();
  capped.evaluations = 1U;
  const auto exhausted = covarianceWithMissing(
      SampleView{.rows = values.view(), .observation_shape = {}, .valid = {}},
      policy, capped);
  VSS_CHECK(!exhausted.hasValue());
  VSS_CHECK(exhausted.status().code() == ErrorCode::ResourceLimit);
}

void gaussianEmStepMatchesIndependentLikelihoodAndScoreReferences() {
  const Matrix values = matrix({{-1.0}, {1.0}});
  auto policy = selection(MissingMode::gaussian_em);
  policy.minimum_support = 2U;
  policy.initial_mean = Vector(1U, 2.0);
  policy.initial_covariance = matrix({{4.0}});
  policy.policy.iteration = {.abs = 1.0e-12,
                             .rel = 1.0e-12,
                             .max_iterations = 1U,
                             .max_evaluations = 100U,
                             .bracket = std::nullopt};
  const SampleView sample{
      .rows = values.view(), .observation_shape = {}, .valid = {}};
  const auto step = detail::inspectGaussianEmStep(sample, policy, ample());
  VSS_CHECK(step.hasValue());
  if (!step) {
    return;
  }
  VSS_CHECK(std::abs(step.value().mean.at(0U)) <= 1.0e-12);
  VSS_CHECK(std::abs(step.value().covariance.at(0U, 0U) - 1.0) <= 1.0e-12);
  const Scalar expectedGain = std::log(4.0) + 0.25;
  VSS_CHECK(std::abs((step.value().log_likelihood_after -
                      step.value().log_likelihood_before) -
                     expectedGain) <= 1.0e-12);
  VSS_CHECK(step.value().effective_rows == 2U);
  VSS_CHECK(step.value().mean_score_norm <= 1.0e-12);
  VSS_CHECK(step.value().covariance_score_norm <= 1.0e-12);
  VSS_CHECK(step.value().evaluations == 8U);

  const long double optimum =
      -std::log(2.0L * std::numbers::pi_v<long double>) - 1.0L;
  const long double candidateVarianceFour = optimum - (std::log(4.0L) - 0.75L);
  VSS_CHECK(std::abs((candidateVarianceFour - optimum) +
                     (std::log(4.0L) - 0.75L)) <= 1.0e-18L);
  VSS_CHECK(!detail::gaussianEmLikelihoodNondecreasing(
      optimum, candidateVarianceFour, 1.0e-12, 1.0e-12));
}

} // namespace

int main() try {
  selectedSamplesPreserveMaskProvenance();
  empiricalCovarianceModesRetainTheirSupportRules();
  gaussianEmRequiresIdentifiableConvergedModel();
  gaussianEmStepMatchesIndependentLikelihoodAndScoreReferences();
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
