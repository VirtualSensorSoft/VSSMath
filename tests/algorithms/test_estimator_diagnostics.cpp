#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/SampleView.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/covariance/PropagationResult.hpp>
#include <vss/math/linear/LU.hpp>
#include <vss/math/statistics/EstimatorDiagnostics.hpp>
#include <vss/math/statistics/Missing.hpp>
#include <vss/math/statistics/Moments.hpp>
#include <vss/math/statistics/Population.hpp>
#include <vss/math/statistics/Weighted.hpp>

using namespace vss::math;
using namespace vss::math::statistics;

namespace {

EstimatorDiagnostics diagnosticsWith(Support support) {
  return EstimatorDiagnostics{.estimand = Estimand::observed,
                              .weight = WeightRule::empirical,
                              .center = CenterRule::estimated,
                              .approximation = Approximation::exact,
                              .global = support,
                              .coordinate_support = {},
                              .tuple_support = {},
                              .reciprocal_condition = std::nullopt,
                              .numerical_error = std::nullopt,
                              .sampling_error = std::nullopt,
                              .rank = std::nullopt,
                              .algorithm = "weighted covariance",
                              .premises = "empirical row weights",
                              .warnings = {}};
}

Support unweightedSupport(Index count) {
  const auto n = static_cast<Scalar>(count);
  return Support{
      .input = count,
      .valid = count,
      .positive = count,
      .frequency_mass = std::nullopt,
      .weight_mass = n,
      .normalized_weight_powers =
          count == 0U
              ? std::array<std::optional<Scalar>, 3U>{}
              : std::array<std::optional<Scalar>, 3U>{1.0 / n, 1.0 / (n * n),
                                                      1.0 / (n * n * n)},
      .effective_count = count == 0U ? std::nullopt : std::optional<Scalar>{n},
      .degrees_of_freedom = std::nullopt,
      .squared_weight_mass = n};
}

void diagnosticsValidatorAcceptsExactWeightSupportAndOptionalFields() {
  const Support support{
      .input = 3U,
      .valid = 3U,
      .positive = 2U,
      .frequency_mass = std::nullopt,
      .weight_mass = 3.0,
      .normalized_weight_powers = {5.0 / 9.0, 1.0 / 3.0, 17.0 / 81.0},
      .effective_count = 9.0 / 5.0,
      .degrees_of_freedom = std::nullopt,
      .squared_weight_mass = 5.0};
  auto diagnostics = diagnosticsWith(support);
  diagnostics.reciprocal_condition = 0.5;
  diagnostics.rank = 2U;
  diagnostics.numerical_error = 1.0e-12;
  diagnostics.sampling_error = 0.1;
  diagnostics.premises = "empirical weights under a calibrated sampling model";
  const auto result = validateEstimatorDiagnostics(diagnostics);
  VSS_CHECK(result.hasValue());
  VSS_CHECK(result.value().global.normalized_weight_powers[0] == 5.0 / 9.0);
  VSS_CHECK(result.value().global.normalized_weight_powers[1] == 1.0 / 3.0);
  VSS_CHECK(result.value().global.normalized_weight_powers[2] == 17.0 / 81.0);
  VSS_CHECK(result.value().estimand == diagnostics.estimand);
  VSS_CHECK(result.value().weight == diagnostics.weight);
  VSS_CHECK(result.value().center == diagnostics.center);
  VSS_CHECK(result.value().approximation == diagnostics.approximation);
  VSS_CHECK(result.value().reciprocal_condition == 0.5);
  VSS_CHECK(result.value().rank == 2U);
  VSS_CHECK(result.value().numerical_error == 1.0e-12);
  VSS_CHECK(result.value().sampling_error == 0.1);
  VSS_CHECK(result.value().algorithm == diagnostics.algorithm);
  VSS_CHECK(result.value().premises == diagnostics.premises);
  VSS_CHECK(result.value().warnings.view().empty());

  auto unsupportedSampling = diagnosticsWith(support);
  unsupportedSampling.sampling_error = 0.1;
  unsupportedSampling.premises =
      "dependent observations; calibration is not provided";
  const auto unsupportedResult =
      validateEstimatorDiagnostics(unsupportedSampling);
  VSS_CHECK(!unsupportedResult.hasValue());

  auto absent = diagnosticsWith(unweightedSupport(3U));
  const auto absentResult = validateEstimatorDiagnostics(absent);
  VSS_CHECK(absentResult.hasValue());
  if (absentResult) {
    VSS_CHECK(!absentResult.value().reciprocal_condition.has_value());
    VSS_CHECK(!absentResult.value().rank.has_value());
    VSS_CHECK(!absentResult.value().numerical_error.has_value());
    VSS_CHECK(!absentResult.value().sampling_error.has_value());
    VSS_CHECK(absentResult.value().warnings.view().empty());
  }
}

void diagnosticsValidatorRejectsContradictoryAndFatalRecords() {
  auto badCounts = diagnosticsWith(unweightedSupport(2U));
  badCounts.global.valid = 3U;
  const auto counts = validateEstimatorDiagnostics(badCounts);
  VSS_CHECK(!counts.hasValue());
  VSS_CHECK(counts.status().code() == ErrorCode::InvalidDomain);

  auto badPowers = diagnosticsWith(unweightedSupport(3U));
  badPowers.global.normalized_weight_powers = {0.4, 0.5, 0.2};
  const auto powers = validateEstimatorDiagnostics(badPowers);
  VSS_CHECK(!powers.hasValue());
  VSS_CHECK(powers.status().code() == ErrorCode::InvalidDomain);

  auto badDof = diagnosticsWith(unweightedSupport(3U));
  badDof.weight = WeightRule::unweighted;
  badDof.algorithm = "unweighted iid covariance";
  badDof.premises = "independent identically distributed rows";
  badDof.global.degrees_of_freedom = 3.0;
  const auto dof = validateEstimatorDiagnostics(badDof);
  VSS_CHECK(!dof.hasValue());
  VSS_CHECK(dof.status().code() == ErrorCode::InvalidDomain);

  auto badCondition = diagnosticsWith(unweightedSupport(3U));
  badCondition.rank = 2U;
  badCondition.reciprocal_condition = 1.01;
  const auto condition = validateEstimatorDiagnostics(badCondition);
  VSS_CHECK(!condition.hasValue());

  auto missingRank = diagnosticsWith(unweightedSupport(3U));
  missingRank.reciprocal_condition = 0.5;
  const auto conditionWithoutRank = validateEstimatorDiagnostics(missingRank);
  VSS_CHECK(!conditionWithoutRank.hasValue());

  auto missingPremises = diagnosticsWith(unweightedSupport(3U));
  missingPremises.premises.clear();
  const auto premises = validateEstimatorDiagnostics(missingPremises);
  VSS_CHECK(!premises.hasValue());
  VSS_CHECK(premises.status().code() == ErrorCode::InvalidDomain);

  auto badError = diagnosticsWith(unweightedSupport(3U));
  badError.numerical_error = -1.0;
  const auto error = validateEstimatorDiagnostics(badError);
  VSS_CHECK(!error.hasValue());

  auto fatalWarning = diagnosticsWith(unweightedSupport(3U));
  const std::array<ErrorCode, 1U> singular{ErrorCode::Singular};
  fatalWarning.warnings =
      Array<ErrorCode>::copy(singular,
                             {.elements = 4U, .bytes = 64U, .evaluations = 0U})
          .value();
  const auto warning = validateEstimatorDiagnostics(fatalWarning);
  VSS_CHECK(!warning.hasValue());
  VSS_CHECK(warning.status().code() == ErrorCode::InvalidDomain);
}

void diagnosticsDistinguishWarningsFromSingularFailure() {
  constexpr Limits limits{16U, 1024U, 0U};
  auto diagnostics = diagnosticsWith(unweightedSupport(3U));
  diagnostics.approximation = Approximation::first_order;
  const std::array<ErrorCode, 1U> warnings{ErrorCode::IllConditioned};
  const auto ownedWarnings = Array<ErrorCode>::copy(warnings, limits);
  VSS_CHECK(ownedWarnings.hasValue());
  diagnostics.warnings = ownedWarnings.value();
  const auto validated = validateEstimatorDiagnostics(diagnostics);
  VSS_CHECK(validated.hasValue());
  if (validated) {
    const auto preserved = validated.value().warnings.view();
    VSS_CHECK(preserved.size() == 1U);
    VSS_CHECK(preserved[0U] == ErrorCode::IllConditioned);
    VSS_CHECK(validated.value().approximation == Approximation::first_order);
  }

  Matrix singular(2U, 2U, 1.0);
  const auto factor = linear::factorizeLU(singular.view());
  VSS_CHECK(factor.hasValue());
  if (!factor) {
    return;
  }
  VSS_CHECK(factor.value().isSingular());
  const Vector rhs(2U, 1.0);
  const auto solved = factor.value().solve(rhs.view());
  VSS_CHECK(!solved.hasValue());
  VSS_CHECK(solved.status().code() == ErrorCode::Singular);

  const std::array<ErrorCode, 1U> fatal{ErrorCode::Singular};
  const auto ownedFatal = Array<ErrorCode>::copy(fatal, limits);
  VSS_CHECK(ownedFatal.hasValue());
  diagnostics.warnings = ownedFatal.value();
  const auto rejected = validateEstimatorDiagnostics(diagnostics);
  VSS_CHECK(!rejected.hasValue());
  VSS_CHECK(rejected.status().code() == ErrorCode::InvalidDomain);
}

void diagnosticsValidateConditionCountsAndErrorEvidence() {
  auto support = unweightedSupport(3U);
  support.degrees_of_freedom = 2.0;
  auto diagnostics = diagnosticsWith(support);
  diagnostics.weight = WeightRule::unweighted;
  diagnostics.algorithm = "iid covariance";
  diagnostics.premises = "independent identically distributed rows";
  const auto accepted = validateEstimatorDiagnostics(diagnostics);
  VSS_CHECK(accepted);
  if (accepted) {
    VSS_CHECK(accepted.value().global.degrees_of_freedom == 2.0);
    VSS_CHECK(!accepted.value().rank && !accepted.value().reciprocal_condition);
    VSS_CHECK(accepted.value().estimand == diagnostics.estimand);
    VSS_CHECK(accepted.value().weight == diagnostics.weight);
    VSS_CHECK(accepted.value().center == diagnostics.center);
    VSS_CHECK(accepted.value().algorithm == diagnostics.algorithm);
    VSS_CHECK(accepted.value().premises == diagnostics.premises);
  }
  auto invalid = diagnostics;
  invalid.global.degrees_of_freedom = 3.0;
  const auto badCount = validateEstimatorDiagnostics(invalid);
  VSS_CHECK(!badCount && badCount.status().code() == ErrorCode::InvalidDomain);
  diagnostics.rank = 2U;
  for (const Scalar condition : {0.0, 0.5, 1.0, 1.01}) {
    diagnostics.reciprocal_condition = condition;
    const auto checked = validateEstimatorDiagnostics(diagnostics);
    if (condition <= 1.0) {
      VSS_CHECK(checked && checked.value().reciprocal_condition == condition &&
                checked.value().rank == 2U);
    } else {
      VSS_CHECK(!checked &&
                checked.status().code() == ErrorCode::InvalidDomain);
    }
  }
  diagnostics.reciprocal_condition.reset();
  diagnostics.rank.reset();
  diagnostics.numerical_error = 1e-8;
  diagnostics.sampling_error = 0.1;
  DiagnosticErrorEvidence evidence{.norm = DiagnosticNorm::absolute_scalar,
                                   .result_units = "m",
                                   .calibration = SamplingCalibration::analytic,
                                   .model = "iid Gaussian",
                                   .calibration_method = "analytic variance"};
  const auto withEvidence = validateEstimatorDiagnostics(diagnostics, evidence);
  VSS_CHECK(withEvidence && withEvidence.value().numerical_error == 1e-8 &&
            withEvidence.value().sampling_error == 0.1);
  evidence.result_units.clear();
  const auto noUnits = validateEstimatorDiagnostics(diagnostics, evidence);
  VSS_CHECK(!noUnits && noUnits.status().code() == ErrorCode::InvalidDomain);
  evidence.result_units = "m";
  evidence.calibration = SamplingCalibration::unavailable;
  const auto noCalibration =
      validateEstimatorDiagnostics(diagnostics, evidence);
  VSS_CHECK(!noCalibration &&
            noCalibration.status().code() == ErrorCode::InvalidDomain);
}

void diagnosticsValidatorRequiresSortedUniqueTupleSupport() {
  auto diagnostics = diagnosticsWith(unweightedSupport(4U));
  const std::array<Index, 2U> firstCoordinates{0U, 1U};
  const std::array<Index, 2U> secondCoordinates{1U, 2U};
  const std::array<TupleSupport, 2U> ordered{
      {{.coordinates = Array<Index>::copy(
                           firstCoordinates,
                           {.elements = 4U, .bytes = 64U, .evaluations = 0U})
                           .value(),
        .support = unweightedSupport(3U)},
       {.coordinates = Array<Index>::copy(
                           secondCoordinates,
                           {.elements = 4U, .bytes = 64U, .evaluations = 0U})
                           .value(),
        .support = unweightedSupport(2U)}}};
  diagnostics.tuple_support =
      Array<TupleSupport>::copy(
          ordered, {.elements = 8U, .bytes = 1024U, .evaluations = 0U})
          .value();
  VSS_CHECK(validateEstimatorDiagnostics(diagnostics).hasValue());
  const auto tupleView = diagnostics.tuple_support.view();
  const std::array<TupleSupport, 2U> reversed{tupleView[1U], tupleView[0U]};
  diagnostics.tuple_support =
      Array<TupleSupport>::copy(
          reversed, {.elements = 8U, .bytes = 1024U, .evaluations = 0U})
          .value();
  const auto unsorted = validateEstimatorDiagnostics(diagnostics);
  VSS_CHECK(!unsorted.hasValue());
}

MomentRequest firstComponentMoment() {
  return MomentRequest{.orders = 0x01U,
                       .representation = MomentRepresentation::component,
                       .selected = {},
                       .contraction = {}};
}

void extremeFiniteWeightsKeepNormalizedPowersWhenRawMassOverflows() {
  Matrix values(2U, 1U);
  values.at(0U, 0U) = 1.0;
  values.at(1U, 0U) = 3.0;
  const std::array<Scalar, 2U> rawWeights{std::numeric_limits<Scalar>::max(),
                                          std::numeric_limits<Scalar>::max()};
  const auto view = ConstVectorView::create(rawWeights, 2U);
  VSS_CHECK(view.hasValue());
  if (!view) {
    return;
  }
  const WeightSpec weights{.rule = WeightRule::empirical,
                           .rowWeights = view.value(),
                           .componentWeights = std::nullopt,
                           .frequencyCounts = {}};
  const auto result = weightedMean(
      SampleView{.rows = values.view(), .observation_shape = {}, .valid = {}},
      weights, Limits{.elements = 128U, .bytes = 16384U, .evaluations = 0U});
  VSS_CHECK(result.hasValue());
  if (result) {
    const Support& support = result.value().diagnostics.global;
    VSS_CHECK(!support.weight_mass.has_value());
    VSS_CHECK(!support.squared_weight_mass.has_value());
    VSS_CHECK(support.normalized_weight_powers[0] == 0.5);
    VSS_CHECK(support.normalized_weight_powers[1] == 0.25);
    VSS_CHECK(support.normalized_weight_powers[2] == 0.125);
    VSS_CHECK(support.effective_count == 2.0);
    VSS_CHECK(result.value().diagnostics.premises.find("unrepresentable") !=
              std::string::npos);
  }
}

void computedWeightedSupportMatchesIndependentReference() {
  Matrix values(3U, 1U);
  values.at(0U, 0U) = 1.0;
  values.at(1U, 0U) = 4.0;
  values.at(2U, 0U) = 100.0;
  const std::array<Scalar, 3U> rawWeights{1.0, 2.0, 0.0};
  const WeightSpec weights{.rule = WeightRule::empirical,
                           .rowWeights =
                               ConstVectorView::create(rawWeights, 3U).value(),
                           .componentWeights = std::nullopt,
                           .frequencyCounts = {}};
  const auto estimate = weightedMean(
      SampleView{.rows = values.view(), .observation_shape = {}, .valid = {}},
      weights, Limits{.elements = 128U, .bytes = 16384U, .evaluations = 0U});
  VSS_CHECK(estimate.hasValue());
  if (!estimate) {
    return;
  }
  VSS_CHECK(estimate.value().value.at(0U) == 3.0);
  const Support& global = estimate.value().diagnostics.global;
  VSS_CHECK(global.input == 3U);
  VSS_CHECK(global.valid == 3U);
  VSS_CHECK(global.positive == 2U);
  VSS_CHECK(global.weight_mass == 3.0);
  VSS_CHECK(global.squared_weight_mass == 5.0);
  const Support& support =
      estimate.value().diagnostics.coordinate_support.view()[0U];
  VSS_CHECK(support.input == 3U);
  VSS_CHECK(support.valid == 3U);
  VSS_CHECK(support.positive == 2U);
  VSS_CHECK(support.weight_mass == 3.0);
  VSS_CHECK(support.squared_weight_mass == 5.0);
  VSS_CHECK(support.normalized_weight_powers[0] == 5.0 / 9.0);
  VSS_CHECK(support.normalized_weight_powers[1] == 1.0 / 3.0);
  VSS_CHECK(support.normalized_weight_powers[2] == 17.0 / 81.0);
  VSS_CHECK(support.effective_count.has_value());
  if (support.effective_count.has_value()) {
    VSS_CHECK(std::abs(*support.effective_count - 9.0 / 5.0) < 1.0e-14);
  }
  VSS_CHECK(!support.degrees_of_freedom.has_value());
  VSS_CHECK(!estimate.value().diagnostics.reciprocal_condition.has_value());
  VSS_CHECK(!estimate.value().diagnostics.rank.has_value());
  VSS_CHECK(!estimate.value().diagnostics.numerical_error.has_value());
  VSS_CHECK(!estimate.value().diagnostics.sampling_error.has_value());
}

void unweightedEstimatedCenterCovarianceReportsDegreesOfFreedom() {
  Matrix values(3U, 1U);
  values.at(0U, 0U) = 1.0;
  values.at(1U, 0U) = 2.0;
  values.at(2U, 0U) = 4.0;
  const CenterSpec center{.rule = CenterRule::estimated,
                          .center = std::nullopt};
  const PopulationPolicy policy{.normalization = VarianceMode::iid_sample,
                                .missingness = MissingMode::complete_row,
                                .estimand = Estimand::observed};
  const auto estimate = covarianceMatrix(
      SampleView{.rows = values.view(), .observation_shape = {}, .valid = {}},
      center, policy,
      Limits{.elements = 128U, .bytes = 16384U, .evaluations = 0U});
  VSS_CHECK(estimate.hasValue());
  if (estimate) {
    VSS_CHECK(estimate.value().diagnostics.global.valid == 3U);
    VSS_CHECK(estimate.value().diagnostics.center == CenterRule::estimated);
    VSS_CHECK(estimate.value().diagnostics.global.degrees_of_freedom == 2.0);
    VSS_CHECK(
        validateEstimatorDiagnostics(estimate.value().diagnostics).hasValue());
  }
}

void pairwiseDiagnosticsDescribeOnlyActualTupleSupport() {
  Matrix values(5U, 3U);
  values.at(0U, 0U) = 1.0;
  values.at(0U, 1U) = 2.0;
  values.at(1U, 0U) = 3.0;
  values.at(1U, 2U) = 6.0;
  values.at(2U, 1U) = 4.0;
  values.at(2U, 2U) = 7.0;
  values.at(3U, 0U) = 9.0;
  values.at(3U, 1U) = 10.0;
  values.at(3U, 2U) = 11.0;
  values.at(4U, 0U) = 13.0;
  const std::array<std::uint8_t, 15U> validity{1U, 1U, 0U, 1U, 0U, 1U, 0U, 1U,
                                               1U, 1U, 1U, 1U, 1U, 0U, 0U};
  const MissingPolicy policy{.mode = MissingMode::pairwise,
                             .policy = {},
                             .minimum_support = 2U,
                             .initial_mean = std::nullopt,
                             .initial_covariance = std::nullopt};
  const auto estimate = covarianceWithMissing(
      SampleView{
          .rows = values.view(), .observation_shape = {}, .valid = validity},
      policy, Limits{.elements = 512U, .bytes = 65536U, .evaluations = 0U});
  VSS_CHECK(estimate.hasValue());
  if (!estimate) {
    return;
  }

  const auto& diagnostics = estimate.value().diagnostics;
  const auto tuples = diagnostics.tuple_support.view();
  struct ExpectedPair final {
    Index first;
    Index second;
    Index support;
  };
  const std::array<ExpectedPair, 6U> expectedTuples{{{0U, 0U, 4U},
                                                     {0U, 1U, 2U},
                                                     {0U, 2U, 2U},
                                                     {1U, 1U, 3U},
                                                     {1U, 2U, 2U},
                                                     {2U, 2U, 3U}}};
  VSS_CHECK(tuples.size() == expectedTuples.size());
  if (tuples.size() == expectedTuples.size()) {
    auto tuple = tuples.begin();
    for (const ExpectedPair& expected : expectedTuples) {
      const auto& coordinates = tuple->coordinates.view();
      VSS_CHECK(coordinates.size() == 2U);
      if (coordinates.size() == 2U) {
        VSS_CHECK(coordinates[0U] == expected.first);
        VSS_CHECK(coordinates[1U] == expected.second);
      }
      const Support& support = tuple->support;
      VSS_CHECK(support.input == 5U);
      VSS_CHECK(support.valid == expected.support);
      VSS_CHECK(support.positive == expected.support);
      VSS_CHECK(support.weight_mass == static_cast<Scalar>(expected.support));
      ++tuple;
    }
  }
  VSS_CHECK(!diagnostics.global.weight_mass.has_value());
  VSS_CHECK(!diagnostics.global.squared_weight_mass.has_value());
  VSS_CHECK(!diagnostics.global.effective_count.has_value());
  for (const auto& power : diagnostics.global.normalized_weight_powers) {
    VSS_CHECK(!power.has_value());
  }
  const auto checked = validateEstimatorDiagnostics(diagnostics);
  VSS_CHECK(checked.hasValue());
  if (checked) {
    VSS_CHECK(checked.value().warnings.view().size() ==
              diagnostics.warnings.view().size());
  }
}

void frequencyDiagnosticsDistinguishPhysicalRowsAndReplications() {
  Matrix values(3U, 1U);
  values.at(0U, 0U) = 1.0;
  values.at(1U, 0U) = 2.0;
  values.at(2U, 0U) = 4.0;
  const std::array<std::uint64_t, 3U> counts{1U, 2U, 0U};
  const auto estimate = frequencyWeightedCovariance(
      SampleView{.rows = values.view(), .observation_shape = {}, .valid = {}},
      counts, VarianceMode::empirical,
      Limits{.elements = 256U, .bytes = 32768U, .evaluations = 0U});
  VSS_CHECK(estimate.hasValue());
  if (estimate) {
    const Support& support = estimate.value().diagnostics.global;
    VSS_CHECK(support.input == 3U && support.valid == 3U &&
              support.positive == 2U);
    VSS_CHECK(support.frequency_mass == 3U);
    VSS_CHECK(support.weight_mass == 3.0);
    VSS_CHECK(support.squared_weight_mass == 5.0);
    VSS_CHECK(support.effective_count == 3.0);
    VSS_CHECK(support.normalized_weight_powers[0] == 1.0 / 3.0);
    VSS_CHECK(support.normalized_weight_powers[1] == 1.0 / 9.0);
    VSS_CHECK(support.normalized_weight_powers[2] == 1.0 / 27.0);
  }
}

void groupedStatisticsKeepsEachGroupsWeightsAndSupportSeparate() {
  Matrix values(4U, 1U);
  values.at(0U, 0U) = 1.0;
  values.at(1U, 0U) = 2.0;
  values.at(2U, 0U) = 4.0;
  values.at(3U, 0U) = 8.0;
  const std::array<Index, 4U> groupIds{8U, 3U, 8U, 3U};
  const std::array<Scalar, 4U> weights{1.0, 1.0, 2.0, 3.0};
  const WeightSpec weightSpec{.rule = WeightRule::empirical,
                              .rowWeights =
                                  ConstVectorView::create(weights, 4U).value(),
                              .componentWeights = std::nullopt,
                              .frequencyCounts = {}};
  const auto result = groupedStatistics(
      SampleView{.rows = values.view(), .observation_shape = {}, .valid = {}},
      groupIds, weightSpec, firstComponentMoment(),
      Limits{.elements = 256U, .bytes = 32768U, .evaluations = 0U});
  VSS_CHECK(result.hasValue());
  VSS_CHECK(result.value().value.size() == 2U);
  VSS_CHECK(result.value().value.at(0U) == 6.5);
  VSS_CHECK(result.value().value.at(1U) == 3.0);
  VSS_CHECK(!result.value().diagnostics.global.weight_mass.has_value());
  VSS_CHECK(result.value().diagnostics.coordinate_support.view().size() == 2U);
  const auto supports = result.value().diagnostics.coordinate_support.view();
  VSS_CHECK(supports[0].input == 2U && supports[0].valid == 2U);
  VSS_CHECK(supports[0].weight_mass == 4.0);
  VSS_CHECK(supports[1].input == 2U && supports[1].valid == 2U);
  VSS_CHECK(supports[1].weight_mass == 3.0);
}

void groupedStatisticsMapsComponentSupportToFlattenedCoordinates() {
  Matrix values(2U, 2U);
  values.at(0U, 0U) = 1.0;
  values.at(0U, 1U) = 10.0;
  values.at(1U, 0U) = 3.0;
  values.at(1U, 1U) = 20.0;
  Matrix componentWeights(2U, 2U);
  componentWeights.at(0U, 0U) = 1.0;
  componentWeights.at(0U, 1U) = 3.0;
  componentWeights.at(1U, 0U) = 1.0;
  componentWeights.at(1U, 1U) = 1.0;
  const std::array<Index, 2U> groupIds{7U, 7U};
  const std::array<Index, 1U> shape{2U};
  const WeightSpec weights{.rule = WeightRule::componentwise,
                           .rowWeights = std::nullopt,
                           .componentWeights = componentWeights.view(),
                           .frequencyCounts = {}};
  const auto result = groupedStatistics(
      SampleView{
          .rows = values.view(), .observation_shape = shape, .valid = {}},
      groupIds, weights, firstComponentMoment(),
      Limits{.elements = 256U, .bytes = 32768U, .evaluations = 0U});
  VSS_CHECK(result.hasValue());
  if (result) {
    VSS_CHECK(result.value().value.size() == 2U);
    VSS_CHECK(result.value().value.at(0U) == 2.0);
    VSS_CHECK(result.value().value.at(1U) == 12.5);
    const auto support = result.value().diagnostics.coordinate_support.view();
    VSS_CHECK(support.size() == 2U);
    VSS_CHECK(support[0].weight_mass == 2.0);
    VSS_CHECK(support[1].weight_mass == 4.0);
  }
}

void groupedStatisticsCountsCandidatesAndFailsEmptySupport() {
  Matrix values(3U, 1U);
  values.at(0U, 0U) = 2.0;
  values.at(1U, 0U) = 4.0;
  values.at(2U, 0U) = 8.0;
  const std::array<Index, 3U> groupIds{1U, 1U, 2U};
  const std::array<std::uint8_t, 3U> valid{1U, 0U, 0U};
  const WeightSpec weights{.rule = WeightRule::unweighted,
                           .rowWeights = std::nullopt,
                           .componentWeights = std::nullopt,
                           .frequencyCounts = {}};
  const auto result = groupedStatistics(
      SampleView{
          .rows = values.view(), .observation_shape = {}, .valid = valid},
      groupIds, weights, firstComponentMoment(),
      Limits{.elements = 256U, .bytes = 32768U, .evaluations = 0U});
  VSS_CHECK(!result.hasValue());
  VSS_CHECK(result.status().code() == ErrorCode::InsufficientSamples);

  const std::array<Index, 2U> wrongIds{1U, 1U};
  const auto mismatch = groupedStatistics(
      SampleView{.rows = values.view(), .observation_shape = {}, .valid = {}},
      wrongIds, weights, firstComponentMoment(),
      Limits{.elements = 256U, .bytes = 32768U, .evaluations = 0U});
  VSS_CHECK(!mismatch.hasValue());
  VSS_CHECK(mismatch.status().code() == ErrorCode::DimensionMismatch);
}

} // namespace

template <class Enum> Enum invalidEvidenceEnum() {
  volatile const std::uint8_t rawValue = 255U;
  // Deliberately test validation of an unknown enumerator.
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  return static_cast<Enum>(rawValue);
}

void strictCalibrationEvidence() {
  auto d = diagnosticsWith(unweightedSupport(4U));
  d.premises = "independent normal observations";
  const Scalar sigma = 4.0;
  d.numerical_error = 0.0;
  d.sampling_error = sigma / std::sqrt(4.0);
  DiagnosticErrorEvidence evidence{.norm = DiagnosticNorm::absolute_scalar,
                                   .result_units = "m",
                                   .calibration = SamplingCalibration::analytic,
                                   .model = "independent normal",
                                   .calibration_method = "sigma/sqrt(n)"};
  auto result = validateEstimatorDiagnostics(d, evidence);
  VSS_CHECK(result.hasValue());
  if (result) {
    VSS_CHECK(result.value().sampling_error == 2.0);
    d.algorithm = "modified after validation";
    VSS_CHECK(result.value().algorithm != d.algorithm);
  }
  // Independent analytic producer: a mean of four identical observations
  // is exactly representable; known independent sigma gives sigma/sqrt(n).
  const auto produce = [&](Scalar scale) {
    auto output = diagnosticsWith(unweightedSupport(4U));
    const std::array<Scalar, 4> observations{2.0 * scale, 2.0 * scale,
                                             2.0 * scale, 2.0 * scale};
    Scalar mean = 0.0;
    for (const Scalar x : observations) {
      mean += x / 4.0;
    }
    VSS_CHECK(mean == 2.0 * scale);
    output.numerical_error = 0.0;
    output.sampling_error = (sigma * scale) / std::sqrt(4.0);
    return validateEstimatorDiagnostics(output, evidence);
  };
  const auto original = produce(1.0);
  const auto scaled = produce(8.0);
  VSS_CHECK(original.hasValue() && scaled.hasValue());
  if (original && scaled) {
    const auto& a = original.value();
    const auto& b = scaled.value();
    VSS_CHECK(a.numerical_error.has_value() && b.numerical_error.has_value());
    VSS_CHECK(a.sampling_error.has_value() && b.sampling_error.has_value());
    VSS_CHECK(b.numerical_error.value_or(-1.0) ==
              8.0 * a.numerical_error.value_or(-1.0));
    VSS_CHECK(b.sampling_error.value_or(-1.0) ==
              8.0 * a.sampling_error.value_or(-1.0));
  }
  evidence.calibration = SamplingCalibration::unavailable;
  for (const auto* premise :
       {"model", "IID", "no calibrated model or IID assumption",
        "arbitrary prose"}) {
    d.premises = premise;
    VSS_CHECK(!validateEstimatorDiagnostics(d, evidence).hasValue());
  }
  evidence.calibration = SamplingCalibration::analytic;
  d.premises = "independent observations";
  evidence.result_units = " \t";
  VSS_CHECK(!validateEstimatorDiagnostics(d, evidence).hasValue());
  evidence.result_units = "m";
  evidence.model = "";
  VSS_CHECK(!validateEstimatorDiagnostics(d, evidence).hasValue());
  evidence.model = "independent normal";
  evidence.calibration_method = " ";
  VSS_CHECK(!validateEstimatorDiagnostics(d, evidence).hasValue());
  evidence.calibration_method = "sigma/sqrt(n)";
  d.sampling_error.reset();
  VSS_CHECK(validateEstimatorDiagnostics(d, evidence).hasValue());
  d.numerical_error.reset();
  evidence.result_units = "";
  evidence.calibration = SamplingCalibration::unavailable;
  VSS_CHECK(validateEstimatorDiagnostics(d, evidence).hasValue());
  evidence.norm = invalidEvidenceEnum<DiagnosticNorm>();
  VSS_CHECK(validateEstimatorDiagnostics(d, evidence).status().code() ==
            ErrorCode::InvalidDomain);
  evidence.norm = DiagnosticNorm::absolute_scalar;
  evidence.calibration = invalidEvidenceEnum<SamplingCalibration>();
  VSS_CHECK(validateEstimatorDiagnostics(d, evidence).status().code() ==
            ErrorCode::InvalidDomain);
  evidence.calibration = SamplingCalibration::analytic;
  evidence.result_units = "1";
  for (const auto value : {-1.0, std::numeric_limits<Scalar>::infinity(),
                           std::numeric_limits<Scalar>::quiet_NaN()}) {
    d.sampling_error = value;
    VSS_CHECK(!validateEstimatorDiagnostics(d, evidence).hasValue());
    d.sampling_error.reset();
    d.numerical_error = value;
    VSS_CHECK(!validateEstimatorDiagnostics(d, evidence).hasValue());
    d.numerical_error.reset();
  }
}

// NOLINTNEXTLINE(bugprone-exception-escape)
int main() {
  strictCalibrationEvidence();
  diagnosticsValidatorAcceptsExactWeightSupportAndOptionalFields();
  diagnosticsValidatorRejectsContradictoryAndFatalRecords();
  diagnosticsDistinguishWarningsFromSingularFailure();
  diagnosticsValidateConditionCountsAndErrorEvidence();
  diagnosticsValidatorRequiresSortedUniqueTupleSupport();
  frequencyDiagnosticsDistinguishPhysicalRowsAndReplications();
  computedWeightedSupportMatchesIndependentReference();
  unweightedEstimatedCenterCovarianceReportsDegreesOfFreedom();
  pairwiseDiagnosticsDescribeOnlyActualTupleSupport();
  extremeFiniteWeightsKeepNormalizedPowersWhenRawMassOverflows();
  groupedStatisticsKeepsEachGroupsWeightsAndSupportSeparate();
  groupedStatisticsMapsComponentSupportToFlattenedCoordinates();
  groupedStatisticsCountsCandidatesAndFailsEmptySupport();
}
