#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <vector>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/SampleView.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/covariance/PropagationResult.hpp>
#include <vss/math/statistics/Population.hpp>
#include <vss/math/statistics/Weighted.hpp>

using namespace vss::math;
using namespace vss::math::statistics;

namespace {

Matrix matrix(std::initializer_list<std::initializer_list<Scalar>> rows) {
  const Extent rowCount = rows.size();
  const Extent columnCount = rowCount == 0U ? 0U : rows.begin()->size();
  Matrix result(rowCount, columnCount);
  Extent row = 0U;
  for (const auto& values : rows) {
    VSS_CHECK(values.size() == columnCount);
    Extent column = 0U;
    for (const Scalar value : values) {
      result.at(row, column++) = value;
    }
    ++row;
  }
  return result;
}

Vector vector(std::initializer_list<Scalar> values) {
  const std::vector<Scalar> storage(values);
  return Vector(std::span<const Scalar>{storage});
}

SampleView sample(const Matrix& values,
                  std::span<const std::uint8_t> valid = {}) {
  static constexpr std::array<Extent, 1U> vectorShape{2U};
  return {.rows = values.view(),
          .observation_shape = values.columns() == 1U
                                   ? std::span<const Index>{}
                                   : std::span<const Index>{vectorShape},
          .valid = valid};
}

Limits limits() {
  return {.elements = std::numeric_limits<std::size_t>::max(),
          .bytes = std::numeric_limits<std::size_t>::max(),
          .evaluations = 0U};
}

void close(Scalar actual, Scalar expected) {
  if (!(std::abs(actual - expected) <=
        1.0e-12 + (1.0e-10 * std::max(std::abs(actual), std::abs(expected))))) {
    std::cerr << "expected " << expected << ", got " << actual << '\n';
    VSS_CHECK(false);
  }
}

WeightSpec rowWeights(const Vector& values) {
  return {.rule = WeightRule::empirical,
          .rowWeights = values.view(),
          .componentWeights = std::nullopt,
          .frequencyCounts = {}};
}

WeightSpec fixedWeights(const Vector& values) {
  return {.rule = WeightRule::fixed_iid,
          .rowWeights = values.view(),
          .componentWeights = std::nullopt,
          .frequencyCounts = {}};
}

WeightSpec unweighted() {
  return {.rule = WeightRule::unweighted,
          .rowWeights = std::nullopt,
          .componentWeights = std::nullopt,
          .frequencyCounts = {}};
}

void unweightedMeanAndCovarianceUseUnitMasses() {
  const Matrix values = matrix({{1.0}, {2.0}, {4.0}});
  const auto mean = weightedMean(sample(values), unweighted(), limits());
  const auto covariance =
      weightedEmpiricalCovariance(sample(values), unweighted(), limits());
  VSS_CHECK(mean && covariance);
  close(mean.value().value.at(0U), 7.0 / 3.0);
  close(covariance.value().value.at(0U, 0U), 14.0 / 9.0);
  VSS_CHECK(mean.value().diagnostics.weight == WeightRule::unweighted);
  VSS_CHECK(covariance.value().diagnostics.weight == WeightRule::unweighted);
  VSS_CHECK(mean.value().diagnostics.global.positive == 3U);
  VSS_CHECK(covariance.value().diagnostics.global.positive == 3U);

  WeightSpec malformed = unweighted();
  const Vector supplied = vector({1.0, 1.0, 1.0});
  malformed.rowWeights = supplied.view();
  const auto rejected = weightedMean(sample(values), malformed, limits());
  VSS_CHECK(!rejected);
  VSS_CHECK(rejected.status().code() == ErrorCode::InvalidDomain);
}

void weightedScalarMeanAndEmpiricalVariance() {
  const Matrix values = matrix({{0.0}, {3.0}});
  const Vector weights = vector({1.0, 2.0});
  const auto estimate =
      weightedMean(sample(values), rowWeights(weights), limits());
  VSS_CHECK(estimate.hasValue());
  close(estimate.value().value.at(0U), 2.0);
  VSS_CHECK(estimate.value().diagnostics.weight == WeightRule::empirical);
  VSS_CHECK(estimate.value().diagnostics.global.positive == 2U);
  const auto effectiveCount =
      estimate.value().diagnostics.global.effective_count;
  VSS_CHECK(effectiveCount.has_value());
  close(effectiveCount.value_or(-1.0), 1.8);

  const auto covariance = weightedEmpiricalCovariance(
      sample(values), rowWeights(weights), limits());
  VSS_CHECK(covariance.hasValue());
  close(covariance.value().value.at(0U, 0U), 2.0);
  const auto weightMass = covariance.value().diagnostics.global.weight_mass;
  VSS_CHECK(weightMass.has_value());
  close(weightMass.value_or(-1.0), 3.0);
}

void rowWeightScalingAndVectorCovariance() {
  const Matrix values = matrix({{1.0, 2.0}, {3.0, 6.0}, {5.0, 10.0}});
  const Vector weights = vector({2.0, 4.0, 6.0});
  const Vector scaledWeights = vector({2.0e200, 4.0e200, 6.0e200});
  const auto mean = weightedMean(sample(values), rowWeights(weights), limits());
  const auto scaledMean =
      weightedMean(sample(values), rowWeights(scaledWeights), limits());
  VSS_CHECK(mean && scaledMean);
  for (Index i = 0U; i < 2U; ++i) {
    close(mean.value().value.at(i), scaledMean.value().value.at(i));
  }
  const auto covariance = weightedEmpiricalCovariance(
      sample(values), rowWeights(weights), limits());
  const auto scaledCovariance = weightedEmpiricalCovariance(
      sample(values), rowWeights(scaledWeights), limits());
  VSS_CHECK(covariance && scaledCovariance);
  for (Index row = 0U; row < 2U; ++row) {
    for (Index column = 0U; column < 2U; ++column) {
      close(covariance.value().value.at(row, column),
            scaledCovariance.value().value.at(row, column));
    }
  }
  close(covariance.value().value.at(0U, 1U), 40.0 / 9.0);
}

void componentWeightsAndPerCoordinateSupport() {
  const Matrix values = matrix({{1.0, 10.0}, {3.0, 20.0}, {5.0, 30.0}});
  const Matrix weights = matrix({{1.0, 0.0}, {0.0, 2.0}, {0.0, 0.0}});
  const WeightSpec component{.rule = WeightRule::componentwise,
                             .rowWeights = std::nullopt,
                             .componentWeights = weights.view(),
                             .frequencyCounts = {}};
  const auto estimate = weightedMean(sample(values), component, limits());
  VSS_CHECK(estimate);
  close(estimate.value().value.at(0U), 1.0);
  close(estimate.value().value.at(1U), 20.0);
  VSS_CHECK(estimate.value().diagnostics.coordinate_support.view().size() ==
            2U);
  VSS_CHECK(estimate.value().diagnostics.global.valid == 3U);
  VSS_CHECK(estimate.value().diagnostics.global.positive == 2U);
  VSS_CHECK(
      estimate.value().diagnostics.coordinate_support.view()[0].positive == 1U);
  VSS_CHECK(
      estimate.value().diagnostics.coordinate_support.view()[1].positive == 1U);
  const auto unsupported =
      weightedEmpiricalCovariance(sample(values), component, limits());
  VSS_CHECK(!unsupported);
  VSS_CHECK(unsupported.status().code() == ErrorCode::InvalidDomain);
}

void masksAndInvalidWeights() {
  Matrix values = matrix({{1.0, 10.0}, {3.0, 20.0}, {5.0, 30.0}});
  values.at(1U, 0U) = std::numeric_limits<Scalar>::quiet_NaN();
  const std::array<std::uint8_t, 6U> mask{1U, 1U, 0U, 1U, 1U, 1U};
  const Matrix weights = matrix({{1.0, 1.0}, {4.0, 1.0}, {1.0, 2.0}});
  const WeightSpec component{.rule = WeightRule::componentwise,
                             .rowWeights = std::nullopt,
                             .componentWeights = weights.view(),
                             .frequencyCounts = {}};
  const auto mean = weightedMean(sample(values, mask), component, limits());
  VSS_CHECK(mean);
  close(mean.value().value.at(0U), 3.0);
  close(mean.value().value.at(1U), 22.5);

  const Vector negative = vector({1.0, -1.0, 1.0});
  const Matrix scalarValues = matrix({{1.0}, {2.0}, {3.0}});
  const auto negativeResult =
      weightedMean(sample(scalarValues), rowWeights(negative), limits());
  VSS_CHECK(!negativeResult);
  VSS_CHECK(negativeResult.status().code() == ErrorCode::InvalidDomain);
  const Vector zero = vector({0.0, 0.0, 0.0});
  const auto zeroResult =
      weightedMean(sample(scalarValues), rowWeights(zero), limits());
  VSS_CHECK(!zeroResult);
  VSS_CHECK(zeroResult.status().code() == ErrorCode::InsufficientSamples);
}

void rejectsUnsupportedRulesAndLimits() {
  const Matrix values = matrix({{1.0}, {2.0}});
  const Vector weights = vector({1.0, 1.0});
  WeightSpec unsupported = rowWeights(weights);
  unsupported.rule = WeightRule::fixed_iid;
  const auto unsupportedResult =
      weightedMean(sample(values), unsupported, limits());
  VSS_CHECK(!unsupportedResult);
  VSS_CHECK(unsupportedResult.status().code() == ErrorCode::InvalidDomain);

  const WeightSpec empirical = rowWeights(weights);
  const auto limited =
      weightedMean(sample(values), empirical,
                   {.elements = 0U, .bytes = 0U, .evaluations = 0U});
  VSS_CHECK(!limited);
  VSS_CHECK(limited.status().code() == ErrorCode::ResourceLimit);
  const auto limitedCov = weightedEmpiricalCovariance(
      sample(values), empirical,
      {.elements = 1U, .bytes = 1U, .evaluations = 0U});
  VSS_CHECK(!limitedCov);
  VSS_CHECK(limitedCov.status().code() == ErrorCode::ResourceLimit);
}

void covarianceUsesCompleteRowsAndRejectsNonFiniteValues() {
  Matrix values = matrix({{0.0}, {3.0}, {6.0}});
  values.at(1U, 0U) = std::numeric_limits<Scalar>::quiet_NaN();
  const std::array<std::uint8_t, 3U> mask{1U, 0U, 1U};
  const Vector weights = vector({1.0, 100.0, 1.0});
  const auto covariance = weightedEmpiricalCovariance(
      sample(values, mask), rowWeights(weights), limits());
  VSS_CHECK(covariance);
  close(covariance.value().value.at(0U, 0U), 9.0);
  VSS_CHECK(covariance.value().diagnostics.global.valid == 2U);
  VSS_CHECK(covariance.value().diagnostics.global.positive == 2U);

  const Matrix finite = matrix({{0.0}, {1.0}});
  const Vector invalidWeights =
      vector({1.0, std::numeric_limits<Scalar>::infinity()});
  const auto invalid =
      weightedMean(sample(finite), rowWeights(invalidWeights), limits());
  VSS_CHECK(!invalid);
  VSS_CHECK(invalid.status().code() == ErrorCode::NonFiniteInput);
}

void fixedWeightUnbiasedCovariance() {
  const Matrix values = matrix({{0.0}, {3.0}});
  const Vector weights = vector({1.0, 2.0});
  const Vector scaledWeights = vector({1.0e200, 2.0e200});
  const auto estimate = unbiasedFixedWeightedCovariance(
      sample(values), fixedWeights(weights), limits());
  const auto scaled = unbiasedFixedWeightedCovariance(
      sample(values), fixedWeights(scaledWeights), limits());
  VSS_CHECK(estimate && scaled);
  close(estimate.value().value.at(0U, 0U), 4.5);
  close(scaled.value().value.at(0U, 0U), 4.5);
  VSS_CHECK(estimate.value().diagnostics.weight == WeightRule::fixed_iid);

  const Matrix equalValues = matrix({{0.0}, {2.0}, {4.0}});
  const Vector equalWeights = vector({1.0, 1.0, 1.0});
  const auto equal = unbiasedFixedWeightedCovariance(
      sample(equalValues), fixedWeights(equalWeights), limits());
  VSS_CHECK(equal);
  close(equal.value().value.at(0U, 0U), 4.0);

  const Matrix vectorValues = matrix({{0.0, 0.0}, {1.0, 2.0}, {2.0, 4.0}});
  const Vector vectorWeights = vector({1.0, 2.0, 1.0});
  const auto vectorEstimate = unbiasedFixedWeightedCovariance(
      sample(vectorValues), fixedWeights(vectorWeights), limits());
  VSS_CHECK(vectorEstimate);
  close(vectorEstimate.value().value.at(0U, 0U), 0.8);
  close(vectorEstimate.value().value.at(0U, 1U), 1.6);
  close(vectorEstimate.value().value.at(1U, 1U), 3.2);
}

void fixedWeightCovarianceRejectsInvalidInputs() {
  const Matrix values = matrix({{0.0}, {3.0}});
  const Vector empirical = vector({1.0, 2.0});
  const auto wrongRule = unbiasedFixedWeightedCovariance(
      sample(values), rowWeights(empirical), limits());
  VSS_CHECK(!wrongRule);
  VSS_CHECK(wrongRule.status().code() == ErrorCode::InvalidDomain);

  const Vector onePositive = vector({1.0, 0.0});
  const auto insufficient = unbiasedFixedWeightedCovariance(
      sample(values), fixedWeights(onePositive), limits());
  VSS_CHECK(!insufficient);
  VSS_CHECK(insufficient.status().code() == ErrorCode::InsufficientSamples);

  const Vector invalid = vector({1.0, -1.0});
  const auto negative = unbiasedFixedWeightedCovariance(
      sample(values), fixedWeights(invalid), limits());
  VSS_CHECK(!negative);
  VSS_CHECK(negative.status().code() == ErrorCode::InvalidDomain);

  const Vector singular = vector({1.0, std::numeric_limits<Scalar>::min()});
  const auto nearSingular = unbiasedFixedWeightedCovariance(
      sample(values), fixedWeights(singular), limits());
  VSS_CHECK(nearSingular);
  close(nearSingular.value().value.at(0U, 0U), 4.5);

  const Vector beyondScaledRange =
      vector({std::numeric_limits<Scalar>::denorm_min(),
              std::numeric_limits<Scalar>::max()});
  const auto representable = unbiasedFixedWeightedCovariance(
      sample(values), fixedWeights(beyondScaledRange), limits());
  VSS_CHECK(representable);
  close(representable.value().value.at(0U, 0U), 4.5);

  const Vector weights = vector({1.0, 1.0});
  const auto limited = unbiasedFixedWeightedCovariance(
      sample(values), fixedWeights(weights),
      {.elements = 1U, .bytes = 1U, .evaluations = 0U});
  VSS_CHECK(!limited);
  VSS_CHECK(limited.status().code() == ErrorCode::ResourceLimit);
}

void acceptedWeightedEstimatorBoundaries() {
  const Matrix channels = matrix({{2.0, 10.0}, {8.0, 20.0}});
  const Matrix componentWeights = matrix({{1.0, 1.0}, {3.0, 0.0}});
  const WeightSpec components{.rule = WeightRule::componentwise,
                              .rowWeights = std::nullopt,
                              .componentWeights = componentWeights.view(),
                              .frequencyCounts = {}};
  const auto componentMean =
      weightedMean(sample(channels), components, limits());
  VSS_CHECK(componentMean);
  close(componentMean.value().value.at(0U), 13.0 / 2.0);
  close(componentMean.value().value.at(1U), 10.0);
  const auto support =
      componentMean.value().diagnostics.coordinate_support.view();
  VSS_CHECK(support.size() == 2U);
  VSS_CHECK(support[0].positive == 2U && support[1].positive == 1U);

  const Matrix opposite = matrix({{0.0, 0.0}, {6.0, -6.0}});
  const Vector unequal = vector({1.0, 3.0});
  const auto joint = weightedEmpiricalCovariance(sample(opposite),
                                                 rowWeights(unequal), limits());
  VSS_CHECK(joint);
  close(joint.value().value.at(0U, 1U), -27.0 / 4.0);
  const auto rejected =
      weightedEmpiricalCovariance(sample(opposite), components, limits());
  VSS_CHECK(!rejected && rejected.status().code() == ErrorCode::InvalidDomain);
  const Vector negative = vector({1.0, -1.0});
  const Vector zero = vector({0.0, 0.0});
  const auto badCov = weightedEmpiricalCovariance(
      sample(opposite), rowWeights(negative), limits());
  const auto zeroCov =
      weightedEmpiricalCovariance(sample(opposite), rowWeights(zero), limits());
  VSS_CHECK(!badCov && badCov.status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(!zeroCov &&
            zeroCov.status().code() == ErrorCode::InsufficientSamples);

  const Matrix pair = matrix({{1.0}, {3.0}});
  const auto badMean =
      weightedMean(sample(pair), rowWeights(negative), limits());
  const auto zeroMean = weightedMean(sample(pair), rowWeights(zero), limits());
  const auto zeroFixed = unbiasedFixedWeightedCovariance(
      sample(pair), fixedWeights(zero), limits());
  VSS_CHECK(!badMean && badMean.status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(!zeroMean &&
            zeroMean.status().code() == ErrorCode::InsufficientSamples);
  VSS_CHECK(!zeroFixed &&
            zeroFixed.status().code() == ErrorCode::InsufficientSamples);

  const Matrix three = matrix({{-1.0}, {0.0}, {1.0}});
  const Vector equal = vector({1.0, 1.0, 1.0});
  const auto equalMean =
      weightedMean(sample(three), rowWeights(equal), limits());
  const auto equalCov =
      weightedMeanCovariance(sample(three), fixedWeights(equal), limits());
  VSS_CHECK(equalMean && equalCov);
  close(equalMean.value().diagnostics.global.effective_count.value_or(-1.0),
        3.0);
  close(equalCov.value().value.at(0U, 0U), 1.0 / 3.0);
  const Matrix two = matrix({{0.0}, {2.0}});
  const auto unequalCov =
      weightedMeanCovariance(sample(two), fixedWeights(unequal), limits());
  VSS_CHECK(unequalCov);
  close(unequalCov.value().value.at(0U, 0U), 5.0 / 4.0);
  close(unequalCov.value().diagnostics.global.effective_count.value_or(-1.0),
        8.0 / 5.0);

  const Matrix five = matrix({{1.0}, {2.0}, {4.0}, {8.0}, {16.0}});
  const Vector masses = vector({2.0, 3.0, 4.0, 5.0, 6.0});
  const auto mean = weightedMean(sample(five), rowWeights(masses), limits());
  const auto empirical =
      weightedEmpiricalCovariance(sample(five), rowWeights(masses), limits());
  const auto fixed = unbiasedFixedWeightedCovariance(
      sample(five), fixedWeights(masses), limits());
  VSS_CHECK(mean && empirical && fixed);
  close(mean.value().value.at(0U), 8.0);
  close(empirical.value().value.at(0U, 0U), 32.7);
  close(fixed.value().value.at(0U, 0U), 1308.0 / 31.0);
}

void acceptedCrossCovarianceTransforms() {
  const Matrix difference = matrix({{1.0, -1.0}});
  const Matrix joint = matrix({{7.0, 2.0}, {2.0, 1.0}});
  const auto recovered =
      linearEstimateCovariance(difference.view(), joint.view(), limits());
  VSS_CHECK(recovered);
  close(recovered.value().at(0U, 0U), 4.0);
  const Matrix transform = matrix({{1.0, 1.0}, {0.0, 1.0}});
  const Matrix original = matrix({{4.0, 1.0}, {1.0, 1.0}});
  const auto forward =
      linearEstimateCovariance(transform.view(), original.view(), limits());
  VSS_CHECK(forward);
  close(forward.value().at(0U, 0U), 7.0);
  close(forward.value().at(0U, 1U), 2.0);
  close(forward.value().at(1U, 1U), 1.0);
  const Matrix indefinite = matrix({{1.0, 2.0}, {2.0, 1.0}});
  const auto invalid =
      linearEstimateCovariance(difference.view(), indefinite.view(), limits());
  VSS_CHECK(!invalid &&
            invalid.status().code() == ErrorCode::NotPositiveSemidefinite);
  const Matrix singular = matrix({{1.0, 1.0}, {1.0, 1.0}});
  const auto zero =
      linearEstimateCovariance(difference.view(), singular.view(), limits());
  VSS_CHECK(zero);
  close(zero.value().at(0U, 0U), 0.0);
}

void weightedMeanAndLinearEstimateCovariance() {
  const Matrix values = matrix({{1.0}, {2.0}, {4.0}, {8.0}, {16.0}});
  const Vector weights = vector({0.1, 0.15, 0.2, 0.25, 0.3});
  const auto estimate =
      weightedMeanCovariance(sample(values), fixedWeights(weights), limits());
  VSS_CHECK(estimate);
  close(estimate.value().value.at(0U, 0U), 2943.0 / 310.0);
  VSS_CHECK(estimate.value().diagnostics.weight == WeightRule::fixed_iid);
  VSS_CHECK(estimate.value().diagnostics.estimand == Estimand::estimate);

  const Matrix averageMap = matrix({{0.5, 0.5}});
  const Matrix correlated = matrix({{0.29, 0.25}, {0.25, 0.29}});
  const auto propagated =
      linearEstimateCovariance(averageMap.view(), correlated.view(), limits());
  VSS_CHECK(propagated);
  close(propagated.value().at(0U, 0U), 0.27);

  const Matrix incompatible = matrix({{1.0, 0.0, 0.0}});
  const auto dimensionError = linearEstimateCovariance(
      incompatible.view(), correlated.view(), limits());
  VSS_CHECK(!dimensionError);
  VSS_CHECK(dimensionError.status().code() == ErrorCode::DimensionMismatch);

  const Matrix indefinite = matrix({{1.0, 2.0}, {2.0, 1.0}});
  const auto invalidCovariance =
      linearEstimateCovariance(averageMap.view(), indefinite.view(), limits());
  VSS_CHECK(!invalidCovariance);
  VSS_CHECK(invalidCovariance.status().code() ==
            ErrorCode::NotPositiveSemidefinite);

  const auto limited = linearEstimateCovariance(
      averageMap.view(), correlated.view(),
      {.elements = 0U, .bytes = 0U, .evaluations = 0U});
  VSS_CHECK(!limited);
  VSS_CHECK(limited.status().code() == ErrorCode::ResourceLimit);
}

void fixedWeightCovarianceHandlesExtremeWeightRatios() {
  const Matrix values = matrix({{0.0, 0.0}, {2.0, -4.0}});
  const Vector weights = vector({1.0, 1.0e100});
  const auto estimate = unbiasedFixedWeightedCovariance(
      sample(values), fixedWeights(weights), limits());
  VSS_CHECK(estimate);
  close(estimate.value().value.at(0U, 0U), 2.0);
  close(estimate.value().value.at(0U, 1U), -4.0);
  close(estimate.value().value.at(1U, 0U), -4.0);
  close(estimate.value().value.at(1U, 1U), 8.0);

  const Matrix reversed = matrix({{2.0, -4.0}, {0.0, 0.0}});
  const Vector reversedWeights = vector({1.0e100, 1.0});
  const auto reversedEstimate = unbiasedFixedWeightedCovariance(
      sample(reversed), fixedWeights(reversedWeights), limits());
  VSS_CHECK(reversedEstimate);
  for (Index row = 0U; row < 2U; ++row) {
    for (Index column = 0U; column < 2U; ++column) {
      close(reversedEstimate.value().value.at(row, column),
            estimate.value().value.at(row, column));
    }
  }

  const Vector rescaledWeights = vector({1.0e100, 1.0e200});
  const auto rescaled = unbiasedFixedWeightedCovariance(
      sample(values), fixedWeights(rescaledWeights), limits());
  VSS_CHECK(rescaled);
  close(rescaled.value().value.at(0U, 0U), 2.0);
  close(rescaled.value().value.at(0U, 1U), -4.0);
  close(rescaled.value().value.at(1U, 1U), 8.0);
}

struct CoverageCounts final {
  std::uint64_t nonpositive = 0U;
  std::uint64_t jointCoverage = 0U;
  std::uint64_t diagonalOnlyCoverage = 0U;
};

CoverageCounts runSharedBiasArm(std::uint64_t seed, bool offset) {
  constexpr std::uint64_t replicates = 131072U;
  constexpr Scalar z95 = 1.95996398454;
  constexpr Scalar covarianceVariance = 4.5;
  constexpr Scalar diagonalVariance = 2.5;
  std::mt19937_64 generator(seed);
  std::normal_distribution<Scalar> standardNormal(0.0, 1.0);
  CoverageCounts counts;
  for (std::uint64_t i = 0U; i < replicates; ++i) {
    const Scalar shared = 2.0 * standardNormal(generator);
    const Scalar first =
        shared + standardNormal(generator) + (offset ? 2.0 : 0.0);
    const Scalar second =
        shared + standardNormal(generator) + (offset ? 2.0 : 0.0);
    const Scalar corrected = 0.5 * ((first - (offset ? 2.0 : 0.0)) +
                                    (second - (offset ? 2.0 : 0.0)));
    counts.nonpositive += corrected <= 0.0 ? 1U : 0U;
    counts.jointCoverage +=
        std::abs(corrected) <= z95 * std::sqrt(covarianceVariance) ? 1U : 0U;
    counts.diagonalOnlyCoverage +=
        std::abs(corrected) <= z95 * std::sqrt(diagonalVariance) ? 1U : 0U;
  }
  return counts;
}

void sharedBiasMonteCarloCoverageIsQualified() {
  constexpr Scalar replicates = 131072.0;
  constexpr Scalar radius = 0.008444020861 + 1.0e-8;
  const Matrix averageMap = matrix({{0.5, 0.5}});
  const Matrix jointCovariance = matrix({{5.0, 4.0}, {4.0, 5.0}});
  const Matrix diagonalOnlyCovariance = matrix({{5.0, 0.0}, {0.0, 5.0}});
  const auto propagated = linearEstimateCovariance(
      averageMap.view(), jointCovariance.view(), limits());
  const auto diagonalOnly = linearEstimateCovariance(
      averageMap.view(), diagonalOnlyCovariance.view(), limits());
  VSS_CHECK(propagated && diagonalOnly);
  close(propagated.value().at(0U, 0U), 4.5);
  close(diagonalOnly.value().at(0U, 0U), 2.5);
  const auto checkRate = [=](std::uint64_t count, Scalar target) {
    const Scalar observed = static_cast<Scalar>(count) / replicates;
    VSS_CHECK(std::abs(observed - target) <= radius);
  };
  const auto centered = runSharedBiasArm(0x31b97a420e6d5c81ULL, false);
  const auto offset = runSharedBiasArm(0xa54ff53a5f1d36f1ULL, true);
  checkRate(centered.nonpositive, 0.5);
  checkRate(centered.jointCoverage, 0.95);
  checkRate(centered.diagonalOnlyCoverage, 0.855949126325);
  checkRate(offset.nonpositive, 0.5);
  checkRate(offset.jointCoverage, 0.95);
  checkRate(offset.diagonalOnlyCoverage, 0.855949126325);
  std::cout
      << "C027 shared-bias P08 seeds=0x31b97a420e6d5c81,0xa54ff53a5f1d36f1 "
      << "N=131072 centered=" << centered.nonpositive << ','
      << centered.jointCoverage << ',' << centered.diagonalOnlyCoverage
      << " offset=" << offset.nonpositive << ',' << offset.jointCoverage << ','
      << offset.diagonalOnlyCoverage << '\n';
}

void rejectsMalformedInputsAndUnrepresentableCovariance() {
  const Matrix values = matrix({{1.0}, {2.0}});
  const Vector oneWeight = vector({1.0});
  const auto wrongRows =
      weightedMean(sample(values), rowWeights(oneWeight), limits());
  VSS_CHECK(!wrongRows);
  VSS_CHECK(wrongRows.status().code() == ErrorCode::DimensionMismatch);

  const Matrix wrongComponentShape = matrix({{1.0, 2.0}, {3.0, 4.0}});
  const WeightSpec wrongComponents{.rule = WeightRule::componentwise,
                                   .rowWeights = std::nullopt,
                                   .componentWeights =
                                       wrongComponentShape.view(),
                                   .frequencyCounts = {}};
  const auto wrongShape =
      weightedMean(sample(values), wrongComponents, limits());
  VSS_CHECK(!wrongShape);
  VSS_CHECK(wrongShape.status().code() == ErrorCode::DimensionMismatch);

  const std::array<std::uint8_t, 1U> shortMask{1U};
  const Vector weights = vector({1.0, 1.0});
  const auto malformedMask =
      weightedMean(sample(values, shortMask), rowWeights(weights), limits());
  VSS_CHECK(!malformedMask);
  VSS_CHECK(malformedMask.status().code() == ErrorCode::DimensionMismatch);

  const Matrix extreme = matrix({{std::numeric_limits<Scalar>::max()},
                                 {-std::numeric_limits<Scalar>::max()}});
  const auto overflow = weightedEmpiricalCovariance(
      sample(extreme), rowWeights(weights), limits());
  VSS_CHECK(!overflow);
  VSS_CHECK(overflow.status().code() == ErrorCode::NonFiniteResult);
}

void frequencyWeightedCovarianceMatchesReplicatedObservations() {
  const Matrix compressedValues = matrix({{1.0}, {4.0}});
  const std::array<std::uint64_t, 2U> counts{2U, 1U};
  const auto compressedSample = sample(compressedValues);
  const auto empirical = frequencyWeightedCovariance(
      compressedSample, counts, VarianceMode::empirical, limits());
  const auto unbiased = frequencyWeightedCovariance(
      compressedSample, counts, VarianceMode::iid_sample, limits());
  VSS_CHECK(empirical && unbiased);
  close(empirical.value().value.at(0U, 0U), 2.0);
  close(unbiased.value().value.at(0U, 0U), 3.0);
  VSS_CHECK(unbiased.value().diagnostics.weight == WeightRule::frequency);
  VSS_CHECK(unbiased.value().diagnostics.global.frequency_mass == 3U);
  VSS_CHECK(unbiased.value().diagnostics.global.positive == 2U);

  const Matrix replicatedValues = matrix({{1.0}, {1.0}, {4.0}});
  const Vector replicatedWeights = vector({1.0, 1.0, 1.0});
  const auto replicated = unbiasedFixedWeightedCovariance(
      sample(replicatedValues), fixedWeights(replicatedWeights), limits());
  VSS_CHECK(replicated);
  close(unbiased.value().value.at(0U, 0U), replicated.value().value.at(0U, 0U));
}

void frequencyWeightedCovariancePreservesExactCountMass() {
  const Matrix values = matrix({{1.0}, {4.0}});
  constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
  const std::array<std::uint64_t, 2U> maximumCounts{maximum - 1U, 1U};
  const auto estimate = frequencyWeightedCovariance(
      sample(values), maximumCounts, VarianceMode::iid_sample, limits());
  VSS_CHECK(estimate);
  VSS_CHECK(estimate.value().diagnostics.global.frequency_mass == maximum);
  close(estimate.value().value.at(0U, 0U) * static_cast<Scalar>(maximum), 9.0);

  const std::array<std::uint64_t, 2U> overflowingCounts{maximum, 1U};
  const auto overflow = frequencyWeightedCovariance(
      sample(values), overflowingCounts, VarianceMode::iid_sample, limits());
  VSS_CHECK(!overflow);
  VSS_CHECK(overflow.status().code() == ErrorCode::SizeOverflow);
}

void frequencyWeightedCovarianceHandlesVectorObservations() {
  const Matrix values = matrix({{0.0, 0.0}, {2.0, 4.0}});
  const std::array<std::uint64_t, 2U> counts{2U, 1U};
  const auto estimate = frequencyWeightedCovariance(
      sample(values), counts, VarianceMode::iid_sample, limits());
  VSS_CHECK(estimate);
  close(estimate.value().value.at(0U, 0U), 4.0 / 3.0);
  close(estimate.value().value.at(0U, 1U), 8.0 / 3.0);
  close(estimate.value().value.at(1U, 1U), 16.0 / 3.0);
}

void frequencyWeightedCovarianceRejectsInvalidSupportAndMode() {
  const Matrix values = matrix({{1.0}, {4.0}});
  const std::array<std::uint64_t, 2U> counts{1U, 1U};
  const auto knownCenter = frequencyWeightedCovariance(
      sample(values), counts, VarianceMode::known_center, limits());
  VSS_CHECK(!knownCenter);
  VSS_CHECK(knownCenter.status().code() == ErrorCode::InvalidDomain);

  const std::array<std::uint64_t, 1U> wrongCountLength{1U};
  const auto wrongLength = frequencyWeightedCovariance(
      sample(values), wrongCountLength, VarianceMode::empirical, limits());
  VSS_CHECK(!wrongLength);
  VSS_CHECK(wrongLength.status().code() == ErrorCode::DimensionMismatch);

  const std::array<std::uint64_t, 2U> noReplication{1U, 0U};
  const auto insufficient = frequencyWeightedCovariance(
      sample(values), noReplication, VarianceMode::iid_sample, limits());
  VSS_CHECK(!insufficient);
  VSS_CHECK(insufficient.status().code() == ErrorCode::InsufficientSamples);

  const auto limited = frequencyWeightedCovariance(
      sample(values), counts, VarianceMode::empirical,
      {.elements = 0U, .bytes = 0U, .evaluations = 0U});
  VSS_CHECK(!limited);
  VSS_CHECK(limited.status().code() == ErrorCode::ResourceLimit);
}

void precisionWeightedMeanUsesKnownVariances() {
  const Matrix values = matrix({{1.0}, {3.0}});
  const Matrix variances = matrix({{1.0}, {3.0}});
  const auto estimate =
      precisionWeightedMean(sample(values), variances.view(), limits());
  VSS_CHECK(estimate);
  close(estimate.value().value.at(0U), 1.5);
  const auto& covariance = estimate.value().error_covariance;
  VSS_CHECK(covariance.has_value());
  if (!covariance.has_value()) {
    return;
  }
  close(covariance->at(0U, 0U), 0.75);
  VSS_CHECK(estimate.value().diagnostics.weight == WeightRule::precision);
  VSS_CHECK(estimate.value().diagnostics.estimand == Estimand::estimate);
  VSS_CHECK(estimate.value().diagnostics.global.effective_count ==
            std::nullopt);
  VSS_CHECK(estimate.value().diagnostics.global.degrees_of_freedom ==
            std::nullopt);
}

void precisionWeightedMeanHandlesHeterogeneousComponentsAndSubnormals() {
  const Matrix values = matrix({{1.0, 2.0}, {3.0, 6.0}});
  Matrix variances(2U, 2U);
  const Scalar tinyVariance = std::numeric_limits<Scalar>::min() / 8.0;
  variances.at(0U, 0U) = tinyVariance;
  variances.at(1U, 0U) = tinyVariance;
  variances.at(0U, 1U) = 3.0;
  variances.at(1U, 1U) = 1.0;
  const auto estimate =
      precisionWeightedMean(sample(values), variances.view(), limits());
  VSS_CHECK(estimate);
  close(estimate.value().value.at(0U), 2.0);
  close(estimate.value().value.at(1U), 5.0);
  const auto& covariance = estimate.value().error_covariance;
  VSS_CHECK(covariance.has_value());
  if (!covariance.has_value()) {
    return;
  }
  close(covariance->at(0U, 0U) / tinyVariance, 0.5);
  close(covariance->at(1U, 1U), 0.75);
  close(covariance->at(0U, 1U), 0.0);
}

void precisionWeightedMeanHonorsComponentMasks() {
  const Matrix values = matrix({{1.0, 2.0}, {100.0, 6.0}, {5.0, 10.0}});
  const std::array<std::uint8_t, 6U> validity{1U, 1U, 0U, 1U, 1U, 1U};
  const Matrix variances = matrix({{1.0, 1.0}, {0.0, 3.0}, {3.0, 1.0}});
  const auto estimate = precisionWeightedMean(sample(values, validity),
                                              variances.view(), limits());
  VSS_CHECK(!estimate);
  VSS_CHECK(estimate.status().code() == ErrorCode::InvalidDomain);

  Matrix validVariances = matrix({{1.0, 1.0}, {2.0, 3.0}, {3.0, 1.0}});
  const auto masked = precisionWeightedMean(sample(values, validity),
                                            validVariances.view(), limits());
  VSS_CHECK(masked);
  close(masked.value().value.at(0U), 2.0);
  close(masked.value().value.at(1U), 6.0);
  const auto coordinateSupport =
      masked.value().diagnostics.coordinate_support.view();
  VSS_CHECK(coordinateSupport.size() == 2U);
  VSS_CHECK(coordinateSupport[0U].valid == 2U);
  VSS_CHECK(coordinateSupport[1U].valid == 3U);
}

void precisionWeightedMeanRejectsInvalidInputsAndResourceExcess() {
  const Matrix values = matrix({{1.0}, {3.0}});
  const Matrix validVariances = matrix({{1.0}, {3.0}});
  const Matrix wrongShape = matrix({{1.0, 2.0}, {3.0, 4.0}});
  const auto wrongDimensions =
      precisionWeightedMean(sample(values), wrongShape.view(), limits());
  VSS_CHECK(!wrongDimensions);
  VSS_CHECK(wrongDimensions.status().code() == ErrorCode::DimensionMismatch);

  const Matrix nonpositive = matrix({{1.0}, {0.0}});
  const auto badVariance =
      precisionWeightedMean(sample(values), nonpositive.view(), limits());
  VSS_CHECK(!badVariance);
  VSS_CHECK(badVariance.status().code() == ErrorCode::InvalidDomain);

  const Matrix nonfinite =
      matrix({{1.0}, {std::numeric_limits<Scalar>::infinity()}});
  const auto badVarianceValue =
      precisionWeightedMean(sample(values), nonfinite.view(), limits());
  VSS_CHECK(!badVarianceValue);
  VSS_CHECK(badVarianceValue.status().code() == ErrorCode::NonFiniteInput);

  const Matrix badObservations =
      matrix({{1.0}, {std::numeric_limits<Scalar>::quiet_NaN()}});
  const auto badObservation = precisionWeightedMean(
      sample(badObservations), validVariances.view(), limits());
  VSS_CHECK(!badObservation);
  VSS_CHECK(badObservation.status().code() == ErrorCode::NonFiniteInput);

  const std::array<std::uint8_t, 2U> noSupport{0U, 0U};
  const auto emptySupport = precisionWeightedMean(
      sample(values, noSupport), validVariances.view(), limits());
  VSS_CHECK(!emptySupport);
  VSS_CHECK(emptySupport.status().code() == ErrorCode::InsufficientSamples);

  const auto limited =
      precisionWeightedMean(sample(values), validVariances.view(),
                            {.elements = 1U, .bytes = 1U, .evaluations = 0U});
  VSS_CHECK(!limited);
  VSS_CHECK(limited.status().code() == ErrorCode::ResourceLimit);

  const Scalar smallest = std::numeric_limits<Scalar>::denorm_min();
  const Matrix subnormalVariance = matrix({{smallest}, {smallest}});
  const auto unrepresentableError =
      precisionWeightedMean(sample(values), subnormalVariance.view(), limits());
  VSS_CHECK(!unrepresentableError);
  VSS_CHECK(unrepresentableError.status().code() == ErrorCode::NonFiniteResult);

  const Matrix widelySeparatedVariances =
      matrix({{smallest}, {std::numeric_limits<Scalar>::max()}});
  const auto lostPrecision = precisionWeightedMean(
      sample(values), widelySeparatedVariances.view(), limits());
  VSS_CHECK(!lostPrecision);
  VSS_CHECK(lostPrecision.status().code() == ErrorCode::NonFiniteResult);
}

} // namespace

int main() try {
  unweightedMeanAndCovarianceUseUnitMasses();
  weightedScalarMeanAndEmpiricalVariance();
  rowWeightScalingAndVectorCovariance();
  componentWeightsAndPerCoordinateSupport();
  masksAndInvalidWeights();
  rejectsUnsupportedRulesAndLimits();
  covarianceUsesCompleteRowsAndRejectsNonFiniteValues();
  fixedWeightUnbiasedCovariance();
  fixedWeightCovarianceHandlesExtremeWeightRatios();
  sharedBiasMonteCarloCoverageIsQualified();
  fixedWeightCovarianceRejectsInvalidInputs();
  acceptedWeightedEstimatorBoundaries();
  acceptedCrossCovarianceTransforms();
  weightedMeanAndLinearEstimateCovariance();
  rejectsMalformedInputsAndUnrepresentableCovariance();
  frequencyWeightedCovarianceMatchesReplicatedObservations();
  frequencyWeightedCovariancePreservesExactCountMass();
  frequencyWeightedCovarianceHandlesVectorObservations();
  frequencyWeightedCovarianceRejectsInvalidSupportAndMode();
  precisionWeightedMeanUsesKnownVariances();
  precisionWeightedMeanHandlesHeterogeneousComponentsAndSubnormals();
  precisionWeightedMeanHonorsComponentMasks();
  precisionWeightedMeanRejectsInvalidInputsAndResourceExcess();
  std::cout << "weighted population estimators passed\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
