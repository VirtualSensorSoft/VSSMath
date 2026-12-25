#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/SampleView.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/covariance/PropagationResult.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/statistics/Bootstrap.hpp>
#include <vss/math/statistics/Diagnostics.hpp>
#include <vss/math/statistics/Inference.hpp>
#include <vss/math/statistics/Population.hpp>

using namespace vss::math;
using namespace vss::math::statistics;

using CovarianceUncertaintyApiResult = decltype(covarianceEstimatorUncertainty(
    std::declval<ConstMatrixView>(), Index{},
    std::declval<const CovarianceUncertaintySpec&>(), Limits{}));
static_assert(
    std::is_same_v<CovarianceUncertaintyApiResult, Result<Estimate<Matrix>>>);

namespace {

void varianceIntervalUsesExactNormalIidChiSquareQuantiles() {
  const auto interval =
      varianceConfidenceInterval(1.0, 3U, 0.5, NormalIID{true});
  VSS_CHECK(interval.hasValue());
  VSS_CHECK(std::abs(interval.value().lower - (1.0 / std::log(4.0))) < 1e-12);
  VSS_CHECK(std::abs(interval.value().upper - (1.0 / std::log(4.0 / 3.0))) <
            1e-12);

  const auto zero = varianceConfidenceInterval(0.0, 3U, 0.95, NormalIID{true});
  VSS_CHECK(zero.hasValue());
  VSS_CHECK(zero.value().lower == 0.0);
  VSS_CHECK(zero.value().upper == 0.0);
}

void varianceIntervalRejectsInvalidPremisesAndUnrepresentableEndpoints() {
  const auto premise =
      varianceConfidenceInterval(1.0, 3U, 0.5, NormalIID{false});
  VSS_CHECK(!premise.hasValue());
  VSS_CHECK(premise.status().code() == ErrorCode::InvalidDomain);

  const auto count = varianceConfidenceInterval(1.0, 1U, 0.5, NormalIID{true});
  VSS_CHECK(!count.hasValue());
  VSS_CHECK(count.status().code() == ErrorCode::InsufficientSamples);

  const auto confidence =
      varianceConfidenceInterval(1.0, 3U, 1.0, NormalIID{true});
  VSS_CHECK(!confidence.hasValue());
  VSS_CHECK(confidence.status().code() == ErrorCode::InvalidDomain);

  const auto negative =
      varianceConfidenceInterval(-1.0, 3U, 0.5, NormalIID{true});
  VSS_CHECK(!negative.hasValue());
  VSS_CHECK(negative.status().code() == ErrorCode::InvalidDomain);

  const auto overflow = varianceConfidenceInterval(
      std::numeric_limits<Scalar>::max(), 4U, 0.95, NormalIID{true});
  VSS_CHECK(!overflow.hasValue());
  VSS_CHECK(overflow.status().code() == ErrorCode::NonFiniteResult);
}

void varianceIntervalMatchesBothAcceptedNinetyFivePercentFixtures() {
  const auto chiSquareAnchor =
      varianceConfidenceInterval(2.0, 3U, 0.95, NormalIID{true});
  VSS_CHECK(chiSquareAnchor.hasValue());
  if (chiSquareAnchor) {
    // For two degrees of freedom, chi-square quantiles are exactly
    // -2*log(1-p); independent references are not obtained from VSSMath.
    const Scalar lowerReference = 4.0 / (-2.0 * std::log(0.025));
    const Scalar upperReference = 4.0 / (-2.0 * std::log(0.975));
    VSS_CHECK(std::abs(chiSquareAnchor.value().lower - lowerReference) <=
              2.0e-12 + 2.0e-12 * std::abs(lowerReference));
    VSS_CHECK(std::abs(chiSquareAnchor.value().upper - upperReference) <=
              2.0e-12 + 2.0e-12 * std::abs(upperReference));
    VSS_CHECK(std::abs(chiSquareAnchor.value().lower - 0.54217006136363358) <=
              2.0e-12);
    VSS_CHECK(std::abs(chiSquareAnchor.value().upper - 78.99578041041442) <=
              2.0e-10);
  }

  const auto varianceInterval =
      varianceConfidenceInterval(4.0, 4U, 0.95, NormalIID{true});
  VSS_CHECK(varianceInterval.hasValue());
  if (varianceInterval) {
    // Independent 80-digit mpmath references, cross-checked with SciPy 1.16.3:
    // chi-square(3) quantiles at .025 and .975 are 0.215795282623897868...
    // and 9.348403604496147796..., respectively.
    VSS_CHECK(std::abs(varianceInterval.value().lower - 1.2836416256384735) <=
              2.0e-12 + 2.0e-12 * 1.2836416256384735);
    VSS_CHECK(std::abs(varianceInterval.value().upper - 55.608259152329964) <=
              2.0e-12 + 2.0e-12 * 55.608259152329964);
    VSS_CHECK(varianceInterval.value().lower < 2.0);
    VSS_CHECK(varianceInterval.value().upper > 2.0);
  }
}

void hotellingT2MatchesExactBivariateReference() {
  Matrix rows(4U, 2U);
  rows.at(0U, 0U) = 1.0;
  rows.at(1U, 0U) = -1.0;
  rows.at(2U, 1U) = 1.0;
  rows.at(3U, 1U) = -1.0;
  const std::array<Index, 1U> shape{2U};
  const SampleView sample{
      .rows = rows.view(), .observation_shape = shape, .valid = {}};
  Vector target(2U);
  target.at(0U) = 1.0;
  const SolvePolicy solvePolicy{.iteration = {},
                                .rank_abs = 0.0,
                                .rank_rel = 1.0e-12,
                                .reciprocal_condition_floor = 1.0e-12,
                                .rank = RankPolicy::reject,
                                .restart = 0U};
  const auto result =
      hotellingT2(sample, target.view(), NormalIID{true}, solvePolicy,
                  Limits{.elements = 64U, .bytes = 4096U, .evaluations = 64U});
  VSS_CHECK(result.hasValue());
  VSS_CHECK(std::abs(result.value().statistic - 6.0) < 1.0e-12);
  VSS_CHECK(result.value().p_value.has_value());
  if (!result.value().p_value.has_value()) {
    VSS_CHECK(false);
    return;
  }
  VSS_CHECK(std::abs(result.value().p_value.value_or(
                         std::numeric_limits<Scalar>::quiet_NaN()) -
                     (1.0 / 3.0)) < 1.0e-12);
  VSS_CHECK(!result.value().effective_df.has_value());
  VSS_CHECK(!hotellingT2(sample, target.view(), NormalIID{false}, solvePolicy,
                         Limits{64U, 4096U, 64U})
                 .hasValue());
}

void hotellingT2HasDeclaredGaussianNullRejectionRate() {
  // A fixed seed makes the statistical acceptance case reproducible; this is
  // not a security RNG.
  // NOLINTNEXTLINE(cert-msc32-c,cert-msc51-cpp)
  std::mt19937_64 generator(0x5a17c9e3ULL);
  const auto standardNormal = [&]() {
    const Scalar u1 =
        (static_cast<Scalar>(generator() >> 11U) + 0.5) / 9007199254740992.0;
    const Scalar u2 =
        (static_cast<Scalar>(generator() >> 11U) + 0.5) / 9007199254740992.0;
    return std::sqrt(-2.0 * std::log(u1)) *
           std::cos(2.0 * std::acos(-1.0) * u2);
  };
  const SolvePolicy solvePolicy{.iteration = {},
                                .rank_abs = 0.0,
                                .rank_rel = 1.0e-12,
                                .reciprocal_condition_floor = 1.0e-12,
                                .rank = RankPolicy::reject,
                                .restart = 0U};
  Index rejected = 0U;
  for (Index trial = 0U; trial < 512U; ++trial) {
    Matrix rows(4U, 2U);
    for (Index i = 0U; i < 4U; ++i) {
      rows.at(i, 0U) = standardNormal();
      rows.at(i, 1U) = standardNormal();
    }
    const std::array<Index, 1U> shape{2U};
    const SampleView sample{
        .rows = rows.view(), .observation_shape = shape, .valid = {}};
    Vector target(2U);
    const auto result = hotellingT2(
        sample, target.view(), NormalIID{true}, solvePolicy,
        Limits{.elements = 64U, .bytes = 4096U, .evaluations = 64U});
    VSS_CHECK(result.hasValue());
    if (!result.value().p_value.has_value()) {
      VSS_CHECK(false);
      continue;
    }
    rejected += result.value().p_value.value_or(
                    std::numeric_limits<Scalar>::quiet_NaN()) <= (1.0 / 3.0)
                    ? 1U
                    : 0U;
  }
  const Scalar rate = static_cast<Scalar>(rejected) / 512.0;
  VSS_CHECK(std::abs(rate - (1.0 / 3.0)) <= 0.13);
}

void ljungBoxReportsUncalibratedStatisticAndDeclaredTails() {
  const std::array<Scalar, 3U> zeroCorrelation{1.0, 0.0, -1.0};
  const auto zero =
      ljungBox(ConstVectorView::create(zeroCorrelation, 3U).value(), 1U, 0U,
               Limits{.elements = 8U, .bytes = 128U, .evaluations = 8U});
  VSS_CHECK(zero.hasValue());
  VSS_CHECK(zero.value().statistic == 0.0);
  VSS_CHECK(zero.value().effective_df == 1.0);
  VSS_CHECK(!zero.value().p_value.has_value());

  const std::array<Scalar, 3U> correlated{0.0, 1.0, 2.0};
  const auto uncalibrated =
      ljungBox(ConstVectorView::create(correlated, 3U).value(), 2U, 0U,
               Limits{.elements = 8U, .bytes = 128U, .evaluations = 8U});
  VSS_CHECK(uncalibrated.hasValue());
  VSS_CHECK(std::abs(uncalibrated.value().statistic - 3.75) < 1.0e-12);
  VSS_CHECK(!uncalibrated.value().p_value.has_value());
  const auto whiteNoise =
      ljungBox(ConstVectorView::create(correlated, 3U).value(), 2U, 0U,
               LjungBoxReference::white_noise,
               Limits{.elements = 8U, .bytes = 128U, .evaluations = 8U});
  VSS_CHECK(whiteNoise.hasValue());
  VSS_CHECK(std::abs(whiteNoise.value().p_value.value_or(
                         std::numeric_limits<Scalar>::quiet_NaN()) -
                     std::exp(-1.875)) < 1.0e-12);
  const auto fitted =
      ljungBox(ConstVectorView::create(correlated, 3U).value(), 2U, 1U,
               LjungBoxReference::fitted_arma,
               Limits{.elements = 8U, .bytes = 128U, .evaluations = 8U});
  VSS_CHECK(fitted.hasValue());
  VSS_CHECK(std::abs(fitted.value().p_value.value_or(
                         std::numeric_limits<Scalar>::quiet_NaN()) -
                     std::erfc(std::sqrt(1.875))) < 1.0e-12);
  const auto invalidReference =
      ljungBox(ConstVectorView::create(correlated, 3U).value(), 2U, 1U,
               LjungBoxReference::white_noise,
               Limits{.elements = 8U, .bytes = 128U, .evaluations = 8U});
  VSS_CHECK(!invalidReference.hasValue());
}

void covarianceEstimatorUncertaintyMatchesWickIdentityAndSelection() {
  Matrix scalar(1U, 1U, 4.0);
  const CovarianceUncertaintySpec allScalar{
      .premise = NormalIID{true}, .plug_in = false, .selected = {}};
  const auto scalarUncertainty = covarianceEstimatorUncertainty(
      scalar.view(), 5U, allScalar,
      Limits{.elements = 16U, .bytes = 1024U, .evaluations = 16U});
  VSS_CHECK(scalarUncertainty.hasValue());
  VSS_CHECK(scalarUncertainty.value().value.rows() == 1U);
  VSS_CHECK(scalarUncertainty.value().value.at(0U, 0U) == 8.0);
  VSS_CHECK(scalarUncertainty.value().diagnostics.estimand ==
            Estimand::estimate);
  VSS_CHECK(scalarUncertainty.value().diagnostics.algorithm ==
            "Gaussian-IID model covariance of covariance");
  VSS_CHECK(scalarUncertainty.value().diagnostics.premises.find("true Sigma") !=
            std::string::npos);
  VSS_CHECK(!scalarUncertainty.value().error_covariance.has_value());

  Matrix diagonal(2U, 2U);
  diagonal.at(0U, 0U) = 1.0;
  diagonal.at(1U, 1U) = 2.0;
  const std::array<CovarianceEntry, 3U> selected{
      CovarianceEntry{.row = 0U, .column = 0U},
      CovarianceEntry{.row = 1U, .column = 1U},
      CovarianceEntry{.row = 0U, .column = 1U}};
  const CovarianceUncertaintySpec selection{
      .premise = NormalIID{true}, .plug_in = false, .selected = selected};
  const auto result = covarianceEstimatorUncertainty(
      diagonal.view(), 5U, selection,
      Limits{.elements = 16U, .bytes = 1024U, .evaluations = 16U});
  VSS_CHECK(result.hasValue());
  VSS_CHECK(result.value().value.rows() == 3U);
  VSS_CHECK(std::abs(result.value().value.at(0U, 0U) - 0.5) < 1.0e-12);
  VSS_CHECK(std::abs(result.value().value.at(1U, 1U) - 2.0) < 1.0e-12);
  VSS_CHECK(std::abs(result.value().value.at(2U, 2U) - 0.5) < 1.0e-12);
  const std::array<std::array<Scalar, 3U>, 3U> expected{{
      {{0.5, 0.0, 0.0}},
      {{0.0, 2.0, 0.0}},
      {{0.0, 0.0, 0.5}},
  }};
  for (Index row = 0U; row < 3U; ++row) {
    for (Index column = 0U; column < 3U; ++column) {
      VSS_CHECK(std::abs(result.value().value.at(row, column) -
                         expected.at(row).at(column)) < 1.0e-12);
    }
  }
  Matrix correlated(2U, 2U);
  correlated.at(0U, 0U) = 1.0;
  correlated.at(0U, 1U) = 0.5;
  correlated.at(1U, 0U) = 0.5;
  correlated.at(1U, 1U) = 2.0;
  const std::array<CovarianceEntry, 3U> permuted{
      CovarianceEntry{.row = 0U, .column = 1U},
      CovarianceEntry{.row = 1U, .column = 1U},
      CovarianceEntry{.row = 0U, .column = 0U}};
  const CovarianceUncertaintySpec permutedSelection{
      .premise = NormalIID{true}, .plug_in = false, .selected = permuted};
  const auto permutedResult = covarianceEstimatorUncertainty(
      correlated.view(), 5U, permutedSelection,
      Limits{.elements = 16U, .bytes = 1024U, .evaluations = 16U});
  VSS_CHECK(permutedResult.hasValue());
  if (permutedResult) {
    const std::array<std::array<Scalar, 3U>, 3U> permutedExpected{{
        {{0.5625, 0.5, 0.25}},
        {{0.5, 2.0, 0.125}},
        {{0.25, 0.125, 0.5}},
    }};
    for (Index row = 0U; row < 3U; ++row) {
      for (Index column = 0U; column < 3U; ++column) {
        VSS_CHECK(std::abs(permutedResult.value().value.at(row, column) -
                           permutedExpected.at(row).at(column)) < 1.0e-12);
      }
    }
  }
  const CovarianceUncertaintySpec noPremise{
      .premise = NormalIID{false}, .plug_in = false, .selected = selected};
  const auto rejectedPremise = covarianceEstimatorUncertainty(
      diagonal.view(), 5U, noPremise, Limits{16U, 1024U, 16U});
  VSS_CHECK(!rejectedPremise.hasValue());
  VSS_CHECK(rejectedPremise.status().code() == ErrorCode::InvalidDomain);
  const auto insufficientRows = covarianceEstimatorUncertainty(
      diagonal.view(), 1U, selection, Limits{16U, 1024U, 16U});
  VSS_CHECK(!insufficientRows.hasValue());
  VSS_CHECK(insufficientRows.status().code() == ErrorCode::InvalidDomain);
  const auto capped = covarianceEstimatorUncertainty(
      diagonal.view(), 5U, allScalar,
      Limits{.elements = 1U, .bytes = 8U, .evaluations = 1U});
  VSS_CHECK(!capped.hasValue());
  VSS_CHECK(capped.status().code() == ErrorCode::ResourceLimit);
}

void covarianceBootstrapResamplesWholeRows() {
  Matrix rows(3U, 2U);
  for (Index i = 0U; i < 3U; ++i) {
    rows.at(i, 0U) = static_cast<Scalar>(i + 1U);
    rows.at(i, 1U) = 2.0 * rows.at(i, 0U);
  }
  const std::array<Index, 1U> shape{2U};
  const SampleView sample{
      .rows = rows.view(), .observation_shape = shape, .valid = {}};
  const BootstrapPolicy policy{.kind = BootstrapKind::iid,
                               .block_length = 1U,
                               .draws = 32U,
                               .confidence = 0.8,
                               .interval = QuantileInterval::percentile,
                               .invalid = InvalidDraw::reject};
  probability::Rng rng(71U);
  const auto result = bootstrapCovarianceUncertainty(
      sample, policy, rng,
      Limits{.elements = 4096U, .bytes = 32768U, .evaluations = 4096U});
  VSS_CHECK(result.hasValue());
  VSS_CHECK(result.value().estimates.rows() == 32U);
  VSS_CHECK(result.value().estimates.columns() == 4U);
  VSS_CHECK(result.value().intervals.rows() == 4U);
  VSS_CHECK(result.value().intervals.columns() == 2U);
  for (Index i = 0U; i < result.value().estimates.rows(); ++i) {
    const Scalar variance = result.value().estimates.at(i, 0U);
    VSS_CHECK(std::abs(result.value().estimates.at(i, 1U) - (2.0 * variance)) <
              1.0e-12);
    VSS_CHECK(std::abs(result.value().estimates.at(i, 3U) - (4.0 * variance)) <
              1.0e-12);
  }
  VSS_CHECK(result.value().rejected == 0U);
  for (Index endpoint = 0U; endpoint < 2U; ++endpoint) {
    VSS_CHECK(std::abs(result.value().intervals.at(1U, endpoint) -
                       (2.0 * result.value().intervals.at(0U, endpoint))) <
              1.0e-12);
    VSS_CHECK(std::abs(result.value().intervals.at(3U, endpoint) -
                       (4.0 * result.value().intervals.at(0U, endpoint))) <
              1.0e-12);
  }

  Matrix constantRows(3U, 2U);
  for (Index row = 0U; row < constantRows.rows(); ++row) {
    constantRows.at(row, 0U) = 4.0;
    constantRows.at(row, 1U) = -2.0;
  }
  const SampleView constantSample{
      .rows = constantRows.view(), .observation_shape = shape, .valid = {}};
  probability::Rng constantRng(72U);
  const auto constant = bootstrapCovarianceUncertainty(
      constantSample, policy, constantRng,
      Limits{.elements = 4096U, .bytes = 32768U, .evaluations = 4096U});
  VSS_CHECK(constant.hasValue());
  if (constant) {
    VSS_CHECK(constant.value().estimates.rows() == policy.draws);
    VSS_CHECK(constant.value().estimates.columns() == 4U);
    VSS_CHECK(constant.value().intervals.rows() == 4U);
    VSS_CHECK(constant.value().intervals.columns() == 2U);
    VSS_CHECK(constant.value().rejected == 0U);
    for (Index row = 0U; row < constant.value().estimates.rows(); ++row) {
      for (Index column = 0U; column < constant.value().estimates.columns();
           ++column) {
        VSS_CHECK(constant.value().estimates.at(row, column) == 0.0);
      }
    }
    for (Index row = 0U; row < constant.value().intervals.rows(); ++row) {
      for (Index endpoint = 0U; endpoint < constant.value().intervals.columns();
           ++endpoint) {
        VSS_CHECK(constant.value().intervals.at(row, endpoint) == 0.0);
      }
    }
  }
}

void informationCriteriaAndGoodnessStatisticsMatchReferences() {
  VSS_CHECK(aic(-10.0, 2U).value() == 24.0);
  VSS_CHECK(std::abs(bic(-10.0, 2U, 4U).value() -
                     (20.0 + 2.0 * std::log(4.0))) < 1.0e-12);
  VSS_CHECK(aic(std::numeric_limits<Scalar>::infinity(), 0U).status().code() ==
            ErrorCode::NonFiniteInput);
  VSS_CHECK(aic(std::numeric_limits<Scalar>::max(), 0U).status().code() ==
            ErrorCode::NonFiniteResult);
  VSS_CHECK(bic(-1.0, 1U, 0U).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(bic(std::numeric_limits<Scalar>::max(), 0U, 1U).status().code() ==
            ErrorCode::NonFiniteResult);

  const auto uniform = probability::uniform(0.0, 1.0);
  VSS_CHECK(uniform.hasValue());
  Matrix rows(2U, 1U);
  rows.at(0U, 0U) = 0.25;
  rows.at(1U, 0U) = 0.75;
  const SampleView sample{
      .rows = rows.view(), .observation_shape = {}, .valid = {}};
  probability::Rng rng(22U);
  const GoodnessCalibration statisticOnly{
      .statistic_only = true, .replicates = 0U, .refit_law = {}};
  const auto ksResult =
      ks(sample, uniform.value(), statisticOnly, rng,
         Limits{.elements = 32U, .bytes = 4096U, .evaluations = 100U});
  VSS_CHECK(ksResult.hasValue());
  VSS_CHECK(ksResult.value().statistic == 0.25);
  VSS_CHECK(!ksResult.value().p_value.has_value());
  VSS_CHECK(!ksResult.value().effective_df.has_value());
  VSS_CHECK(!ksResult.value().sampling_error.has_value());
  rows.at(0U, 0U) = 0.5;
  rows.at(1U, 0U) = 0.5;
  const auto tiedKs =
      ks(sample, uniform.value(), statisticOnly, rng,
         Limits{.elements = 32U, .bytes = 4096U, .evaluations = 100U});
  VSS_CHECK(tiedKs.hasValue());
  VSS_CHECK(!tiedKs.value().p_value.has_value());
  VSS_CHECK(!tiedKs.value().effective_df.has_value());
  VSS_CHECK(!tiedKs.value().sampling_error.has_value());
  VSS_CHECK(tiedKs.value().statistic == 0.5);
  rows.at(0U, 0U) = 1.5;
  rows.at(1U, 0U) = 0.75;
  const auto outsideKs =
      ks(sample, uniform.value(), statisticOnly, rng,
         Limits{.elements = 32U, .bytes = 4096U, .evaluations = 100U});
  VSS_CHECK(outsideKs.hasValue());
  VSS_CHECK(!outsideKs.value().p_value.has_value());
  VSS_CHECK(!outsideKs.value().effective_df.has_value());
  VSS_CHECK(!outsideKs.value().sampling_error.has_value());
  VSS_CHECK(std::isinf(outsideKs.value().statistic));
  rows.at(0U, 0U) = 0.25;
  rows.at(1U, 0U) = 0.75;
  const auto adResult = andersonDarling(
      sample, uniform.value(), statisticOnly, rng,
      Limits{.elements = 32U, .bytes = 4096U, .evaluations = 100U});
  VSS_CHECK(adResult.hasValue());
  const Scalar expectedAd =
      -2.0 - (0.5 * std::log(1.0 / 16.0)) - (1.5 * std::log(9.0 / 16.0));
  VSS_CHECK(std::abs(adResult.value().statistic - expectedAd) < 1.0e-12);

  rows.at(0U, 0U) = 0.0;
  const auto boundary = andersonDarling(
      sample, uniform.value(), statisticOnly, rng,
      Limits{.elements = 32U, .bytes = 4096U, .evaluations = 100U});
  VSS_CHECK(boundary.hasValue());
  VSS_CHECK(std::isinf(boundary.value().statistic));

  rows.at(0U, 0U) = 0.0;
  rows.at(1U, 0U) = 1.0;
  const SampleView bernoulliSample{
      .rows = rows.view(), .observation_shape = {}, .valid = {}};
  const auto bernoulli = probability::bernoulli(0.5);
  VSS_CHECK(bernoulli.hasValue());
  const auto discreteAd = andersonDarling(
      bernoulliSample, bernoulli.value(), statisticOnly, rng,
      Limits{.elements = 32U, .bytes = 4096U, .evaluations = 100U});
  VSS_CHECK(discreteAd.hasValue());
  VSS_CHECK(discreteAd.value().statistic == 0.0);
  const auto discreteKs =
      ks(bernoulliSample, bernoulli.value(), statisticOnly, rng,
         Limits{.elements = 32U, .bytes = 4096U, .evaluations = 100U});
  VSS_CHECK(discreteKs.hasValue());
  VSS_CHECK(discreteKs.value().statistic == 0.0);

  rows.at(0U, 0U) = 1.0;
  rows.at(1U, 0U) = 1.0;
  const SampleView bernoulliTail{
      .rows = rows.view(), .observation_shape = {}, .valid = {}};
  const auto discreteTailAd = andersonDarling(
      bernoulliTail, bernoulli.value(), statisticOnly, rng,
      Limits{.elements = 32U, .bytes = 4096U, .evaluations = 100U});
  VSS_CHECK(discreteTailAd.hasValue());
  VSS_CHECK(discreteTailAd.value().statistic == 1.0);

  const std::array<Scalar, 2U> atomLocations{0.5, 1.5};
  const std::array<Scalar, 2U> atomMasses{0.5, 0.5};
  const auto empiricalLaw = probability::empirical(
      ConstVectorView::create(atomLocations, 2U).value(),
      ConstVectorView::create(atomMasses, 2U).value(),
      Limits{.elements = 16U, .bytes = 1024U, .evaluations = 16U});
  VSS_CHECK(empiricalLaw.hasValue());
  const auto finiteAtoms = empiricalLaw.value().finiteAtoms();
  VSS_CHECK(finiteAtoms.locations.size() == 2U);
  VSS_CHECK(finiteAtoms.masses.size() == 2U);
  VSS_CHECK(finiteAtoms.locations[0U] == 0.5);
  VSS_CHECK(finiteAtoms.masses[1U] == 0.5);
  rows.at(0U, 0U) = 0.5;
  rows.at(1U, 0U) = 1.5;
  const SampleView empiricalSample{
      .rows = rows.view(), .observation_shape = {}, .valid = {}};
  const auto empiricalKs =
      ks(empiricalSample, empiricalLaw.value(), statisticOnly, rng,
         Limits{.elements = 32U, .bytes = 4096U, .evaluations = 100U});
  VSS_CHECK(empiricalKs.hasValue());
  VSS_CHECK(empiricalKs.value().statistic == 0.0);
  const auto empiricalAd = andersonDarling(
      empiricalSample, empiricalLaw.value(), statisticOnly, rng,
      Limits{.elements = 32U, .bytes = 4096U, .evaluations = 100U});
  VSS_CHECK(empiricalAd.hasValue());
  VSS_CHECK(empiricalAd.value().statistic == 0.0);

  const auto poisson = probability::poisson(1.0);
  VSS_CHECK(poisson.hasValue());
  rows.at(0U, 0U) = 0.0;
  rows.at(1U, 0U) = 1.0;
  const SampleView poissonSample{
      .rows = rows.view(), .observation_shape = {}, .valid = {}};
  const auto poissonAd = andersonDarling(
      poissonSample, poisson.value(), statisticOnly, rng,
      Limits{.elements = 32U, .bytes = 4096U, .evaluations = 256U});
  VSS_CHECK(poissonAd.hasValue());
  VSS_CHECK(std::abs(poissonAd.value().statistic - 0.35408100975136214) <
            1.0e-12);

  const std::array<Scalar, 1U> singleAtom{4.5};
  const std::array<Scalar, 1U> unitMass{1.0};
  const auto pointMass = probability::empirical(
      ConstVectorView::create(singleAtom, 1U).value(),
      ConstVectorView::create(unitMass, 1U).value(),
      Limits{.elements = 8U, .bytes = 512U, .evaluations = 8U});
  VSS_CHECK(pointMass.hasValue());
  rows.at(0U, 0U) = 4.5;
  rows.at(1U, 0U) = 4.5;
  const SampleView pointSample{
      .rows = rows.view(), .observation_shape = {}, .valid = {}};
  const auto pointKs =
      ks(pointSample, pointMass.value(), statisticOnly, rng,
         Limits{.elements = 32U, .bytes = 4096U, .evaluations = 100U});
  const auto pointAd = andersonDarling(
      pointSample, pointMass.value(), statisticOnly, rng,
      Limits{.elements = 32U, .bytes = 4096U, .evaluations = 100U});
  VSS_CHECK(pointKs.hasValue() && pointKs.value().statistic == 0.0);
  VSS_CHECK(pointAd.hasValue() && pointAd.value().statistic == 0.0);
  rows.at(1U, 0U) = 4.0;
  const auto outsidePoint = andersonDarling(
      pointSample, pointMass.value(), statisticOnly, rng,
      Limits{.elements = 32U, .bytes = 4096U, .evaluations = 100U});
  VSS_CHECK(outsidePoint.hasValue());
  VSS_CHECK(std::isinf(outsidePoint.value().statistic));
}

void goodnessCalibrationRefitsObservedAndEveryReplicate() {
  const auto normal = probability::normal(0.0, 1.0);
  VSS_CHECK(normal.hasValue());
  Matrix rows(3U, 1U);
  rows.at(0U, 0U) = -1.0;
  rows.at(1U, 0U) = 0.0;
  rows.at(2U, 0U) = 1.0;
  const SampleView sample{
      .rows = rows.view(), .observation_shape = {}, .valid = {}};
  Index calls = 0U;
  const GoodnessCalibration calibration{
      .statistic_only = false,
      .replicates = 8U,
      .refit_law = [&calls](ConstVectorView values) {
        ++calls;
        Scalar mean = 0.0;
        for (Index i = 0U; i < values.size(); ++i) {
          mean += values.at(i) / static_cast<Scalar>(values.size());
        }
        return probability::normal(mean, 1.0);
      }};
  probability::Rng rng(551U);
  const auto result =
      ks(sample, normal.value(), calibration, rng,
         Limits{.elements = 128U, .bytes = 16384U, .evaluations = 1000U});
  VSS_CHECK(result.hasValue());
  VSS_CHECK(calls == 9U);
  VSS_CHECK(result.value().calibration_method ==
            "approximate_composite_bootstrap");
  VSS_CHECK(result.value().sampling_error.has_value());

  Index failedCalls = 0U;
  const GoodnessCalibration failedCalibration{
      .statistic_only = false,
      .replicates = 8U,
      .refit_law = [&failedCalls](ConstVectorView) {
        ++failedCalls;
        return Result<probability::Distribution>::failure(
            ErrorCode::InvalidDomain, "scripted refit failure");
      }};
  const auto failed =
      ks(sample, normal.value(), failedCalibration, rng,
         Limits{.elements = 128U, .bytes = 16384U, .evaluations = 1000U});
  VSS_CHECK(!failed.hasValue());
  VSS_CHECK(failed.status().code() == ErrorCode::CallbackFailure);
  VSS_CHECK(failedCalls == 1U);

  Index replicateCalls = 0U;
  const GoodnessCalibration failedReplicate{
      .statistic_only = false,
      .replicates = 8U,
      .refit_law = [&replicateCalls](ConstVectorView) {
        ++replicateCalls;
        if (replicateCalls == 2U) {
          return Result<probability::Distribution>::failure(
              ErrorCode::InvalidDomain, "scripted replicate refit failure");
        }
        return probability::normal(0.0, 1.0);
      }};
  probability::Rng failedRng(771U);
  probability::Rng expectedRng(771U);
  const auto failedGenerated =
      ks(sample, normal.value(), failedReplicate, failedRng,
         Limits{.elements = 128U, .bytes = 16384U, .evaluations = 1000U});
  VSS_CHECK(!failedGenerated.hasValue());
  VSS_CHECK(failedGenerated.status().code() == ErrorCode::CallbackFailure);
  VSS_CHECK(replicateCalls == 2U);
  // One generated sample precedes the failed refit; no retry consumes draws.
  for (Index i = 0U; i < rows.rows(); ++i) {
    static_cast<void>(expectedRng.next());
  }
  VSS_CHECK(failedRng.next() == expectedRng.next());
}

void andersonDarlingCalibrationMatchesIndependentReferences() {
  constexpr Limits limits{
      .elements = 128U, .bytes = 16384U, .evaluations = 1000U};
  Matrix rows(2U, 1U);
  rows.at(0U, 0U) = 0.25;
  rows.at(1U, 0U) = 0.75;
  const SampleView sample{
      .rows = rows.view(), .observation_shape = {}, .valid = {}};
  const auto uniform = probability::uniform(0.0, 1.0);
  VSS_CHECK(uniform.hasValue());
  if (!uniform) {
    return;
  }
  constexpr Index replicates = 16U;
  Index calls = 0U;
  const GoodnessCalibration calibration{.statistic_only = false,
                                        .replicates = replicates,
                                        .refit_law = [&calls](ConstVectorView) {
                                          ++calls;
                                          return probability::uniform(0.0, 1.0);
                                        }};
  probability::Rng rng(551U);
  const auto result =
      andersonDarling(sample, uniform.value(), calibration, rng, limits);
  VSS_CHECK(result.hasValue());
  VSS_CHECK(calls == replicates + 1U);
  if (!result) {
    return;
  }
  // Independent continuous AD formula, replaying the specified uniform stream.
  const auto uniformAd = [](Scalar a, Scalar b) {
    if (b < a) {
      std::swap(a, b);
    }
    return -2.0 - (0.5 * (std::log(a) + std::log1p(-b))) -
           (1.5 * (std::log(b) + std::log1p(-a)));
  };
  const Scalar observed = uniformAd(0.25, 0.75);
  const ProbabilityPolicy samplingPolicy{.iteration = {.abs = 1.0e-13,
                                                       .rel = 1.0e-11,
                                                       .max_iterations = 4096U,
                                                       .max_evaluations = 4096U,
                                                       .bracket = std::nullopt},
                                         .max_draws = 1U,
                                         .abs_log_error = 1.0e-11};
  probability::Rng replay(551U);
  Index exceedances = 0U;
  for (Index b = 0U; b < replicates; ++b) {
    const auto x = probability::sample(uniform.value(), replay, samplingPolicy);
    const auto y = probability::sample(uniform.value(), replay, samplingPolicy);
    VSS_CHECK(x.hasValue() && y.hasValue());
    if (!x || !y) {
      return;
    }
    exceedances += uniformAd(x.value(), y.value()) >= observed ? 1U : 0U;
  }
  const Scalar expectedP = static_cast<Scalar>(1U + exceedances) /
                           static_cast<Scalar>(1U + replicates);
  VSS_CHECK(std::abs(result.value().statistic - observed) < 1.0e-12);
  VSS_CHECK(result.value().p_value == expectedP);
  VSS_CHECK(result.value().calibration_method ==
            "approximate_composite_bootstrap");
  VSS_CHECK(rng.next() == replay.next());

  const auto bernoulli = probability::bernoulli(0.5);
  VSS_CHECK(bernoulli.hasValue());
  if (!bernoulli) {
    return;
  }
  rows.at(0U, 0U) = 0.0;
  rows.at(1U, 0U) = 1.0;
  Index discreteCalls = 0U;
  const GoodnessCalibration fitted{
      .statistic_only = false,
      .replicates = replicates,
      .refit_law = [&discreteCalls](ConstVectorView values) {
        ++discreteCalls;
        return probability::bernoulli((values.at(0U) + values.at(1U)) / 2.0);
      }};
  probability::Rng discreteRng(42U);
  const auto discrete =
      andersonDarling(sample, bernoulli.value(), fitted, discreteRng, limits);
  VSS_CHECK(discrete.hasValue());
  VSS_CHECK(discreteCalls == replicates + 1U);
  // Enumerate all four ordered Bernoulli samples. Refitting gives p=k/2,
  // so the right-CDF discrepancy is zero in every case, including point
  // masses. Inclusive ties therefore give (1+B)/(1+B) = 1.
  for (const Scalar a : {0.0, 1.0}) {
    for (const Scalar b : {0.0, 1.0}) {
      rows.at(0U, 0U) = a;
      rows.at(1U, 0U) = b;
      const auto law = probability::bernoulli((a + b) / 2.0);
      VSS_CHECK(law.hasValue());
      if (law) {
        const GoodnessCalibration statisticOnly{
            .statistic_only = true, .replicates = 0U, .refit_law = {}};
        const auto statistic = andersonDarling(
            sample, law.value(), statisticOnly, discreteRng, limits);
        VSS_CHECK(statistic.hasValue());
        if (statistic) {
          VSS_CHECK(statistic.value().statistic == 0.0);
        }
      }
    }
  }
  if (discrete) {
    VSS_CHECK(discrete.value().statistic == 0.0);
    VSS_CHECK(discrete.value().p_value == 1.0);
    VSS_CHECK(discrete.value().sampling_error == 0.0);
  }
  Index failedCalls = 0U;
  const GoodnessCalibration failedFit{
      .statistic_only = false,
      .replicates = replicates,
      .refit_law = [&failedCalls](ConstVectorView) {
        ++failedCalls;
        if (failedCalls == 2U) {
          return Result<probability::Distribution>::failure(
              ErrorCode::InvalidDomain, "scripted replicate refit failure");
        }
        return probability::bernoulli(0.5);
      }};
  const auto failed = andersonDarling(sample, bernoulli.value(), failedFit,
                                      discreteRng, limits);
  VSS_CHECK(!failed.hasValue());
  VSS_CHECK(failed.status().code() == ErrorCode::CallbackFailure);
  VSS_CHECK(failedCalls == 2U);
}

void stationarityAdfMatchesIndependentRegressionReferences() {
  const SolvePolicy policy{.iteration = {},
                           .rank_abs = 0.0,
                           .rank_rel = 1.0e-12,
                           .reciprocal_condition_floor = 0.0,
                           .rank = RankPolicy::reject,
                           .restart = 0U};
  const Limits limits{.elements = 4096U, .bytes = 32768U, .evaluations = 4096U};

  const Vector noDeterministic{std::array<Scalar, 4U>{1.0, 2.0, 1.0, 2.0}};
  const auto none = stationarityADF(noDeterministic.view(), 0U,
                                    ADFDeterministic::none, policy, limits);
  VSS_CHECK(none.hasValue());
  if (none.hasValue()) {
    VSS_CHECK(std::abs(none.value().statistic) <= 1.0e-12);
    VSS_CHECK(none.value().effective_df == 2.0);
    VSS_CHECK(!none.value().p_value.has_value());
    VSS_CHECK(!none.value().sampling_error.has_value());
  }

  const Vector intercept{std::array<Scalar, 6U>{1.0, 2.0, 1.0, 2.0, 1.0, 3.0}};
  const auto withIntercept = stationarityADF(
      intercept.view(), 0U, ADFDeterministic::intercept, policy, limits);
  VSS_CHECK(withIntercept.hasValue());
  if (withIntercept.hasValue()) {
    VSS_CHECK(std::abs(withIntercept.value().statistic +
                       std::sqrt(147.0 / 5.0)) <= 1.0e-12);
    VSS_CHECK(withIntercept.value().effective_df == 3.0);
    VSS_CHECK(!withIntercept.value().p_value.has_value());
  }

  const Vector trend{
      std::array<Scalar, 8U>{1.0, 2.0, 1.0, 4.0, 3.0, 2.0, 5.0, 1.0}};
  const auto withLaggedTrend = stationarityADF(
      trend.view(), 1U, ADFDeterministic::intercept_trend, policy, limits);
  VSS_CHECK(withLaggedTrend.hasValue());
  if (withLaggedTrend.hasValue()) {
    VSS_CHECK(std::abs(withLaggedTrend.value().statistic +
                       std::sqrt(77618.0 / 24947.0)) <= 1.0e-12);
    VSS_CHECK(withLaggedTrend.value().effective_df == 2.0);
    VSS_CHECK(!withLaggedTrend.value().p_value.has_value());
  }
}

void stationarityAdfRejectsInsufficientRankAndInvalidResults() {
  const SolvePolicy policy{.iteration = {},
                           .rank_abs = 0.0,
                           .rank_rel = 1.0e-12,
                           .reciprocal_condition_floor = 0.0,
                           .rank = RankPolicy::reject,
                           .restart = 0U};
  const Limits limits{.elements = 4096U, .bytes = 32768U, .evaluations = 4096U};
  const Vector shortSeries{std::array<Scalar, 2U>{1.0, 2.0}};
  const auto insufficient = stationarityADF(
      shortSeries.view(), 0U, ADFDeterministic::none, policy, limits);
  VSS_CHECK(!insufficient.hasValue());
  if (!insufficient.hasValue()) {
    VSS_CHECK(insufficient.status().code() == ErrorCode::InsufficientSamples);
  }

  const Vector constant{std::array<Scalar, 6U>{3.0, 3.0, 3.0, 3.0, 3.0, 3.0}};
  const auto rankDeficient = stationarityADF(
      constant.view(), 0U, ADFDeterministic::intercept, policy, limits);
  VSS_CHECK(!rankDeficient.hasValue());
  if (!rankDeficient.hasValue()) {
    VSS_CHECK(rankDeficient.status().code() == ErrorCode::RankDeficient);
  }

  const Vector exactFit{std::array<Scalar, 5U>{1.0, 2.0, 4.0, 8.0, 16.0}};
  const auto undefined = stationarityADF(
      exactFit.view(), 0U, ADFDeterministic::none, policy, limits);
  VSS_CHECK(!undefined.hasValue());
  if (!undefined.hasValue()) {
    VSS_CHECK(undefined.status().code() == ErrorCode::InvalidDomain);
  }

  volatile const std::uint8_t invalidTagValue = 255U;
  const auto invalidTag = stationarityADF(
      exactFit.view(), 0U,
      // Deliberately form an invalid enumerator to exercise API validation.
      // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
      static_cast<ADFDeterministic>(invalidTagValue), policy, limits);
  VSS_CHECK(!invalidTag.hasValue());
  if (!invalidTag.hasValue()) {
    VSS_CHECK(invalidTag.status().code() == ErrorCode::InvalidDomain);
  }

  const Limits denied{.elements = 0U, .bytes = 0U, .evaluations = 0U};
  const auto resourceLimited = stationarityADF(
      exactFit.view(), 0U, ADFDeterministic::none, policy, denied);
  VSS_CHECK(!resourceLimited.hasValue());
  if (!resourceLimited.hasValue()) {
    VSS_CHECK(resourceLimited.status().code() == ErrorCode::ResourceLimit);
  }

  SolvePolicy invalidPolicy = policy;
  invalidPolicy.iteration.rel = -1.0;
  const auto invalidTolerance = stationarityADF(
      exactFit.view(), 0U, ADFDeterministic::none, invalidPolicy, limits);
  VSS_CHECK(!invalidTolerance.hasValue());
  if (!invalidTolerance.hasValue()) {
    VSS_CHECK(invalidTolerance.status().code() == ErrorCode::InvalidTolerance);
  }

  SolvePolicy strictCondition = policy;
  strictCondition.reciprocal_condition_floor = 1.0;
  const Vector conditionedSeries{
      std::array<Scalar, 6U>{1.0, 2.0, 1.0, 2.0, 1.0, 3.0}};
  const auto illConditioned =
      stationarityADF(conditionedSeries.view(), 0U, ADFDeterministic::intercept,
                      strictCondition, limits);
  VSS_CHECK(!illConditioned.hasValue());
  if (!illConditioned.hasValue()) {
    VSS_CHECK(illConditioned.status().code() == ErrorCode::IllConditioned);
  }
}

} // namespace

int main() {
  varianceIntervalUsesExactNormalIidChiSquareQuantiles();
  varianceIntervalMatchesBothAcceptedNinetyFivePercentFixtures();
  varianceIntervalRejectsInvalidPremisesAndUnrepresentableEndpoints();
  hotellingT2MatchesExactBivariateReference();
  hotellingT2HasDeclaredGaussianNullRejectionRate();
  ljungBoxReportsUncalibratedStatisticAndDeclaredTails();
  covarianceEstimatorUncertaintyMatchesWickIdentityAndSelection();
  covarianceBootstrapResamplesWholeRows();
  informationCriteriaAndGoodnessStatisticsMatchReferences();
  goodnessCalibrationRefitsObservedAndEveryReplicate();
  andersonDarlingCalibrationMatchesIndependentReferences();
  stationarityAdfMatchesIndependentRegressionReferences();
  stationarityAdfRejectsInsufficientRankAndInvalidResults();
}

// VSS-MATH-TRACEABILITY: C039 CASE-C039.S01.chi-square-anchor
// VSS-MATH-TRACEABILITY: C039 CASE-C039.interval-not-standard-uncertainty
// VSS-MATH-TRACEABILITY: C039 CASE-C039.variance-ci.normal-iid
