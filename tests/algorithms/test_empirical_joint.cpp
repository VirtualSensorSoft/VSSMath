#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vss/math/Matrix.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/SampleView.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/probability/DistributionMoments.hpp>
#include <vss/math/probability/Gaussian.hpp>
#include <vss/math/probability/Likelihood.hpp>
#include <vss/math/statistics/Weighted.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

using EmpiricalJointFactory = Result<JointDistribution> (*)(
    const SampleView&, const statistics::WeightSpec&, Limits);
static_assert(std::is_same_v<
              decltype(static_cast<EmpiricalJointFactory>(&empiricalJoint)),
              EmpiricalJointFactory>);

ProbabilityPolicy probabilityPolicy() {
  return {{1.0e-13, 1.0e-13, 1000U, 10000U, std::nullopt}, 10000U, 2.0e-9};
}

void weightedTwoRowLawHasExactQueriesAndMoments() {
  Matrix rows(2U, 2U, 0.0);
  rows.at(0U, 0U) = 0.0;
  rows.at(0U, 1U) = 0.0;
  rows.at(1U, 0U) = 2.0;
  rows.at(1U, 1U) = 4.0;
  const std::array<Index, 1> shape{2U};
  const SampleView observations{rows.view(), shape, {}};
  Vector masses(2U, 0.0);
  masses.at(0U) = 1.0;
  masses.at(1U) = 3.0;
  const ConstVectorView massView = masses.view();
  const statistics::WeightSpec weights{
      WeightRule::empirical, massView, std::nullopt, {}};
  constexpr Limits limits{128U, 8192U, 1000U};

  const auto law = empiricalJoint(observations, weights, limits);
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  VSS_CHECK(law.value().family() == JointFamily::empirical_joint);
  VSS_CHECK(law.value().dimension() == 2U);
  VSS_CHECK(law.value().supportRank() == 0U);
  VSS_CHECK(law.value().degreesOfFreedom() == 0.0);
  VSS_CHECK(law.value().location().size() == 0U);
  VSS_CHECK(law.value().scale().rows() == 0U);
  VSS_CHECK(static_cast<std::uint8_t>(JointFamily::normal) == 0U);
  VSS_CHECK(static_cast<std::uint8_t>(JointFamily::student_t) == 1U);
  VSS_CHECK(static_cast<std::uint8_t>(JointFamily::empirical_joint) == 2U);

  const std::array<Scalar, 2> first{0.0, 0.0};
  const std::array<Scalar, 2> second{2.0, 4.0};
  const std::array<Scalar, 2> absent{0.0, 2.0};
  const auto firstView = ConstVectorView::create(first, 2U);
  const auto secondView = ConstVectorView::create(second, 2U);
  const auto absentView = ConstVectorView::create(absent, 2U);
  const auto firstLogMass =
      logLikelihood(law.value(), firstView.value(), probabilityPolicy());
  const auto secondLogMass =
      logLikelihood(law.value(), secondView.value(), probabilityPolicy());
  const auto absentLogMass =
      logLikelihood(law.value(), absentView.value(), probabilityPolicy());
  VSS_CHECK(firstLogMass.hasValue() && secondLogMass.hasValue() &&
            absentLogMass.hasValue());
  if (firstLogMass && secondLogMass && absentLogMass) {
    VSS_CHECK(std::abs(firstLogMass.value() - std::log(0.25)) < 1.0e-14);
    VSS_CHECK(std::abs(secondLogMass.value() - std::log(0.75)) < 1.0e-14);
    VSS_CHECK(absentLogMass.value() ==
              -std::numeric_limits<Scalar>::infinity());
  }
  const std::array<Scalar, 1> wrongDimension{0.0};
  const std::array<Scalar, 2> nonfiniteQuery{
      std::numeric_limits<Scalar>::infinity(), 0.0};
  const auto wrongDimensionView = ConstVectorView::create(wrongDimension, 1U);
  const auto nonfiniteQueryView = ConstVectorView::create(nonfiniteQuery, 2U);
  VSS_CHECK(logLikelihood(law.value(), wrongDimensionView.value(),
                          probabilityPolicy())
                .status()
                .code() == ErrorCode::DimensionMismatch);
  VSS_CHECK(logLikelihood(law.value(), nonfiniteQueryView.value(),
                          probabilityPolicy())
                .status()
                .code() == ErrorCode::NonFiniteInput);

  JointDistribution copied = law.value();
  JointDistribution moved = std::move(copied);
  const auto movedLogMass =
      logLikelihood(moved, firstView.value(), probabilityPolicy());
  VSS_CHECK(movedLogMass.hasValue());
  if (movedLogMass) {
    VSS_CHECK(std::abs(movedLogMass.value() - std::log(0.25)) < 1.0e-14);
  }
  VSS_CHECK(logLikelihood(copied, firstView.value(), probabilityPolicy())
                .status()
                .code() == ErrorCode::InvalidDomain);

  const auto expectedMean =
      mean(law.value(), probabilityPolicy(), {16U, 1024U, 1000U});
  const auto expectedCovariance = probability::covariance(
      law.value(), probabilityPolicy(), {32U, 2048U, 1000U});
  VSS_CHECK(expectedMean.hasValue() && expectedCovariance.hasValue());
  if (expectedMean && expectedCovariance) {
    VSS_CHECK(std::abs(expectedMean.value().at(0U) - 1.5) < 1.0e-14);
    VSS_CHECK(std::abs(expectedMean.value().at(1U) - 3.0) < 1.0e-14);
    VSS_CHECK(std::abs(expectedCovariance.value().at(0U, 0U) - 0.75) < 1.0e-14);
    VSS_CHECK(std::abs(expectedCovariance.value().at(0U, 1U) - 1.5) < 1.0e-14);
    VSS_CHECK(std::abs(expectedCovariance.value().at(1U, 0U) - 1.5) < 1.0e-14);
    VSS_CHECK(std::abs(expectedCovariance.value().at(1U, 1U) - 3.0) < 1.0e-14);
  }
}

void duplicateRowsZeroMassAndCopyOwnTheirData() {
  Matrix rows(4U, 2U, 0.0);
  rows.at(0U, 0U) = -0.0;
  rows.at(0U, 1U) = 0.0;
  rows.at(1U, 0U) = 0.0;
  rows.at(1U, 1U) = -0.0;
  rows.at(2U, 0U) = 1.0;
  rows.at(2U, 1U) = 2.0;
  rows.at(3U, 0U) = 9.0;
  rows.at(3U, 1U) = 10.0;
  const std::array<Index, 1> shape{2U};
  const SampleView observations{rows.view(), shape, {}};
  Vector masses(4U, 1.0);
  masses.at(3U) = 0.0;
  const ConstVectorView massView = masses.view();
  const statistics::WeightSpec weights{.rule = WeightRule::empirical,
                                       .rowWeights = massView,
                                       .componentWeights = std::nullopt,
                                       .frequencyCounts = {}};
  const auto law = empiricalJoint(observations, weights, {32U, 4096U, 100U});
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  const JointDistribution retained = law.value();

  rows.at(0U, 0U) = 100.0;
  rows.at(0U, 1U) = 100.0;
  masses.at(0U) = 0.0;
  masses.at(1U) = 0.0;
  const std::array<Scalar, 2> atom{0.0, 0.0};
  const std::array<Scalar, 2> offSupport{0.0, 2.0};
  const std::array<Scalar, 2> zeroMassTuple{9.0, 10.0};
  const auto atomView = ConstVectorView::create(atom, 2U);
  const auto offSupportView = ConstVectorView::create(offSupport, 2U);
  const auto zeroMassView = ConstVectorView::create(zeroMassTuple, 2U);
  const auto atomLogMass =
      logLikelihood(retained, atomView.value(), probabilityPolicy());
  const auto absentLogMass =
      logLikelihood(retained, offSupportView.value(), probabilityPolicy());
  const auto zeroLogMass =
      logLikelihood(retained, zeroMassView.value(), probabilityPolicy());
  VSS_CHECK(atomLogMass.hasValue() && absentLogMass.hasValue() &&
            zeroLogMass.hasValue());
  if (atomLogMass && absentLogMass && zeroLogMass) {
    VSS_CHECK(std::abs(atomLogMass.value() - std::log(2.0 / 3.0)) < 1.0e-14);
    VSS_CHECK(absentLogMass.value() ==
              -std::numeric_limits<Scalar>::infinity());
    VSS_CHECK(zeroLogMass.value() == -std::numeric_limits<Scalar>::infinity());
  }
  VSS_CHECK(retained.dimension() == 2U);
  VSS_CHECK(retained.location().size() == 0U);
  VSS_CHECK(retained.scale().rows() == 0U && retained.scale().columns() == 0U);
}

void constructorRejectsInvalidShapesMasksAndWeights() {
  Matrix rows(2U, 2U, 1.0);
  const std::array<Index, 1> validShape{2U};
  Vector weights(2U, 1.0);
  const ConstVectorView weightView = weights.view();
  const statistics::WeightSpec empirical{.rule = WeightRule::empirical,
                                         .rowWeights = weightView,
                                         .componentWeights = std::nullopt,
                                         .frequencyCounts = {}};
  constexpr Limits limits{64U, 4096U, 100U};

  const std::array<Index, 1> wrongShape{3U};
  const SampleView shapeMismatch{rows.view(), wrongShape, {}};
  VSS_CHECK(empiricalJoint(shapeMismatch, empirical, limits).status().code() ==
            ErrorCode::DimensionMismatch);
  const std::array<Index, 1> zeroExtent{0U};
  const SampleView zeroShape{rows.view(), zeroExtent, {}};
  VSS_CHECK(empiricalJoint(zeroShape, empirical, limits).status().code() ==
            ErrorCode::InvalidExtent);
  const std::array<Index, 2> overflowingShape{std::numeric_limits<Index>::max(),
                                              2U};
  const SampleView overflowing{rows.view(), overflowingShape, {}};
  VSS_CHECK(empiricalJoint(overflowing, empirical, limits).status().code() ==
            ErrorCode::SizeOverflow);

  const std::array<std::uint8_t, 4> cellMask{1U, 1U, 1U, 0U};
  const SampleView masked{rows.view(), validShape, cellMask};
  VSS_CHECK(empiricalJoint(masked, empirical, limits).status().code() ==
            ErrorCode::InvalidDomain);

  Vector shortWeights(1U, 1.0);
  const ConstVectorView shortWeightView = shortWeights.view();
  const statistics::WeightSpec wrongCount{.rule = WeightRule::empirical,
                                          .rowWeights = shortWeightView,
                                          .componentWeights = std::nullopt,
                                          .frequencyCounts = {}};
  const SampleView valid{rows.view(), validShape, {}};
  VSS_CHECK(empiricalJoint(valid, wrongCount, limits).status().code() ==
            ErrorCode::DimensionMismatch);

  weights.at(0U) = -1.0;
  VSS_CHECK(empiricalJoint(valid, empirical, limits).status().code() ==
            ErrorCode::InvalidDomain);
  weights.at(0U) = 0.0;
  weights.at(1U) = 0.0;
  VSS_CHECK(empiricalJoint(valid, empirical, limits).status().code() ==
            ErrorCode::InvalidDomain);
  weights.at(0U) = std::numeric_limits<Scalar>::infinity();
  weights.at(1U) = 1.0;
  VSS_CHECK(empiricalJoint(valid, empirical, limits).status().code() ==
            ErrorCode::NonFiniteInput);

  weights.at(0U) = 1.0;
  weights.at(1U) = 1.0;
  const statistics::WeightSpec fixedIid{.rule = WeightRule::fixed_iid,
                                        .rowWeights = weightView,
                                        .componentWeights = std::nullopt,
                                        .frequencyCounts = {}};
  VSS_CHECK(empiricalJoint(valid, fixedIid, limits).status().code() ==
            ErrorCode::InvalidDomain);
  const std::array<std::uint64_t, 2U> counts{1U, 1U};
  const statistics::WeightSpec frequency{.rule = WeightRule::frequency,
                                         .rowWeights = std::nullopt,
                                         .componentWeights = std::nullopt,
                                         .frequencyCounts = counts};
  VSS_CHECK(empiricalJoint(valid, frequency, limits).status().code() ==
            ErrorCode::InvalidDomain);
  Matrix componentWeights(2U, 2U, 1.0);
  const ConstMatrixView componentView = componentWeights.view();
  const statistics::WeightSpec componentwise{.rule = WeightRule::componentwise,
                                             .rowWeights = std::nullopt,
                                             .componentWeights = componentView,
                                             .frequencyCounts = {}};
  VSS_CHECK(empiricalJoint(valid, componentwise, limits).status().code() ==
            ErrorCode::InvalidDomain);
  const statistics::WeightSpec unweightedWithArray{
      .rule = WeightRule::unweighted,
      .rowWeights = weightView,
      .componentWeights = std::nullopt,
      .frequencyCounts = {}};
  VSS_CHECK(
      empiricalJoint(valid, unweightedWithArray, limits).status().code() ==
      ErrorCode::InvalidDomain);

  rows.at(0U, 1U) = std::numeric_limits<Scalar>::quiet_NaN();
  VSS_CHECK(empiricalJoint(valid, empirical, limits).status().code() ==
            ErrorCode::NonFiniteInput);
}

void unweightedAndUnderflowedMassLawsRemainQueryable() {
  Matrix scalarRows(2U, 1U, 0.0);
  scalarRows.at(1U, 0U) = 2.0;
  const SampleView scalarObservations{scalarRows.view(), {}, {}};
  const statistics::WeightSpec unweighted{.rule = WeightRule::unweighted,
                                          .rowWeights = std::nullopt,
                                          .componentWeights = std::nullopt,
                                          .frequencyCounts = {}};
  const auto equalLaw =
      empiricalJoint(scalarObservations, unweighted, {8U, 256U, 10U});
  VSS_CHECK(equalLaw.hasValue());
  if (equalLaw) {
    const std::array<Scalar, 1> second{2.0};
    const auto secondView = ConstVectorView::create(second, 1U);
    const auto mass = logLikelihood(equalLaw.value(), secondView.value(),
                                    probabilityPolicy());
    VSS_CHECK(mass.hasValue());
    if (mass) {
      VSS_CHECK(std::abs(mass.value() - std::log(0.5)) < 1.0e-14);
    }
  }

  Matrix rareRows(2U, 1U, 0.0);
  rareRows.at(1U, 0U) = 1.0;
  const SampleView rareObservations{rareRows.view(), {}, {}};
  Vector rareWeights(2U, 0.0);
  rareWeights.at(0U) = std::numeric_limits<Scalar>::max();
  rareWeights.at(1U) = std::numeric_limits<Scalar>::denorm_min();
  const ConstVectorView rareWeightView = rareWeights.view();
  const statistics::WeightSpec rareMasses{.rule = WeightRule::empirical,
                                          .rowWeights = rareWeightView,
                                          .componentWeights = std::nullopt,
                                          .frequencyCounts = {}};
  const auto rareLaw =
      empiricalJoint(rareObservations, rareMasses, {8U, 256U, 10U});
  VSS_CHECK(rareLaw.hasValue());
  if (rareLaw) {
    const std::array<Scalar, 1> rareAtom{1.0};
    const auto rareView = ConstVectorView::create(rareAtom, 1U);
    const auto rareLogMass =
        logLikelihood(rareLaw.value(), rareView.value(), probabilityPolicy());
    const Scalar expected =
        std::log(std::numeric_limits<Scalar>::denorm_min()) -
        std::log(std::numeric_limits<Scalar>::max());
    VSS_CHECK(rareLogMass.hasValue());
    if (rareLogMass) {
      VSS_CHECK(std::isfinite(rareLogMass.value()));
      VSS_CHECK(std::abs(rareLogMass.value() - expected) < 1.0e-12);
    }
  }
}

void exactAndOverCapLimitsAreReported() {
  Matrix rows(2U, 2U, 0.0);
  rows.at(1U, 0U) = 2.0;
  rows.at(1U, 1U) = 4.0;
  const std::array<Index, 1> shape{2U};
  const SampleView observations{rows.view(), shape, {}};
  Vector masses(2U, 1.0);
  masses.at(1U) = 3.0;
  const ConstVectorView massView = masses.view();
  const statistics::WeightSpec weights{.rule = WeightRule::empirical,
                                       .rowWeights = massView,
                                       .componentWeights = std::nullopt,
                                       .frequencyCounts = {}};
  const auto exact = empiricalJoint(observations, weights, {6U, 64U, 100U});
  VSS_CHECK(exact.hasValue());
  VSS_CHECK(
      empiricalJoint(observations, weights, {5U, 64U, 100U}).status().code() ==
      ErrorCode::ResourceLimit);
  VSS_CHECK(
      empiricalJoint(observations, weights, {6U, 63U, 100U}).status().code() ==
      ErrorCode::ResourceLimit);
  if (!exact) {
    return;
  }

  VSS_CHECK(
      probability::mean(exact.value(), probabilityPolicy(), {2U, 16U, 100U})
          .hasValue());
  VSS_CHECK(
      probability::mean(exact.value(), probabilityPolicy(), {1U, 16U, 100U})
          .status()
          .code() == ErrorCode::ResourceLimit);
  VSS_CHECK(
      probability::mean(exact.value(), probabilityPolicy(), {2U, 15U, 100U})
          .status()
          .code() == ErrorCode::ResourceLimit);
  VSS_CHECK(probability::covariance(exact.value(), probabilityPolicy(),
                                    {4U, 48U, 100U})
                .hasValue());
  VSS_CHECK(probability::covariance(exact.value(), probabilityPolicy(),
                                    {3U, 48U, 100U})
                .status()
                .code() == ErrorCode::ResourceLimit);
  VSS_CHECK(probability::covariance(exact.value(), probabilityPolicy(),
                                    {4U, 47U, 100U})
                .status()
                .code() == ErrorCode::ResourceLimit);
}

void familyRestrictedOperationsRejectEmpiricalLaws() {
  Matrix rows(1U, 1U, 4.0);
  const SampleView observations{rows.view(), {}, {}};
  const statistics::WeightSpec unweighted{.rule = WeightRule::unweighted,
                                          .rowWeights = std::nullopt,
                                          .componentWeights = std::nullopt,
                                          .frequencyCounts = {}};
  const auto law = empiricalJoint(observations, unweighted, {4U, 128U, 10U});
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  Rng rng(3U);
  VSS_CHECK(multivariateNormalSample(law.value(), rng, probabilityPolicy(),
                                     {4U, 128U, 10U})
                .status()
                .code() == ErrorCode::InvalidDomain);
  const std::array<Index, 1> keep{0U};
  const std::array<Index, 0> observed{};
  const std::array<Scalar, 0> values{};
  const auto emptyValues = ConstVectorView::create(values, 0U);
  VSS_CHECK(conditionalGaussian(law.value(), keep, observed,
                                emptyValues.value(), {}, {4U, 128U, 10U})
                .status()
                .code() == ErrorCode::InvalidDomain);
}
} // namespace

int main() {
  weightedTwoRowLawHasExactQueriesAndMoments();
  duplicateRowsZeroMassAndCopyOwnTheirData();
  constructorRejectsInvalidShapesMasksAndWeights();
  unweightedAndUnderflowedMassLawsRemainQueryable();
  exactAndOverCapLimitsAreReported();
  familyRestrictedOperationsRejectEmpiricalLaws();
}
