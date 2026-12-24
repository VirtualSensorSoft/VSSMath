#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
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
#include <vss/math/probability/Distribution.hpp>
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
  return {.iteration = {.abs = 1.0e-13,
                        .rel = 1.0e-13,
                        .max_iterations = 1000U,
                        .max_evaluations = 10000U,
                        .bracket = std::nullopt},
          .max_draws = 10000U,
          .abs_log_error = 2.0e-9};
}

void weightedTwoRowLawHasExactQueriesAndMoments() {
  Matrix rows(2U, 2U, 0.0);
  rows.at(0U, 0U) = 0.0;
  rows.at(0U, 1U) = 0.0;
  rows.at(1U, 0U) = 2.0;
  rows.at(1U, 1U) = 4.0;
  const std::array<Index, 1> shape{2U};
  const SampleView observations{
      .rows = rows.view(), .observation_shape = shape, .valid = {}};
  Vector masses(2U, 0.0);
  masses.at(0U) = 1.0;
  masses.at(1U) = 3.0;
  const ConstVectorView massView = masses.view();
  const statistics::WeightSpec weights{.rule = WeightRule::empirical,
                                       .rowWeights = massView,
                                       .componentWeights = std::nullopt,
                                       .frequencyCounts = {}};
  constexpr Limits limits{
      .elements = 128U, .bytes = 8192U, .evaluations = 1000U};

  const auto law = empiricalJoint(observations, weights, limits);
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  VSS_CHECK(law.value().family() == JointFamily::empirical_joint);
  VSS_CHECK(law.value().dimension() == 2U);
  VSS_CHECK(law.value().supportRank() == 0U);
  VSS_CHECK(law.value().degreesOfFreedom() == 0.0);
  VSS_CHECK(law.value().location().empty());
  VSS_CHECK(law.value().scale().empty());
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
  const JointDistribution moved = std::move(copied);
  const auto movedLogMass =
      logLikelihood(moved, firstView.value(), probabilityPolicy());
  VSS_CHECK(movedLogMass.hasValue());
  if (movedLogMass) {
    VSS_CHECK(std::abs(movedLogMass.value() - std::log(0.25)) < 1.0e-14);
  }
  const auto movedFromLogMass = logLikelihood(
      // The public move contract defines the source as an empty law.
      // NOLINTNEXTLINE(bugprone-use-after-move)
      copied, firstView.value(), probabilityPolicy());
  VSS_CHECK(movedFromLogMass.status().code() == ErrorCode::InvalidDomain);
  const auto expectedMean =
      mean(law.value(), probabilityPolicy(),
           {.elements = 16U, .bytes = 1024U, .evaluations = 1000U});
  const auto expectedCovariance = probability::covariance(
      law.value(), probabilityPolicy(),
      {.elements = 32U, .bytes = 2048U, .evaluations = 1000U});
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
  const SampleView observations{
      .rows = rows.view(), .observation_shape = shape, .valid = {}};
  Vector masses(4U, 1.0);
  masses.at(3U) = 0.0;
  const ConstVectorView massView = masses.view();
  const statistics::WeightSpec weights{.rule = WeightRule::empirical,
                                       .rowWeights = massView,
                                       .componentWeights = std::nullopt,
                                       .frequencyCounts = {}};
  auto law =
      empiricalJoint(observations, weights,
                     {.elements = 32U, .bytes = 4096U, .evaluations = 100U});
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  const JointDistribution retained = std::move(law).value();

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
  VSS_CHECK(retained.location().empty());
  VSS_CHECK(retained.scale().empty());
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
  constexpr Limits limits{.elements = 64U, .bytes = 4096U, .evaluations = 100U};

  const std::array<Index, 1> wrongShape{3U};
  const SampleView shapeMismatch{
      .rows = rows.view(), .observation_shape = wrongShape, .valid = {}};
  VSS_CHECK(empiricalJoint(shapeMismatch, empirical, limits).status().code() ==
            ErrorCode::DimensionMismatch);
  const std::array<Index, 1> zeroExtent{0U};
  const SampleView zeroShape{
      .rows = rows.view(), .observation_shape = zeroExtent, .valid = {}};
  VSS_CHECK(empiricalJoint(zeroShape, empirical, limits).status().code() ==
            ErrorCode::InvalidExtent);
  const std::array<Index, 2> overflowingShape{std::numeric_limits<Index>::max(),
                                              2U};
  const SampleView overflowing{
      .rows = rows.view(), .observation_shape = overflowingShape, .valid = {}};
  VSS_CHECK(empiricalJoint(overflowing, empirical, limits).status().code() ==
            ErrorCode::SizeOverflow);

  const std::array<std::uint8_t, 4> cellMask{1U, 1U, 1U, 0U};
  const SampleView masked{
      .rows = rows.view(), .observation_shape = validShape, .valid = cellMask};
  VSS_CHECK(empiricalJoint(masked, empirical, limits).status().code() ==
            ErrorCode::InvalidDomain);

  Vector shortWeights(1U, 1.0);
  const ConstVectorView shortWeightView = shortWeights.view();
  const statistics::WeightSpec wrongCount{.rule = WeightRule::empirical,
                                          .rowWeights = shortWeightView,
                                          .componentWeights = std::nullopt,
                                          .frequencyCounts = {}};
  const SampleView valid{
      .rows = rows.view(), .observation_shape = validShape, .valid = {}};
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
  const SampleView scalarObservations{
      .rows = scalarRows.view(), .observation_shape = {}, .valid = {}};
  const statistics::WeightSpec unweighted{.rule = WeightRule::unweighted,
                                          .rowWeights = std::nullopt,
                                          .componentWeights = std::nullopt,
                                          .frequencyCounts = {}};
  const auto equalLaw =
      empiricalJoint(scalarObservations, unweighted,
                     {.elements = 8U, .bytes = 256U, .evaluations = 10U});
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
  const SampleView rareObservations{
      .rows = rareRows.view(), .observation_shape = {}, .valid = {}};
  Vector rareWeights(2U, 0.0);
  rareWeights.at(0U) = std::numeric_limits<Scalar>::max();
  rareWeights.at(1U) = std::numeric_limits<Scalar>::denorm_min();
  const ConstVectorView rareWeightView = rareWeights.view();
  const statistics::WeightSpec rareMasses{.rule = WeightRule::empirical,
                                          .rowWeights = rareWeightView,
                                          .componentWeights = std::nullopt,
                                          .frequencyCounts = {}};
  const auto rareLaw =
      empiricalJoint(rareObservations, rareMasses,
                     {.elements = 8U, .bytes = 256U, .evaluations = 10U});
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
  const SampleView observations{
      .rows = rows.view(), .observation_shape = shape, .valid = {}};
  Vector masses(2U, 1.0);
  masses.at(1U) = 3.0;
  const ConstVectorView massView = masses.view();
  const statistics::WeightSpec weights{.rule = WeightRule::empirical,
                                       .rowWeights = massView,
                                       .componentWeights = std::nullopt,
                                       .frequencyCounts = {}};
  const auto exact =
      empiricalJoint(observations, weights,
                     {.elements = 6U, .bytes = 64U, .evaluations = 100U});
  VSS_CHECK(exact.hasValue());
  VSS_CHECK(empiricalJoint(observations, weights,
                           {.elements = 5U, .bytes = 64U, .evaluations = 100U})
                .status()
                .code() == ErrorCode::ResourceLimit);
  VSS_CHECK(empiricalJoint(observations, weights,
                           {.elements = 6U, .bytes = 63U, .evaluations = 100U})
                .status()
                .code() == ErrorCode::ResourceLimit);
  if (!exact) {
    return;
  }

  VSS_CHECK(
      probability::mean(exact.value(), probabilityPolicy(),
                        {.elements = 2U, .bytes = 16U, .evaluations = 100U})
          .hasValue());
  VSS_CHECK(
      probability::mean(exact.value(), probabilityPolicy(),
                        {.elements = 1U, .bytes = 16U, .evaluations = 100U})
          .status()
          .code() == ErrorCode::ResourceLimit);
  VSS_CHECK(
      probability::mean(exact.value(), probabilityPolicy(),
                        {.elements = 2U, .bytes = 15U, .evaluations = 100U})
          .status()
          .code() == ErrorCode::ResourceLimit);
  VSS_CHECK(probability::covariance(
                exact.value(), probabilityPolicy(),
                {.elements = 4U, .bytes = 48U, .evaluations = 100U})
                .hasValue());
  VSS_CHECK(probability::covariance(
                exact.value(), probabilityPolicy(),
                {.elements = 3U, .bytes = 48U, .evaluations = 100U})
                .status()
                .code() == ErrorCode::ResourceLimit);
  VSS_CHECK(probability::covariance(
                exact.value(), probabilityPolicy(),
                {.elements = 4U, .bytes = 47U, .evaluations = 100U})
                .status()
                .code() == ErrorCode::ResourceLimit);
}

void familyRestrictedOperationsRejectEmpiricalLaws() {
  Matrix rows(1U, 1U, 4.0);
  const SampleView observations{
      .rows = rows.view(), .observation_shape = {}, .valid = {}};
  const statistics::WeightSpec unweighted{.rule = WeightRule::unweighted,
                                          .rowWeights = std::nullopt,
                                          .componentWeights = std::nullopt,
                                          .frequencyCounts = {}};
  const auto law =
      empiricalJoint(observations, unweighted,
                     {.elements = 4U, .bytes = 128U, .evaluations = 10U});
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  Rng rng(3U);
  VSS_CHECK(multivariateNormalSample(
                law.value(), rng, probabilityPolicy(),
                {.elements = 4U, .bytes = 128U, .evaluations = 10U})
                .status()
                .code() == ErrorCode::InvalidDomain);
  const std::array<Index, 1> keep{0U};
  const std::array<Index, 0> observed{};
  const std::array<Scalar, 0> values{};
  const auto emptyValues = ConstVectorView::create(values, 0U);
  VSS_CHECK(
      conditionalGaussian(law.value(), keep, observed, emptyValues.value(), {},
                          {.elements = 4U, .bytes = 128U, .evaluations = 10U})
          .status()
          .code() == ErrorCode::InvalidDomain);
}
// Exercise flattened scalar, vector and matrix observations with unequal
// masses. The independent two-atom covariance is p(1-p) (b-a)(b-a)^T.
void empiricalShapeGrid() {
  constexpr Limits limits{
      .elements = 128U, .bytes = 8192U, .evaluations = 1000U};
  const std::array<Index, 1> vectorShape{2U};
  const std::array<Index, 2> matrixShape{2U, 2U};
  const std::array<std::span<const Index>, 3> shapes{std::span<const Index>{},
                                                     vectorShape, matrixShape};
  const std::array<Index, 3> widths{1U, 2U, 4U};
  for (Index cell = 0U; cell < widths.size(); ++cell) {
    const Index width = widths.at(cell);
    Matrix rows(2U, width, 0.0);
    for (Index j = 0U; j < width; ++j) {
      rows.at(0U, j) = static_cast<Scalar>(j);
      rows.at(1U, j) = static_cast<Scalar>(3U * j + 2U);
    }
    const SampleView observations{
        .rows = rows.view(), .observation_shape = shapes.at(cell), .valid = {}};
    Vector masses(2U, 0.0);
    masses.at(0U) = 1.0;
    masses.at(1U) = 3.0;
    const ConstVectorView massView = masses.view();
    const statistics::WeightSpec weights{.rule = WeightRule::empirical,
                                         .rowWeights = massView,
                                         .componentWeights = std::nullopt,
                                         .frequencyCounts = {}};
    const auto law = empiricalJoint(observations, weights, limits);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    const auto m = mean(law.value(), probabilityPolicy(), limits);
    const auto c =
        probability::covariance(law.value(), probabilityPolicy(), limits);
    VSS_CHECK(m.hasValue() && c.hasValue());
    if (!m || !c) {
      continue;
    }
    VSS_CHECK(law.value().dimension() == width);
    for (Index i = 0U; i < width; ++i) {
      const auto a = static_cast<Scalar>(i);
      const auto b = static_cast<Scalar>(3U * i + 2U);
      VSS_CHECK(std::abs(m.value().at(i) - (a + 3.0 * b) / 4.0) < 1.0e-14);
      for (Index j = 0U; j < width; ++j) {
        const auto delta = static_cast<Scalar>(2U * j + 2U);
        VSS_CHECK(std::abs(c.value().at(i, j) - 0.1875 * (b - a) * delta) <
                  1.0e-14);
      }
    }
  }
}

struct EmpiricalStreamReference {
  Index dimension;
  std::array<std::array<Scalar, 4>, 4> rows;
  std::array<Scalar, 4> weights;
  std::uint64_t seed;
  std::array<std::array<Scalar, 4>, 8> prefix;
  std::uint64_t next;
};

#include "EmpiricalJointStreamReferences.inc"

void independentEmpiricalStreams() {
  constexpr Limits limits{
      .elements = 128U, .bytes = 8192U, .evaluations = 1000U};
  for (const auto& reference : empiricalStreams) {
    Matrix rows(4U, reference.dimension, 0.0);
    for (Index i = 0U; i < 4U; ++i) {
      for (Index j = 0U; j < reference.dimension; ++j) {
        rows.at(i, j) = reference.rows.at(i).at(j);
      }
    }
    const std::array<Index, 1> shape{reference.dimension};
    const SampleView observations{
        .rows = rows.view(), .observation_shape = shape, .valid = {}};
    const auto masses = ConstVectorView::create(reference.weights, 4U);
    VSS_CHECK(masses);
    if (!masses) {
      continue;
    }
    const statistics::WeightSpec weights{.rule = WeightRule::empirical,
                                         .rowWeights = masses.value(),
                                         .componentWeights = std::nullopt,
                                         .frequencyCounts = {}};
    const auto law = empiricalJoint(observations, weights, limits);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    Rng first(reference.seed);
    Rng replay(reference.seed);
    for (const auto& expected : reference.prefix) {
      const auto a = sample(law.value(), first, probabilityPolicy(), limits);
      const auto b = sample(law.value(), replay, probabilityPolicy(), limits);
      VSS_CHECK(a && b);
      if (!a || !b) {
        break;
      }
      VSS_CHECK(a.value().size() == reference.dimension &&
                b.value().size() == reference.dimension);
      for (Index j = 0U; j < reference.dimension; ++j) {
        VSS_CHECK(a.value().at(j) == expected.at(j));
        VSS_CHECK(b.value().at(j) == expected.at(j));
      }
    }
    VSS_CHECK(first.next() == reference.next);
    VSS_CHECK(replay.next() == reference.next);
  }
}
} // namespace

int main() {
  independentEmpiricalStreams();
  empiricalShapeGrid();
  weightedTwoRowLawHasExactQueriesAndMoments();
  duplicateRowsZeroMassAndCopyOwnTheirData();
  constructorRejectsInvalidShapesMasksAndWeights();
  unweightedAndUnderflowedMassLawsRemainQueryable();
  exactAndOverCapLimitsAreReported();
  familyRestrictedOperationsRejectEmpiricalLaws();
}
