#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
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
} // namespace

int main() { weightedTwoRowLawHasExactQueriesAndMoments(); }

// VSS-MATH-TRACEABILITY: C059 CASE-C059.empirical-joint.factory
// VSS-MATH-TRACEABILITY: C059 CASE-C059.empirical-joint.factory.invalid
// VSS-MATH-TRACEABILITY: C059 CASE-C059.moments.joint-mean.empirical-joint
// VSS-MATH-TRACEABILITY: C059
// CASE-C059.moments.joint-covariance.empirical-joint
