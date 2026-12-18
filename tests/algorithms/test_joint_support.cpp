#include "Test.hpp"

#include <array>
#include <cmath>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/probability/DistributionMoments.hpp>
#include <vss/math/probability/Gaussian.hpp>
#include <vss/math/probability/Likelihood.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

SolvePolicy solvePolicy() {
  return {.iteration = {.abs = 1.0e-12,
                        .rel = 1.0e-12,
                        .max_iterations = 100U,
                        .max_evaluations = 1000U,
                        .bracket = std::nullopt},
          .rank_abs = 1.0e-14,
          .rank_rel = 1.0e-12,
          .reciprocal_condition_floor = 0.0,
          .rank = RankPolicy::supported_subspace,
          .restart = 0U};
}
ProbabilityPolicy policy() {
  return {{1.0e-13, 1.0e-13, 1000U, 10000U, std::nullopt}, 10000U, 2.0e-9};
}

void rotatedStudentSupport() {
  constexpr Limits limits{128U, 8192U, 1000U};
  const std::array<Scalar, 4> center{0.0, 0.0, 0.0, 0.0};
  const auto location = ConstVectorView::create(center, center.size());
  Matrix scale(4U, 4U, 0.0);
  // Orthogonal rotation of diag(3,1) in the first two coordinates.
  scale.at(0U, 0U) = 2.0;
  scale.at(1U, 1U) = 2.0;
  scale.at(0U, 1U) = 1.0;
  scale.at(1U, 0U) = 1.0;
  scale.at(2U, 2U) = 4.0;
  scale.at(3U, 3U) = 5.0;
  const auto law = multivariateStudentT(location.value(), scale.view(), 6.0,
                                        solvePolicy(), limits);
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  VSS_CHECK(law.value().supportRank() == 4U);
  const std::array<Scalar, 4> point{1.0, 1.0, 0.0, 0.0};
  const auto query = ConstVectorView::create(point, point.size());
  const auto logAtCenter =
      logLikelihood(law.value(), location.value(), policy());
  const auto logAtPoint = logLikelihood(law.value(), query.value(), policy());
  const auto cov = probability::covariance(law.value(), policy(), limits);
  VSS_CHECK(logAtCenter.hasValue() && logAtPoint.hasValue() && cov.hasValue());
  if (logAtCenter && logAtPoint) {
    // nu=6, d=4: Gamma(5)/Gamma(3)/(6*pi)^2/sqrt(60).
    const Scalar density =
        12.0 / (36.0 * std::numbers::pi * std::numbers::pi * std::sqrt(60.0));
    VSS_CHECK(std::abs(std::exp(logAtCenter.value()) - density) < 1.0e-12);
    // The point lies along the eigenvalue-3 direction, q=2/3.
    VSS_CHECK(std::abs(logAtPoint.value() - logAtCenter.value() +
                       5.0 * std::log1p((2.0 / 3.0) / 6.0)) < 1.0e-12);
  }
  if (cov) {
    for (Index i = 0U; i < 4U; ++i) {
      for (Index j = 0U; j < 4U; ++j) {
        VSS_CHECK(std::abs(cov.value().at(i, j) - 1.5 * scale.at(i, j)) <
                  1.0e-11);
      }
    }
  }
}

void singularStudentSupport() {
  constexpr Limits limits{128U, 8192U, 1000U};
  const std::array<Scalar, 2> center{1.0, -2.0};
  const auto location = ConstVectorView::create(center, center.size());
  Matrix scale(2U, 2U, 1.0);
  const auto law = multivariateStudentT(location.value(), scale.view(), 3.0,
                                        solvePolicy(), limits);
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  VSS_CHECK(law.value().supportRank() == 1U);
  const std::array<Scalar, 2> on{2.0, -1.0};
  const std::array<Scalar, 2> off{2.0, -2.0};
  const auto onView = ConstVectorView::create(on, on.size());
  const auto offView = ConstVectorView::create(off, off.size());
  const auto atCenter = logLikelihood(law.value(), location.value(), policy());
  const auto onResult = logLikelihood(law.value(), onView.value(), policy());
  const auto offResult = logLikelihood(law.value(), offView.value(), policy());
  VSS_CHECK(atCenter.hasValue() && onResult.hasValue() && offResult.hasValue());
  if (atCenter && onResult && offResult) {
    // Intrinsic rank one, pseudo-determinant 2 and q=1.
    const Scalar expected =
        std::log(2.0 / (std::numbers::pi * std::numbers::sqrt3)) -
        0.5 * std::numbers::ln2 - 2.0 * std::log1p(1.0 / 3.0);
    VSS_CHECK(std::abs(onResult.value() - expected) < 1.0e-12);
    VSS_CHECK(std::isinf(offResult.value()) && offResult.value() < 0.0);
  }
  const auto cov = probability::covariance(law.value(), policy(), limits);
  VSS_CHECK(cov.hasValue());
  if (cov) {
    for (Index i = 0U; i < 2U; ++i) {
      for (Index j = 0U; j < 2U; ++j) {
        VSS_CHECK(std::abs(cov.value().at(i, j) - 3.0) < 1.0e-12);
      }
    }
  }
}
void normalMomentContracts() {
  constexpr Limits limits{128U, 8192U, 1000U};
  const std::array<Scalar, 1> scalarCenter{2.0};
  const auto scalarLocation = ConstVectorView::create(scalarCenter, 1U);
  Matrix scalarCov(1U, 1U, 4.0);
  const auto scalarLaw = multivariateNormal(
      scalarLocation.value(), scalarCov.view(), solvePolicy(), limits);
  VSS_CHECK(scalarLaw.hasValue());
  if (scalarLaw) {
    const auto m = mean(scalarLaw.value(), policy(), limits);
    const auto c = probability::covariance(scalarLaw.value(), policy(), limits);
    VSS_CHECK(m.hasValue() && c.hasValue());
    if (m && c) {
      VSS_CHECK(m.value().size() == 1U && c.value().rows() == 1U &&
                c.value().columns() == 1U);
      VSS_CHECK(m.value().at(0U) == 2.0 && c.value().at(0U, 0U) == 4.0);
    }
  }
  const std::array<Scalar, 2> center{1.0, -2.0};
  const auto location = ConstVectorView::create(center, 2U);
  for (const bool singular : {false, true}) {
    Matrix covarianceMatrix(2U, 2U, 1.0);
    if (!singular) {
      covarianceMatrix.at(0U, 0U) = 4.0;
      covarianceMatrix.at(1U, 1U) = 9.0;
    }
    const auto law = multivariateNormal(
        location.value(), covarianceMatrix.view(), solvePolicy(), limits);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    VSS_CHECK(law.value().supportRank() == (singular ? 1U : 2U));
    const auto m = mean(law.value(), policy(), limits);
    const auto c = probability::covariance(law.value(), policy(), limits);
    VSS_CHECK(m.hasValue() && c.hasValue());
    if (m && c) {
      VSS_CHECK(m.value().size() == 2U && c.value().rows() == 2U &&
                c.value().columns() == 2U);
      for (Index i = 0U; i < 2U; ++i) {
        VSS_CHECK(m.value().at(i) == center.at(i));
        for (Index j = 0U; j < 2U; ++j) {
          VSS_CHECK(std::abs(c.value().at(i, j) - covarianceMatrix.at(i, j)) <
                    1.0e-12);
        }
      }
    }
  }
}

} // namespace

int main() {
  normalMomentContracts();
  rotatedStudentSupport();
  singularStudentSupport();
}
