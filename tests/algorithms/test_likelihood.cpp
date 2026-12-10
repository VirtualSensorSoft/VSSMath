#include "Test.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/Likelihood.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

ProbabilityPolicy policy() {
  return {{1.0e-13, 1.0e-13, 1000U, 10000U, std::nullopt}, 10000U, 2.0e-9};
}

void independentBernoulliLikelihood() {
  const auto law = bernoulli(0.25);
  VSS_CHECK(law.hasValue());
  const std::array<Scalar, 2> values{1.0, 1.0};
  const auto view = ConstVectorView::create(values, values.size());
  VSS_CHECK(view.hasValue());
  if (law && view) {
    const auto result = logLikelihood(law.value(), view.value(), policy());
    VSS_CHECK(result.hasValue());
    if (result) {
      VSS_CHECK(std::abs(result.value() - std::log(1.0 / 16.0)) < 1.0e-14);
    }
  }
}

void skewNormalLikelihoodAndScoreReverseWithShape() {
  const auto positiveShape = skewNormal(0.0, 1.0, 1.0);
  const auto negativeShape = skewNormal(0.0, 1.0, -1.0);
  VSS_CHECK(positiveShape.hasValue() && negativeShape.hasValue());

  constexpr Scalar step = 1.0e-4;
  const std::array<Scalar, 1> center{0.0};
  const std::array<Scalar, 1> plus{step};
  const std::array<Scalar, 1> minus{-step};
  const auto centerView = ConstVectorView::create(center, center.size());
  const auto plusView = ConstVectorView::create(plus, plus.size());
  const auto minusView = ConstVectorView::create(minus, minus.size());
  VSS_CHECK(centerView.hasValue() && plusView.hasValue() &&
            minusView.hasValue());

  if (positiveShape && negativeShape && centerView && plusView && minusView) {
    const Scalar expectedLogLikelihood =
        -0.5 * std::log(2.0 * std::numbers::pi_v<Scalar>);
    const auto positiveCenter =
        logLikelihood(positiveShape.value(), centerView.value(), policy());
    const auto negativeCenter =
        logLikelihood(negativeShape.value(), centerView.value(), policy());
    VSS_CHECK(positiveCenter.hasValue() && negativeCenter.hasValue());
    if (positiveCenter && negativeCenter) {
      VSS_CHECK(std::abs(positiveCenter.value() - expectedLogLikelihood) <
                1.0e-12);
      VSS_CHECK(std::abs(negativeCenter.value() - expectedLogLikelihood) <
                1.0e-12);
    }

    const auto scoreAtZero = [&](const Distribution& law) {
      const auto upper = logLikelihood(law, plusView.value(), policy());
      const auto lower = logLikelihood(law, minusView.value(), policy());
      VSS_CHECK(upper.hasValue() && lower.hasValue());
      if (!upper || !lower) {
        return std::numeric_limits<Scalar>::quiet_NaN();
      }
      return (upper.value() - lower.value()) / (2.0 * step);
    };
    const Scalar positiveScore = scoreAtZero(positiveShape.value());
    const Scalar negativeScore = scoreAtZero(negativeShape.value());
    const Scalar expectedScore = std::sqrt(2.0 / std::numbers::pi_v<Scalar>);
    VSS_CHECK(std::abs(positiveScore - expectedScore) < 2.0e-8);
    VSS_CHECK(std::abs(negativeScore + expectedScore) < 2.0e-8);
    VSS_CHECK(positiveScore > 0.0 && negativeScore < 0.0);
  }
}

void invalidAndZeroLikelihoodInputs() {
  const auto law = normal(0.0, 1.0);
  VSS_CHECK(law.hasValue());
  const std::array<Scalar, 1> nonFinite{
      std::numeric_limits<Scalar>::infinity()};
  const auto view = ConstVectorView::create(nonFinite, nonFinite.size());
  VSS_CHECK(view.hasValue());
  if (law && view) {
    VSS_CHECK(
        logLikelihood(law.value(), view.value(), policy()).status().code() ==
        ErrorCode::NonFiniteInput);
    const auto empty = ConstVectorView::create({}, 0U);
    VSS_CHECK(empty.hasValue());
    if (empty) {
      VSS_CHECK(logLikelihood(law.value(), empty.value(), policy()).value() ==
                0.0);
    }
  }
}

} // namespace

int main() { // NOLINT(bugprone-exception-escape): test failures use exit
  independentBernoulliLikelihood();
  skewNormalLikelihoodAndScoreReverseWithShape();
  invalidAndZeroLikelihoodInputs();
}

// VSS-MATH-TRACEABILITY: C060 CASE-C060.loglikelihood-independent
// VSS-MATH-TRACEABILITY: C060 CASE-C060.R4.skew-normal-loglik-score
