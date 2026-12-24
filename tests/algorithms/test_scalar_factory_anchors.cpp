#include "Test.hpp"

#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/DistributionMoments.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};
constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 1000U};

void near(Scalar actual, Scalar expected) {
  VSS_CHECK(std::abs(actual - expected) <=
            2.0e-13 + (2.0e-12 * std::abs(expected)));
}

void weibullFactory() {
  const auto law = weibull(1.0, 2.0);
  const auto anchor = weibull(2.0, 1.0);
  VSS_CHECK(law && anchor);
  if (!law || !anchor) {
    return;
  }
  const auto atTwo = evaluate(law.value(), 2.0, policy);
  const auto center = mean(law.value(), policy, limits);
  const auto anchorAtTwo = evaluate(anchor.value(), 2.0, policy);
  VSS_CHECK(atTwo && center && anchorAtTwo);
  if (atTwo && center && anchorAtTwo) {
    near(atTwo.value().survival, std::exp(-1.0));
    near(center.value(), 2.0);
    near(anchorAtTwo.value().survival, std::exp(-4.0));
  }
}

void uniformFactory() {
  const auto law = uniform(0.0, 2.0);
  const auto anchor = uniform(-2.0, 2.0);
  VSS_CHECK(law && anchor);
  if (!law || !anchor) {
    return;
  }
  const auto atOne = evaluate(law.value(), 1.0, policy);
  const auto center = mean(law.value(), policy, limits);
  const auto anchorAtOne = evaluate(anchor.value(), 1.0, policy);
  VSS_CHECK(atOne && center && anchorAtOne);
  if (atOne && center && anchorAtOne) {
    near(atOne.value().cdf, 0.5);
    near(atOne.value().density_or_mass, 0.5);
    near(center.value(), 1.0);
    near(anchorAtOne.value().cdf, 0.75);
  }
}

void truncatedNormalFactory() {
  const auto law = truncatedNormal(0.0, 1.0, 0.0, 1.0);
  const auto half =
      truncatedNormal(0.0, 1.0, 0.0, std::numeric_limits<Scalar>::infinity());
  const auto empty = truncatedNormal(0.0, 1.0, 1.0, 1.0);
  VSS_CHECK(!empty && empty.status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(law && half);
  if (!law || !half) {
    return;
  }
  const auto lower = evaluate(law.value(), 0.0, policy);
  const auto middle = evaluate(law.value(), 0.5, policy);
  const auto upper = evaluate(law.value(), 1.0, policy);
  const auto halfLower = evaluate(half.value(), 0.0, policy);
  const auto halfMean = mean(half.value(), policy, limits);
  VSS_CHECK(lower && middle && upper && halfLower && halfMean);
  if (lower && middle && upper && halfLower && halfMean) {
    VSS_CHECK(lower.value().cdf == 0.0 && upper.value().cdf == 1.0);
    const auto normalCdf = [](Scalar x) {
      return 0.5 * std::erfc(-x / std::numbers::sqrt2);
    };
    near(middle.value().cdf,
         (normalCdf(0.5) - normalCdf(0.0)) / (normalCdf(1.0) - normalCdf(0.0)));
    VSS_CHECK(halfLower.value().cdf == 0.0);
    near(halfMean.value(), std::sqrt(2.0 / std::numbers::pi));
  }
}
} // namespace

int main() {
  weibullFactory();
  uniformFactory();
  truncatedNormalFactory();
}
