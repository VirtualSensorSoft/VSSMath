#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/probability/Composite.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/DistributionMoments.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

ProbabilityPolicy policy() {
  return {{1.0e-13, 1.0e-13, 1000U, 10000U, std::nullopt}, 10000U, 2.0e-9};
}

void positiveNormalTruncationMass() {
  const auto base = normal(0.0, 1.0);
  VSS_CHECK(base);
  const auto narrow =
      truncatedDistribution(base.value(),
                            IntervalSupport{.lower = 0.0,
                                            .upper = 1.0e-20,
                                            .include_lower = true,
                                            .include_upper = true},
                            policy());
  // A positive mass may be resolved or explicitly reported as unresolved.
  VSS_CHECK(narrow || narrow.status().code() == ErrorCode::NoConvergence);
  const auto point =
      truncatedDistribution(base.value(),
                            IntervalSupport{.lower = 0.0,
                                            .upper = 0.0,
                                            .include_lower = true,
                                            .include_upper = true},
                            policy());
  VSS_CHECK(!point && point.status().code() == ErrorCode::InvalidDomain);
}

void discreteLogTailEndpoints() {
  const Scalar negativeInfinity = -std::numeric_limits<Scalar>::infinity();
  for (const std::uint64_t trials : {0U, 1U, 2U, 16U, 64U}) {
    for (const Scalar probability : {0.25, 0.5}) {
      const auto law = binomial(trials, probability);
      VSS_CHECK(law);
      for (const Scalar x :
           {static_cast<Scalar>(trials), static_cast<Scalar>(trials) + 0.5}) {
        const auto result = evaluate(law.value(), x, policy());
        VSS_CHECK(result);
        VSS_CHECK(result.value().cdf == 1.0);
        VSS_CHECK(result.value().survival == 0.0);
        VSS_CHECK(result.value().log_tails.log_cdf == 0.0);
        VSS_CHECK(result.value().log_tails.log_survival == negativeInfinity);
      }
    }
  }
  const auto law = poisson(1000.0);
  VSS_CHECK(law);
  const auto result = evaluate(law.value(), 2000.0, policy());
  VSS_CHECK(result);
  // 65-digit independent sum of the Poisson masses from 2001 onward.
  constexpr Scalar reference = 1.52757150255000831594e-170;
  VSS_CHECK(std::abs((result.value().survival / reference) - 1.0) < 2.0e-11);
  VSS_CHECK(std::abs(result.value().log_tails.log_survival -
                     std::log(reference)) < 2.0e-11);
}

void triangularSubnormalLogTails() {
  const Scalar x = std::numeric_limits<Scalar>::denorm_min();
  for (const Scalar width : {0.25, 1.0, 4.0}) {
    const auto law = triangular(0.0, 0.0, width);
    VSS_CHECK(law);
    const auto result = evaluate(law.value(), x, policy());
    VSS_CHECK(result);
    // F(x) = (x / width) * (2 - x / width); evaluate its log
    // without requiring the tiny probability to be representable.
    const Scalar expected = std::log(x) - std::log(width) + std::numbers::ln2;
    VSS_CHECK(std::abs(result.value().log_tails.log_cdf - expected) < 2.0e-12);
    const auto atZero = evaluate(law.value(), 0.0, policy());
    VSS_CHECK(atZero);
    VSS_CHECK(atZero.value().log_tails.log_cdf ==
              -std::numeric_limits<Scalar>::infinity());
  }
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.S02.evaluate-endpoints
void normalEndpointLogTails() {
  const auto law = normal(0.0, 1.0);
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  constexpr Scalar infinity = std::numeric_limits<Scalar>::infinity();
  for (const Scalar x : {-infinity, -40.0, 0.0, 40.0, infinity}) {
    const auto value = evaluate(law.value(), x, policy());
    VSS_CHECK(value.hasValue());
    if (!value) {
      continue;
    }
    if (std::isinf(x)) {
      const bool lower = x < 0.0;
      VSS_CHECK(value.value().density_or_mass == 0.0);
      VSS_CHECK(value.value().log_density_or_mass == -infinity);
      VSS_CHECK(value.value().cdf == (lower ? 0.0 : 1.0));
      VSS_CHECK(value.value().survival == (lower ? 1.0 : 0.0));
      VSS_CHECK(value.value().log_tails.log_cdf == (lower ? -infinity : 0.0));
      VSS_CHECK(value.value().log_tails.log_survival ==
                (lower ? 0.0 : -infinity));
      continue;
    }
    const Scalar logDensity =
        (-0.5 * (x * x)) - (0.5 * std::log(2.0 * std::numbers::pi));
    VSS_CHECK(std::abs(value.value().log_density_or_mass - logDensity) <
              2.0e-12);
    if (x == 0.0) {
      VSS_CHECK(value.value().cdf == 0.5 && value.value().survival == 0.5);
      VSS_CHECK(std::abs(value.value().density_or_mass -
                         (1.0 / std::sqrt(2.0 * std::numbers::pi))) < 1.0e-14);
    } else {
      // Mills-ratio expansion at 40, with the first omitted term below 3e-15.
      constexpr Scalar inverseSquare = 1.0 / 1600.0;
      const Scalar correction = 1.0 - inverseSquare +
                                (3.0 * inverseSquare * inverseSquare) -
                                (15.0 * std::pow(inverseSquare, 3)) +
                                (105.0 * std::pow(inverseSquare, 4));
      const Scalar logTail = logDensity - std::log(40.0) + std::log(correction);
      const Scalar actual = x < 0.0 ? value.value().log_tails.log_cdf
                                    : value.value().log_tails.log_survival;
      VSS_CHECK(std::abs(actual - logTail) < 2.0e-11);
    }
  }
}

void boundedLogTails() {
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  const auto compare = [infinity](Scalar actual, long double probability) {
    if (probability == 0.0L) {
      VSS_CHECK(actual == -infinity);
    } else {
      VSS_CHECK(std::isfinite(actual));
      VSS_CHECK(std::abs(static_cast<long double>(actual) -
                         std::log(probability)) < 2.0e-12L);
    }
  };
  for (const Scalar lower : {-2.0, 0.0, 10.0}) {
    const Scalar upper = lower + 0.25;
    for (const Scalar fraction : {0.0, 0.25, 0.5, 0.75, 1.0}) {
      const Scalar mode = lower + (fraction * (upper - lower));
      const auto law = triangular(lower, mode, upper);
      VSS_CHECK(law);
      for (const Scalar x :
           {lower, std::nextafter(lower, upper),
            lower + (0.25 * (upper - lower)), lower + (0.5 * (upper - lower)),
            upper - (0.25 * (upper - lower)), std::nextafter(upper, lower),
            upper}) {
        const auto result = evaluate(law.value(), x, policy());
        VSS_CHECK(result);
        const long double width = static_cast<long double>(upper) - lower;
        const long double left = static_cast<long double>(x) - lower;
        const long double right = static_cast<long double>(upper) - x;
        const long double ml = static_cast<long double>(mode) - lower;
        const long double mr = static_cast<long double>(upper) - mode;
        long double cdf = 0.0L;
        long double survival = 0.0L;
        long double density = 0.0L;
        if (x <= mode && ml > 0.0L) {
          cdf = left * left / (width * ml);
          survival =
              (mr + (static_cast<long double>(mode) - x) * (1.0L + left / ml)) /
              width;
          density = 2.0L * left / (width * ml);
        } else {
          survival = right * right / (width * mr);
          cdf = (ml +
                 (static_cast<long double>(x) - mode) * (1.0L + right / mr)) /
                width;
          density = 2.0L * right / (width * mr);
        }
        compare(result.value().log_tails.log_cdf, cdf);
        compare(result.value().log_tails.log_survival, survival);
        compare(result.value().log_density_or_mass, density);
      }
    }
    const auto law = uniform(lower, upper);
    VSS_CHECK(law);
    for (const Scalar x : {lower, std::nextafter(lower, upper),
                           std::nextafter(upper, lower), upper}) {
      const auto result = evaluate(law.value(), x, policy());
      VSS_CHECK(result);
      const long double width = static_cast<long double>(upper) - lower;
      compare(result.value().log_tails.log_cdf,
              (static_cast<long double>(x) - lower) / width);
      compare(result.value().log_tails.log_survival,
              (static_cast<long double>(upper) - x) / width);
    }
  }
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.mean
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.finite-convolution.variance
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.finite-convolution.mean
void independentSumMomentBoundaries() {
  constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 100U};
  const std::array<Scalar, 3> values{-2.0, 1.0, 1.0};
  const std::array<Scalar, 3> weights{1.0, 2.0, 1.0};
  const auto observations = ConstVectorView::create(values, values.size());
  const auto masses = ConstVectorView::create(weights, weights.size());
  VSS_CHECK(observations.hasValue() && masses.hasValue());
  if (!observations || !masses) {
    return;
  }
  const auto empiricalLaw =
      empirical(observations.value(), masses.value(), limits);
  VSS_CHECK(empiricalLaw.hasValue());
  if (!empiricalLaw) {
    return;
  }
  const auto center = mean(empiricalLaw.value(), policy(), limits);
  VSS_CHECK(center.hasValue());
  if (center) {
    VSS_CHECK(std::abs(center.value() - 0.25) < 1.0e-14);
  }
  const std::array<Distribution, 2> terms{empiricalLaw.value(),
                                          empiricalLaw.value()};
  const auto sum = finiteConvolution(terms, policy());
  VSS_CHECK(sum.hasValue());
  if (sum) {
    const auto sumMean = mean(sum.value(), policy(), limits);
    const auto sumVariance = variance(sum.value(), policy(), limits);
    VSS_CHECK(sumMean.hasValue() && sumVariance.hasValue());
    if (sumMean && sumVariance) {
      // Each independent law has masses 1/4 at -2 and 3/4 at 1.
      VSS_CHECK(std::abs(sumMean.value() - 0.5) < 1.0e-14);
      VSS_CHECK(std::abs(sumVariance.value() - 3.375) < 1.0e-14);
    }
  }
  // Student-t components exercise moment existence through the supported
  // mixture API. General Student-t convolution is not a supported factory.
  const auto gaussian = normal(0.0, 1.0);
  const auto finiteMean = studentT(2.0, 0.0, 1.0);
  const auto noMean = studentT(1.0, 0.0, 1.0);
  VSS_CHECK(gaussian.hasValue() && finiteMean.hasValue() && noMean.hasValue());
  if (gaussian && finiteMean && noMean) {
    const std::array<WeightedLaw, 2> varianceTerms{
        {{.law = gaussian.value(), .weight = 1.0},
         {.law = finiteMean.value(), .weight = 1.0}}};
    const auto infiniteVariance = mixture(varianceTerms, policy());
    VSS_CHECK(infiniteVariance.hasValue());
    if (infiniteVariance) {
      VSS_CHECK(mean(infiniteVariance.value(), policy(), limits).hasValue());
      VSS_CHECK(variance(infiniteVariance.value(), policy(), limits)
                    .status()
                    .code() == ErrorCode::InvalidDomain);
    }
    const std::array<WeightedLaw, 2> meanTerms{
        {{.law = gaussian.value(), .weight = 1.0},
         {.law = noMean.value(), .weight = 1.0}}};
    const auto undefined = mixture(meanTerms, policy());
    VSS_CHECK(undefined.hasValue());
    if (undefined) {
      VSS_CHECK(mean(undefined.value(), policy(), limits).status().code() ==
                ErrorCode::InvalidDomain);
    }
  }
}

void narrowTruncatedVariance() {
  constexpr Limits limits{16U, 4096U, 100000U};
  // Independent translated-density integration at binary64 endpoints.
  constexpr Scalar reference = 3.33332688489837925e-7;
  for (const Scalar sign : {-1.0, 1.0}) {
    const auto law = truncatedNormal(0.0, 1.0, sign < 0.0 ? -3.002 : 3.0,
                                     sign < 0.0 ? -3.0 : 3.002);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    const auto result = variance(law.value(), policy(), limits);
    VSS_CHECK(result.hasValue());
    if (result) {
      VSS_CHECK(std::abs(result.value() - reference) <= 2.0e-11 * reference);
    }
    auto capped = policy();
    capped.iteration.max_evaluations = 1U;
    VSS_CHECK(variance(law.value(), capped, limits).status().code() ==
              ErrorCode::ResourceLimit);
  }
  // Independent high-precision centered integrations at binary64 bounds.
  struct Fixture {
    Scalar lower;
    Scalar upper;
    Scalar variance;
  };
  for (const auto& fixture : {Fixture{2.0, 2.34, 0.0093424061433043234054},
                              Fixture{8.0, 9.0, 0.014148542782748111039},
                              Fixture{-9.0, -8.0, 0.014148542782748111039},
                              Fixture{20.0, 22.0, 0.002463261615052161518},
                              Fixture{40.0, 41.0, 0.000622668378591386263},
                              Fixture{-41.0, -40.0, 0.000622668378591386263}}) {
    const auto law = truncatedNormal(0.0, 1.0, fixture.lower, fixture.upper);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    const auto result = variance(law.value(), policy(), limits);
    VSS_CHECK(result.hasValue());
    if (result) {
      VSS_CHECK(std::abs(result.value() - fixture.variance) <=
                2.0e-11 * fixture.variance);
    }
  }
  // Independent positive-integral references in the scaled tail coordinate
  // y = a (z-a), with density proportional to exp(-y-y*y/(2*a*a)).
  struct TailFixture {
    Scalar lower;
    Scalar variance;
  };
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  for (const auto& fixture :
       {TailFixture{8.0, 0.014324883443340910176},
        TailFixture{20.0, 0.002463261615052163600},
        TailFixture{40.0, 0.0006226683785913887735},
        TailFixture{100.0, 0.00009994004994826345036},
        TailFixture{200.0, 0.00002499625078104771828},
        TailFixture{1000.0, 0.0000009999940000499994820}}) {
    for (const bool reflected : {false, true}) {
      const auto law =
          truncatedNormal(0.0, 1.0, reflected ? -infinity : fixture.lower,
                          reflected ? -fixture.lower : infinity);
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      const auto result = variance(law.value(), policy(), limits);
      VSS_CHECK(result.hasValue());
      if (result) {
        VSS_CHECK(std::abs(result.value() - fixture.variance) <=
                  2.0e-11 * fixture.variance);
      }
    }
  }
  const auto ordinary = normal(0.0, 1.0);
  VSS_CHECK(ordinary.hasValue());
  if (!ordinary) {
    return;
  }
  for (const Scalar invalid :
       {-1.0, 0.0, std::numeric_limits<Scalar>::infinity(),
        std::numeric_limits<Scalar>::quiet_NaN()}) {
    auto absolute = policy();
    absolute.iteration.abs = invalid;
    auto relative = policy();
    relative.iteration.rel = invalid;
    auto logarithmic = policy();
    logarithmic.abs_log_error = invalid;
    VSS_CHECK(variance(ordinary.value(), absolute, limits).status().code() ==
              ErrorCode::InvalidTolerance);
    VSS_CHECK(variance(ordinary.value(), relative, limits).status().code() ==
              ErrorCode::InvalidTolerance);
    VSS_CHECK(variance(ordinary.value(), logarithmic, limits).status().code() ==
              ErrorCode::InvalidTolerance);
  }
}

void factoriesAcceptNominalFamilies() {
  VSS_CHECK(normal(0.0, 1.0).hasValue());
  VSS_CHECK(studentT(3.0, 0.0, 1.0).hasValue());
  VSS_CHECK(laplace(0.0, 1.0).hasValue());
  VSS_CHECK(logistic(0.0, 1.0).hasValue());
  VSS_CHECK(lognormal(0.0, 1.0).hasValue());
  VSS_CHECK(gamma(2.0, 1.0).hasValue());
  VSS_CHECK(beta(2.0, 3.0).hasValue());
  VSS_CHECK(weibull(2.0, 1.0).hasValue());
  VSS_CHECK(skewNormal(0.0, 1.0, 1.0).hasValue());
  VSS_CHECK(uniform(-1.0, 2.0).hasValue());
  VSS_CHECK(triangular(0.0, 1.0, 2.0).hasValue());
  VSS_CHECK(
      truncatedNormal(0.0, 1.0, 0.0, std::numeric_limits<Scalar>::infinity())
          .hasValue());
  VSS_CHECK(bernoulli(0.25).hasValue());
  VSS_CHECK(binomial(2U, 0.25).hasValue());
  VSS_CHECK(poisson(1.0).hasValue());
  VSS_CHECK(negativeBinomial(1.0, 0.5).hasValue());
  VSS_CHECK(chiSquare(2.0).hasValue());
  VSS_CHECK(fisherF(2.0, 4.0).hasValue());
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.construct
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.finite-convolution.construct
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.mixture.construct
void compositeConstructionBoundaries() {
  const auto gaussian = normal(0.0, 1.0);
  const auto coin = bernoulli(0.25);
  VSS_CHECK(gaussian.hasValue() && coin.hasValue());
  if (!gaussian || !coin) {
    return;
  }
  constexpr Scalar infinity = std::numeric_limits<Scalar>::infinity();
  constexpr Scalar nan = std::numeric_limits<Scalar>::quiet_NaN();
  const std::array<WeightedLaw, 2> emptyMass{
      {{.law = gaussian.value(), .weight = 0.0},
       {.law = coin.value(), .weight = 0.0}}};
  const std::array<WeightedLaw, 2> incompatible{
      {{.law = gaussian.value(), .weight = 1.0},
       {.law = coin.value(), .weight = 1.0}}};
  const std::array<WeightedLaw, 2> ignored{
      {{.law = gaussian.value(), .weight = 1.0},
       {.law = coin.value(), .weight = 0.0}}};
  VSS_CHECK(mixture(std::span<const WeightedLaw>{}, policy()).status().code() ==
            ErrorCode::InvalidExtent);
  VSS_CHECK(mixture(emptyMass, policy()).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(mixture(incompatible, policy()).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(mixture(ignored, policy()).hasValue());
  for (const Scalar invalid : {-1.0, infinity, nan}) {
    const std::array<WeightedLaw, 1> terms{
        {{.law = gaussian.value(), .weight = invalid}}};
    VSS_CHECK(mixture(terms, policy()).status().code() ==
              ErrorCode::InvalidDomain);
  }
  const auto emptySum =
      finiteConvolution(std::span<const Distribution>{}, policy());
  VSS_CHECK(emptySum.hasValue());
  if (emptySum) {
    const auto atZero = evaluate(emptySum.value(), 0.0, policy());
    VSS_CHECK(atZero.hasValue());
    if (atZero) {
      VSS_CHECK(atZero.value().density_or_mass == 1.0);
    }
  }
  const std::array<Distribution, 2> mixedSum{gaussian.value(), coin.value()};
  VSS_CHECK(finiteConvolution(mixedSum, policy()).hasValue());
  VSS_CHECK(
      finiteConvolution(mixedSum, policy(), {8U, 1024U, 0U}).status().code() ==
      ErrorCode::InvalidDomain);

  const std::array<Scalar, 2> values{0.0, 1.0};
  const auto observations = ConstVectorView::create(values, values.size());
  VSS_CHECK(observations.hasValue());
  if (!observations) {
    return;
  }
  for (const Scalar invalid : {-1.0, infinity, nan}) {
    const std::array<Scalar, 2> weights{1.0, invalid};
    const auto masses = ConstVectorView::create(weights, weights.size());
    VSS_CHECK(masses.hasValue());
    if (masses) {
      const auto law =
          empirical(observations.value(), masses.value(),
                    {.elements = 16U, .bytes = 1024U, .evaluations = 100U});
      VSS_CHECK(!law.hasValue());
      VSS_CHECK(law.status().code() == (std::isfinite(invalid)
                                            ? ErrorCode::InvalidDomain
                                            : ErrorCode::NonFiniteInput));
    }
  }
}

void varianceRejectsInvalidPolicyAndExhaustedWork() {
  const auto normalLaw = normal(0.0, 1.0);
  const auto truncatedLaw = truncatedNormal(0.0, 1.0, -1.0, 2.0);
  VSS_CHECK(normalLaw.hasValue() && truncatedLaw.hasValue());
  if (!normalLaw || !truncatedLaw) {
    return;
  }
  constexpr Limits limits{
      .elements = 128U, .bytes = 8192U, .evaluations = 10000U};
  auto invalid = policy();
  invalid.iteration.abs = 0.0;
  const auto bad = variance(normalLaw.value(), invalid, limits);
  VSS_CHECK(!bad && bad.status().code() == ErrorCode::InvalidTolerance);

  auto noWork = policy();
  noWork.iteration.max_evaluations = 0U;
  const auto exhausted = variance(truncatedLaw.value(), noWork, limits);
  VSS_CHECK(!exhausted &&
            exhausted.status().code() == ErrorCode::ResourceLimit);
  const auto noBudget =
      variance(truncatedLaw.value(), policy(),
               Limits{.elements = 128U, .bytes = 8192U, .evaluations = 0U});
  VSS_CHECK(!noBudget && noBudget.status().code() == ErrorCode::ResourceLimit);
}

void factoriesRejectInvalidParameters() {
  VSS_CHECK(normal(0.0, 0.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(studentT(0.0, 0.0, 1.0).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(laplace(0.0, -1.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(logistic(0.0, 0.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(lognormal(0.0, 0.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(gamma(0.0, 1.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(beta(0.0, 1.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(weibull(2.0, 0.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(skewNormal(0.0, 0.0, 1.0).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(uniform(1.0, 1.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(triangular(0.0, 3.0, 2.0).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(bernoulli(1.1).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(binomial(2U, -0.1).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(poisson(-1.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(negativeBinomial(1.0, 0.0).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(chiSquare(0.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(fisherF(2.0, 0.0).status().code() == ErrorCode::InvalidDomain);
}

void evaluateNominalLawAnchors() {
  const auto standardGaussian = normal(0.0, 1.0);
  VSS_CHECK(standardGaussian.hasValue());
  if (standardGaussian) {
    const auto gaussian = evaluate(standardGaussian.value(), 0.0, policy());
    VSS_CHECK(gaussian.hasValue());
    if (gaussian) {
      VSS_CHECK(std::abs(gaussian.value().density_or_mass -
                         (1.0 / std::sqrt(2.0 * std::numbers::pi))) < 1.0e-14);
      VSS_CHECK(gaussian.value().cdf == 0.5);
      VSS_CHECK(gaussian.value().survival == 0.5);
    }
    const auto atPositiveInfinity =
        evaluate(standardGaussian.value(),
                 std::numeric_limits<Scalar>::infinity(), policy());
    VSS_CHECK(atPositiveInfinity.hasValue());
    if (atPositiveInfinity) {
      VSS_CHECK(atPositiveInfinity.value().density_or_mass == 0.0);
      VSS_CHECK(atPositiveInfinity.value().cdf == 1.0);
      VSS_CHECK(atPositiveInfinity.value().survival == 0.0);
    }
  }
  const auto bernoulliLaw = bernoulli(0.25);
  VSS_CHECK(bernoulliLaw.hasValue());
  if (bernoulliLaw) {
    const auto atZero = evaluate(bernoulliLaw.value(), 0.0, policy());
    VSS_CHECK(atZero.hasValue());
    if (atZero) {
      VSS_CHECK(atZero.value().density_or_mass == 0.75);
      VSS_CHECK(atZero.value().cdf == 0.75);
      VSS_CHECK(atZero.value().on_support);
    }
  }
  const auto chiSquareLaw = chiSquare(2.0);
  VSS_CHECK(chiSquareLaw.hasValue());
  if (chiSquareLaw) {
    const auto result = evaluate(chiSquareLaw.value(), 4.0, policy());
    VSS_CHECK(result.hasValue());
    if (result) {
      VSS_CHECK(std::abs(result.value().survival - std::exp(-2.0)) < 1.0e-13);
    }
  }

  const auto checkLaw = [](Result<Distribution> law, Scalar x,
                           Scalar expectedDensity, Scalar expectedCdf,
                           Scalar expectedSurvival) {
    VSS_CHECK(law.hasValue());
    if (law) {
      const auto result = evaluate(law.value(), x, policy());
      VSS_CHECK(result.hasValue());
      if (result) {
        VSS_CHECK(std::abs(result.value().density_or_mass - expectedDensity) <
                  2.0e-12);
        VSS_CHECK(std::abs(result.value().cdf - expectedCdf) < 2.0e-12);
        VSS_CHECK(std::abs(result.value().survival - expectedSurvival) <
                  2.0e-12);
      }
    }
  };
  const Scalar normalDensity = 1.0 / std::sqrt(2.0 * std::numbers::pi);
  const Scalar expMinusOne = std::exp(-1.0);
  checkLaw(studentT(1.0, 0.0, 1.0), 0.0, std::numbers::inv_pi, 0.5, 0.5);
  checkLaw(laplace(0.0, 1.0), 0.0, 0.5, 0.5, 0.5);
  checkLaw(logistic(0.0, 1.0), 0.0, 0.25, 0.5, 0.5);
  checkLaw(lognormal(0.0, 1.0), 1.0, normalDensity, 0.5, 0.5);
  checkLaw(gamma(2.0, 1.0), 1.0, expMinusOne, 1.0 - 2.0 * expMinusOne,
           2.0 * expMinusOne);
  checkLaw(beta(2.0, 3.0), 0.4, 1.728, 0.5248, 0.4752);
  checkLaw(weibull(1.0, 2.0), 2.0, expMinusOne / 2.0, 1.0 - expMinusOne,
           expMinusOne);
  checkLaw(skewNormal(0.0, 1.0, 0.0), 0.0, normalDensity, 0.5, 0.5);
  checkLaw(uniform(-1.0, 2.0), 0.5, 1.0 / 3.0, 0.5, 0.5);
  checkLaw(triangular(0.0, 1.0, 2.0), 1.0, 1.0, 0.5, 0.5);
  checkLaw(
      truncatedNormal(0.0, 1.0, 0.0, std::numeric_limits<Scalar>::infinity()),
      0.0, std::sqrt(2.0 * std::numbers::inv_pi), 0.0, 1.0);
  checkLaw(binomial(2U, 0.25), 0.0, 0.5625, 0.5625, 0.4375);
  checkLaw(poisson(1.0), 1.0, expMinusOne, 2.0 * expMinusOne,
           1.0 - 2.0 * expMinusOne);
  checkLaw(negativeBinomial(1.0, 0.5), 1.0, 0.25, 0.75, 0.25);
  checkLaw(fisherF(2.0, 2.0), 2.0, 1.0 / 9.0, 2.0 / 3.0, 1.0 / 3.0);
}

void acceptedFactoryFixturesAndEndpoints() {
  const auto gaussian = evaluate(normal(0.0, 1.0).value(), 40.0, policy());
  VSS_CHECK(gaussian.hasValue());
  if (gaussian) {
    VSS_CHECK(std::abs(gaussian.value().log_tails.log_survival -
                       -804.6084420137539) < 2.0e-9);
  }

  const auto coin = bernoulli(0.25).value();
  const auto coinAtOne = evaluate(coin, 1.0, policy());
  const auto coinAtHalf = evaluate(coin, 0.5, policy());
  const auto coinMean = mean(coin, policy(), {8U, 128U, 100U});
  VSS_CHECK(coinAtOne.hasValue() && coinAtHalf.hasValue() &&
            coinMean.hasValue());
  if (coinAtOne && coinAtHalf && coinMean) {
    VSS_CHECK(coinAtOne.value().density_or_mass == 0.25);
    VSS_CHECK(coinAtHalf.value().density_or_mass == 0.0);
    VSS_CHECK(coinMean.value() == 0.25);
  }
  for (const auto& [probability, atom] :
       {std::pair{0.0, 0.0}, std::pair{1.0, 1.0}}) {
    const auto law = bernoulli(probability).value();
    const auto atAtom = evaluate(law, atom, policy());
    const auto atOther = evaluate(law, 1.0 - atom, policy());
    VSS_CHECK(atAtom.hasValue() && atOther.hasValue());
    if (atAtom && atOther) {
      VSS_CHECK(atAtom.value().density_or_mass == 1.0);
      VSS_CHECK(atAtom.value().cdf == 1.0);
      VSS_CHECK(atOther.value().density_or_mass == 0.0);
      VSS_CHECK(atOther.value().cdf == (atom == 0.0 ? 1.0 : 0.0));
    }
  }
  VSS_CHECK(bernoulli(-0.25).status().code() == ErrorCode::InvalidDomain);

  const auto betaUniform = beta(1.0, 1.0).value();
  const auto betaAtQuarter = evaluate(betaUniform, 0.25, policy());
  const auto betaAnchor = evaluate(beta(2.0, 1.0).value(), 0.5, policy());
  VSS_CHECK(betaAtQuarter.hasValue() && betaAnchor.hasValue());
  if (betaAtQuarter && betaAnchor) {
    VSS_CHECK(betaAtQuarter.value().density_or_mass == 1.0);
    VSS_CHECK(std::abs(betaAtQuarter.value().cdf - 0.25) < 1.0e-14);
    VSS_CHECK(std::abs(betaAnchor.value().cdf - 0.25) < 1.0e-14);
  }

  const auto binomialLaw = binomial(2U, 0.25).value();
  const auto binomialAtZero = evaluate(binomialLaw, 0.0, policy());
  const auto binomialAtOne = evaluate(binomialLaw, 1.0, policy());
  const auto binomialMean = mean(binomialLaw, policy(), {8U, 128U, 100U});
  const auto binomialAnchor = binomial(2U, 0.5).value();
  const auto binomialAnchorAtZero = evaluate(binomialAnchor, 0.0, policy());
  const auto binomialAnchorAtOne = evaluate(binomialAnchor, 1.0, policy());
  VSS_CHECK(binomialAtZero.hasValue() && binomialAtOne.hasValue() &&
            binomialMean.hasValue() && binomialAnchorAtZero.hasValue() &&
            binomialAnchorAtOne.hasValue());
  if (binomialAtZero && binomialAtOne && binomialMean && binomialAnchorAtZero &&
      binomialAnchorAtOne) {
    VSS_CHECK(std::abs(binomialAtZero.value().density_or_mass - 9.0 / 16.0) <
              1.0e-14);
    VSS_CHECK(std::abs(binomialAtOne.value().density_or_mass - 3.0 / 8.0) <
              1.0e-14);
    VSS_CHECK(std::abs(binomialMean.value() - 0.5) < 1.0e-14);
    VSS_CHECK(std::abs(binomialAnchorAtZero.value().cdf - 0.25) < 1.0e-14);
    VSS_CHECK(std::abs(binomialAnchorAtOne.value().cdf - 0.75) < 1.0e-14);
  }
  for (const auto& [trials, probability, atom] :
       {std::tuple{0U, 1.0, 0.0}, std::tuple{2U, 0.0, 0.0},
        std::tuple{2U, 1.0, 2.0}}) {
    const auto law = binomial(trials, probability).value();
    const auto atAtom = evaluate(law, atom, policy());
    VSS_CHECK(atAtom.hasValue());
    if (atAtom) {
      VSS_CHECK(atAtom.value().density_or_mass == 1.0);
      VSS_CHECK(atAtom.value().cdf == 1.0);
    }
  }
  VSS_CHECK(binomial(2U, 1.25).status().code() == ErrorCode::InvalidDomain);

  const auto chiSquareLaw = chiSquare(2.0).value();
  const auto chiSquareAtFour = evaluate(chiSquareLaw, 4.0, policy());
  const auto chiSquareAtTwo = evaluate(chiSquareLaw, 2.0, policy());
  VSS_CHECK(chiSquareAtFour.hasValue() && chiSquareAtTwo.hasValue());
  if (chiSquareAtFour && chiSquareAtTwo) {
    VSS_CHECK(std::abs(chiSquareAtFour.value().survival - std::exp(-2.0)) <
              1.0e-13);
    VSS_CHECK(std::abs(chiSquareAtFour.value().log_tails.log_survival + 2.0) <
              1.0e-13);
    VSS_CHECK(std::abs(chiSquareAtTwo.value().survival -
                       1.0 / std::numbers::e) < 1.0e-13);
  }

  const auto empiricalLaw = [] {
    std::array<Scalar, 2> observations{0.0, 2.0};
    std::array<Scalar, 2> masses{1.0, 3.0};
    const auto observationView = ConstVectorView::create(observations, 2U);
    const auto massView = ConstVectorView::create(masses, 2U);
    auto law = empirical(observationView.value(), massView.value(),
                         {16U, 1024U, 100U});
    observations = {10.0, 20.0};
    masses = {0.0, 0.0};
    return law.value();
  }();
  const auto empiricalAtZero = evaluate(empiricalLaw, 0.0, policy());
  const auto empiricalAtTwo = evaluate(empiricalLaw, 2.0, policy());
  const auto empiricalMean = mean(empiricalLaw, policy(), {8U, 128U, 100U});
  VSS_CHECK(empiricalAtZero.hasValue() && empiricalAtTwo.hasValue() &&
            empiricalMean.hasValue());
  if (empiricalAtZero && empiricalAtTwo && empiricalMean) {
    VSS_CHECK(empiricalAtZero.value().density_or_mass == 0.25);
    VSS_CHECK(empiricalAtTwo.value().density_or_mass == 0.75);
    VSS_CHECK(empiricalMean.value() == 1.5);
  }
  const std::array<Scalar, 3> duplicateAtoms{0.0, 0.0, 2.0};
  const std::array<Scalar, 3> duplicateMasses{1.0, 1.0, 1.0};
  const auto duplicateValues =
      ConstVectorView::create(duplicateAtoms, duplicateAtoms.size());
  const auto duplicateWeights =
      ConstVectorView::create(duplicateMasses, duplicateMasses.size());
  const auto duplicateLaw = empirical(
      duplicateValues.value(), duplicateWeights.value(), {16U, 1024U, 100U});
  VSS_CHECK(duplicateLaw.hasValue());
  if (duplicateLaw) {
    const auto massAtZero = evaluate(duplicateLaw.value(), 0.0, policy());
    VSS_CHECK(massAtZero.hasValue());
    if (massAtZero) {
      VSS_CHECK(std::abs(massAtZero.value().density_or_mass - 2.0 / 3.0) <
                1.0e-14);
    }
  }
  const std::array<Scalar, 1> oneObservation{1.0};
  const std::array<Scalar, 1> zeroMass{0.0};
  const auto oneObservationView =
      ConstVectorView::create(oneObservation, oneObservation.size());
  const auto zeroMassView = ConstVectorView::create(zeroMass, zeroMass.size());
  VSS_CHECK(empirical(oneObservationView.value(), zeroMassView.value(),
                      {8U, 128U, 100U})
                .status()
                .code() == ErrorCode::InvalidDomain);

  const auto fisherLaw = fisherF(2.0, 2.0).value();
  const auto fisherAtOne = evaluate(fisherLaw, 1.0, policy());
  const auto fisherAtThree = evaluate(fisherLaw, 3.0, policy());
  const auto fisherFirstMoment = rawMoment(fisherLaw, 1U, policy());
  VSS_CHECK(fisherAtOne.hasValue() && fisherAtThree.hasValue());
  if (fisherAtOne && fisherAtThree) {
    VSS_CHECK(std::abs(fisherAtOne.value().cdf - 0.5) < 1.0e-13);
    VSS_CHECK(std::abs(fisherAtThree.value().cdf - 0.75) < 1.0e-13);
  }
  VSS_CHECK(fisherFirstMoment.status().code() == ErrorCode::InvalidDomain);

  const auto gammaLaw = gamma(1.0, 2.0).value();
  const auto gammaAtFour = evaluate(gammaLaw, 4.0, policy());
  const auto gammaMean = mean(gammaLaw, policy(), {8U, 128U, 100U});
  const auto gammaAnchor = evaluate(gamma(2.0, 1.0).value(), 1.0, policy());
  VSS_CHECK(gammaAtFour.hasValue() && gammaMean.hasValue() &&
            gammaAnchor.hasValue());
  if (gammaAtFour && gammaMean && gammaAnchor) {
    VSS_CHECK(std::abs(gammaAtFour.value().survival - std::exp(-2.0)) <
              1.0e-13);
    VSS_CHECK(std::abs(gammaMean.value() - 2.0) < 1.0e-13);
    VSS_CHECK(std::abs(gammaAnchor.value().survival - 2.0 / std::numbers::e) <
              1.0e-13);
  }

  const auto laplaceTail =
      evaluate(laplace(0.0, 1.0).value(), std::numbers::ln2, policy());
  VSS_CHECK(laplaceTail.hasValue());
  if (laplaceTail) {
    VSS_CHECK(std::abs(laplaceTail.value().survival - 0.25) < 1.0e-13);
  }
  const auto logisticLaw = logistic(0.0, 1.0).value();
  const auto logisticAtZero = evaluate(logisticLaw, 0.0, policy());
  const auto logisticTail = evaluate(logisticLaw, std::log(3.0), policy());
  VSS_CHECK(logisticAtZero.hasValue() && logisticTail.hasValue());
  if (logisticAtZero && logisticTail) {
    VSS_CHECK(std::abs(logisticAtZero.value().log_tails.log_cdf +
                       std::log(2.0)) < 1.0e-13);
    VSS_CHECK(std::abs(logisticAtZero.value().log_tails.log_survival +
                       std::log(2.0)) < 1.0e-13);
    VSS_CHECK(std::abs(logisticTail.value().survival - 0.25) < 1.0e-13);
  }
  const auto lognormalLaw = lognormal(0.0, 1.0).value();
  const auto lognormalAtZero = evaluate(lognormalLaw, 0.0, policy());
  const auto lognormalMean = rawMoment(lognormalLaw, 1U, policy());
  VSS_CHECK(lognormalAtZero.hasValue() && lognormalMean.hasValue());
  if (lognormalAtZero && lognormalMean) {
    VSS_CHECK(lognormalAtZero.value().cdf == 0.0);
    VSS_CHECK(std::abs(lognormalMean.value() - std::exp(0.5)) < 1.0e-13);
  }
}

void quantilesMomentsSamplingAndComposites() {
  auto gaussian = normal(0.0, 1.0);
  auto coin = bernoulli(0.25);
  VSS_CHECK(gaussian.hasValue());
  VSS_CHECK(coin.hasValue());
  if (gaussian && coin) {
    const auto median = quantile(gaussian.value(), 0.5, policy());
    VSS_CHECK(median.hasValue());
    if (median) {
      VSS_CHECK(std::abs(median.value()) < 1.0e-8);
    }
    const auto discreteMedian = quantile(coin.value(), 0.5, policy());
    VSS_CHECK(discreteMedian.hasValue());
    if (discreteMedian) {
      VSS_CHECK(discreteMedian.value() == 0.0);
    }
    VSS_CHECK(std::abs(rawMoment(gaussian.value(), 0U, policy()).value() -
                       1.0) < 1.0e-14);
    VSS_CHECK(std::abs(rawMoment(gaussian.value(), 2U, policy()).value() -
                       1.0) < 1.0e-12);
    VSS_CHECK(std::abs(mean(gaussian.value(), policy(), {16U, 4096U, 1000U})
                           .value()) < 1.0e-12);
    VSS_CHECK(
        std::abs(
            variance(gaussian.value(), policy(), {16U, 4096U, 1000U}).value() -
            1.0) < 1.0e-12);
    VSS_CHECK(rawMoment(studentT(1.0, 0.0, 1.0).value(), 1U, policy())
                  .status()
                  .code() == ErrorCode::InvalidDomain);

    Rng first(12345U);
    Rng replay(12345U);
    const auto firstDraw = sample(coin.value(), first, policy());
    const auto replayDraw = sample(coin.value(), replay, policy());
    VSS_CHECK(firstDraw.hasValue() && replayDraw.hasValue());
    if (firstDraw && replayDraw) {
      VSS_CHECK(firstDraw.value() == replayDraw.value());
      VSS_CHECK(firstDraw.value() == 0.0 || firstDraw.value() == 1.0);
    }
  }

  const auto left = bernoulli(0.5);
  const auto right = bernoulli(0.5);
  VSS_CHECK(left.hasValue() && right.hasValue());
  if (left && right) {
    const std::array<Distribution, 2> terms{left.value(), right.value()};
    const auto convolved = finiteConvolution(terms, policy());
    VSS_CHECK(convolved.hasValue());
    if (convolved) {
      const auto atOne = evaluate(convolved.value(), 1.0, policy());
      VSS_CHECK(atOne.hasValue());
      if (atOne) {
        VSS_CHECK(std::abs(atOne.value().density_or_mass - 0.5) < 1.0e-14);
      }
    }
    const std::array<WeightedLaw, 2> components{
        {{left.value(), 0.25}, {right.value(), 0.75}}};
    const auto mixed = mixture(components, policy());
    VSS_CHECK(mixed.hasValue());
    if (mixed) {
      const auto atOne = evaluate(mixed.value(), 1.0, policy());
      VSS_CHECK(atOne.hasValue());
      if (atOne) {
        VSS_CHECK(std::abs(atOne.value().density_or_mass - 0.5) < 1.0e-14);
      }
    }
  }

  const std::array<Scalar, 3> observations{0.0, 2.0, 2.0};
  const std::array<Scalar, 3> masses{1.0, 1.0, 2.0};
  const auto observationView =
      ConstVectorView::create(observations, observations.size());
  const auto massView = ConstVectorView::create(masses, masses.size());
  VSS_CHECK(observationView.hasValue() && massView.hasValue());
  if (observationView && massView) {
    const auto law = empirical(observationView.value(), massView.value(),
                               {1024U, 16384U, 10000U});
    VSS_CHECK(law.hasValue());
    if (law) {
      const auto atZero = evaluate(law.value(), 0.0, policy());
      VSS_CHECK(atZero.hasValue());
      if (atZero) {
        VSS_CHECK(std::abs(atZero.value().density_or_mass - 0.25) < 1.0e-14);
        VSS_CHECK(atZero.value().cdf == 0.25);
      }
    }
  }

  const std::array<Scalar, 2> tailObservations{0.0, 1.0};
  const std::array<Scalar, 2> tailMasses{1.0e200, 1.0e188};
  const auto tailObservationView =
      ConstVectorView::create(tailObservations, tailObservations.size());
  const auto tailMassView =
      ConstVectorView::create(tailMasses, tailMasses.size());
  const auto tailLaw = empirical(tailObservationView.value(),
                                 tailMassView.value(), {32U, 1024U, 100U});
  VSS_CHECK(tailLaw.hasValue());
  if (tailLaw) {
    const auto atFirstAtom = evaluate(tailLaw.value(), 0.0, policy());
    VSS_CHECK(atFirstAtom.hasValue());
    if (atFirstAtom) {
      VSS_CHECK(std::abs(atFirstAtom.value().survival - 1.0e-12) < 3.0e-24);
    }
    VSS_CHECK(quantile(tailLaw.value(), 1.0 - 5.0e-13, policy()).value() ==
              1.0);
  }
}

void compositeInputLimitsPreflight() {
  const auto first = normal(0.0, 1.0);
  const auto second = normal(1.0, 1.0);
  VSS_CHECK(first.hasValue() && second.hasValue());
  if (first && second) {
    const std::array<WeightedLaw, 2> terms{WeightedLaw{first.value(), 0.5},
                                           WeightedLaw{second.value(), 0.5}};
    const auto limited = mixture(terms, policy(), {1U, 4096U, 100U});
    VSS_CHECK(limited.status().code() == ErrorCode::ResourceLimit);
  }

  const std::array<Scalar, 2> observations{1.0, 2.0};
  const std::array<Scalar, 2> masses{1.0, 1.0};
  const auto observationView = ConstVectorView::create(observations, 2U);
  const auto massView = ConstVectorView::create(masses, 2U);
  VSS_CHECK(observationView.hasValue() && massView.hasValue());
  if (observationView && massView) {
    const auto limited =
        empirical(observationView.value(), massView.value(), {1U, 4096U, 100U});
    VSS_CHECK(limited.status().code() == ErrorCode::ResourceLimit);

    const auto oneByteShort =
        empirical(observationView.value(), massView.value(),
                  {8U, std::size_t{4U} * 2U * sizeof(Scalar) - 1U, 100U});
    VSS_CHECK(oneByteShort.status().code() == ErrorCode::ResourceLimit);
    const auto exactStorage =
        empirical(observationView.value(), massView.value(),
                  {8U, std::size_t{4U} * 2U * sizeof(Scalar), 100U});
    VSS_CHECK(exactStorage.hasValue());
  }
}

void c059DiscreteCompositeAcceptance() {
  const auto left = bernoulli(0.5);
  const auto right = bernoulli(0.5);
  VSS_CHECK(left.hasValue() && right.hasValue());
  if (left && right) {
    const std::array<Distribution, 2> terms{left.value(), right.value()};
    const auto verifyCoinSum = [](const Result<Distribution>& law) {
      VSS_CHECK(law.hasValue());
      if (!law) {
        return;
      }
      struct ExpectedEvaluation {
        Scalar point;
        Scalar mass;
        Scalar cdf;
      };
      constexpr std::array<ExpectedEvaluation, 3> expected{
          {{.point = 0.0, .mass = 0.25, .cdf = 0.25},
           {.point = 1.0, .mass = 0.5, .cdf = 0.75},
           {.point = 2.0, .mass = 0.25, .cdf = 1.0}}};
      for (const auto& testCase : expected) {
        const auto value = evaluate(law.value(), testCase.point, policy());
        VSS_CHECK(value.hasValue());
        if (value) {
          VSS_CHECK(std::abs(value.value().density_or_mass - testCase.mass) <
                    1.0e-14);
          VSS_CHECK(std::abs(value.value().cdf - testCase.cdf) < 1.0e-14);
        }
      }
    };

    verifyCoinSum(finiteConvolution(terms, policy()));
    verifyCoinSum(finiteConvolution(
        terms, policy(), {.elements = 12U, .bytes = 96U, .evaluations = 6U}));
    const auto exhausted = finiteConvolution(
        terms, policy(), {.elements = 12U, .bytes = 96U, .evaluations = 5U});
    VSS_CHECK(!exhausted.hasValue());
    VSS_CHECK(exhausted.status().code() == ErrorCode::ResourceLimit);
  }

  const auto pointMass = [](Scalar point) {
    const std::array<Scalar, 1> observations{point};
    const std::array<Scalar, 1> masses{1.0};
    const auto observationView =
        ConstVectorView::create(observations, observations.size());
    const auto massView = ConstVectorView::create(masses, masses.size());
    if (!observationView || !massView) {
      return Result<Distribution>::failure(ErrorCode::InvalidExtent,
                                           "invalid point-mass fixture");
    }
    return empirical(observationView.value(), massView.value(),
                     {.elements = 4U, .bytes = 32U, .evaluations = 1U});
  };
  const auto atZero = pointMass(0.0);
  const auto atTwo = pointMass(2.0);
  const auto atTen = pointMass(10.0);
  VSS_CHECK(atZero.hasValue() && atTwo.hasValue() && atTen.hasValue());
  if (atZero && atTwo && atTen) {
    const std::array<WeightedLaw, 3> terms{
        {{.law = atZero.value(), .weight = 0.25},
         {.law = atTwo.value(), .weight = 0.75},
         {.law = atTen.value(), .weight = 0.0}}};
    const auto shortOverload = mixture(terms, policy());
    const auto limitsOverload = mixture(
        terms, policy(), {.elements = 3U, .bytes = 128U, .evaluations = 3U});
    VSS_CHECK(shortOverload.hasValue() && limitsOverload.hasValue());
    for (const auto& law : {shortOverload, limitsOverload}) {
      if (!law) {
        continue;
      }
      const auto zero = evaluate(law.value(), 0.0, policy());
      const auto two = evaluate(law.value(), 2.0, policy());
      const auto excluded = evaluate(law.value(), 10.0, policy());
      VSS_CHECK(zero.hasValue() && two.hasValue() && excluded.hasValue());
      if (zero && two && excluded) {
        VSS_CHECK(std::abs(zero.value().density_or_mass - 0.25) < 1.0e-14);
        VSS_CHECK(std::abs(zero.value().cdf - 0.25) < 1.0e-14);
        VSS_CHECK(std::abs(two.value().density_or_mass - 0.75) < 1.0e-14);
        VSS_CHECK(two.value().cdf == 1.0);
        VSS_CHECK(excluded.value().density_or_mass == 0.0);
        VSS_CHECK(excluded.value().cdf == 1.0);
      }
    }

    const auto normalLaw = normal(0.0, 1.0);
    VSS_CHECK(normalLaw.hasValue());
    if (normalLaw) {
      const std::array<WeightedLaw, 2> mixedMeasures{
          {{.law = atZero.value(), .weight = 0.5},
           {.law = normalLaw.value(), .weight = 0.5}}};
      const auto rejected = mixture(mixedMeasures, policy());
      VSS_CHECK(!rejected.hasValue());
      VSS_CHECK(rejected.status().code() == ErrorCode::InvalidDomain);
    }
  }

  if (atZero) {
    const auto atCap = [&]() {
      std::vector<WeightedLaw> terms;
      terms.reserve(1024U);
      for (Index index = 0U; index < 1024U; ++index) {
        const auto component = pointMass(static_cast<Scalar>(index));
        VSS_CHECK(component.hasValue());
        if (!component) {
          return component;
        }
        terms.push_back(WeightedLaw{.law = component.value(), .weight = 1.0});
      }
      return mixture(
          terms, policy(),
          {.elements = 1024U, .bytes = 65536U, .evaluations = 1024U});
    }();
    VSS_CHECK(atCap.hasValue());
    if (atCap) {
      constexpr std::array<Index, 3> retainedIndices{0U, 511U, 1023U};
      for (const Index index : retainedIndices) {
        const auto point = static_cast<Scalar>(index);
        const auto retained = evaluate(atCap.value(), point, policy());
        VSS_CHECK(retained.hasValue());
        if (retained) {
          const Scalar expected_cdf = static_cast<Scalar>(index + 1U) / 1024.0;
          VSS_CHECK(std::abs(retained.value().density_or_mass -
                             (1.0 / 1024.0)) < 1.0e-14);
          VSS_CHECK(std::abs(retained.value().cdf - expected_cdf) < 1.0e-14);
        }
      }
    }

    const auto overCap = [&]() {
      std::vector<WeightedLaw> terms;
      terms.reserve(1025U);
      for (Index index = 0U; index < 1025U; ++index) {
        terms.push_back(WeightedLaw{.law = atZero.value(), .weight = 1.0});
      }
      return mixture(
          terms, policy(),
          {.elements = 1025U, .bytes = 65536U, .evaluations = 1025U});
    }();
    VSS_CHECK(!overCap.hasValue());
    VSS_CHECK(overCap.status().code() == ErrorCode::ResourceLimit);
  }

  const auto standardNormal = normal(0.0, 1.0);
  VSS_CHECK(standardNormal.hasValue());
  if (standardNormal) {
    const auto ownedNormalMixture = []() {
      auto first = normal(0.0, 1.0);
      if (!first) {
        return first;
      }
      auto second = normal(0.0, 1.0);
      if (!second) {
        return second;
      }
      const std::array<WeightedLaw, 2> sourceTerms{
          {{.law = first.value(), .weight = 0.5},
           {.law = second.value(), .weight = 0.5}}};
      return mixture(sourceTerms, policy());
    }();
    VSS_CHECK(ownedNormalMixture.hasValue());
    if (ownedNormalMixture) {
      constexpr std::array<Scalar, 5> lawCheckpoints{-3.0, -1.0, 0.0, 1.5, 5.0};
      for (const Scalar point : lawCheckpoints) {
        const auto expected = evaluate(standardNormal.value(), point, policy());
        const auto retained =
            evaluate(ownedNormalMixture.value(), point, policy());
        VSS_CHECK(expected.hasValue() && retained.hasValue());
        if (expected && retained) {
          VSS_CHECK(std::abs(retained.value().density_or_mass -
                             expected.value().density_or_mass) < 1.0e-14);
          VSS_CHECK(std::abs(retained.value().cdf - expected.value().cdf) <
                    1.0e-14);
          VSS_CHECK(std::abs(retained.value().survival -
                             expected.value().survival) < 1.0e-14);
          VSS_CHECK(std::abs(retained.value().log_tails.log_cdf -
                             expected.value().log_tails.log_cdf) < 1.0e-14);
          VSS_CHECK(std::abs(retained.value().log_tails.log_survival -
                             expected.value().log_tails.log_survival) <
                    1.0e-14);
        }
      }
    }

    const std::array<Distribution, 2> normalTerms{standardNormal.value(),
                                                  standardNormal.value()};
    const auto sum = finiteConvolution(normalTerms, policy());
    const auto boundedSum =
        finiteConvolution(normalTerms, policy(),
                          {.elements = 2U, .bytes = 128U, .evaluations = 2U});
    VSS_CHECK(sum.hasValue() && boundedSum.hasValue());
    for (const auto& law : {sum, boundedSum}) {
      if (!law) {
        continue;
      }
      VSS_CHECK(law.value().family() == Family::normal);
      const auto summedMean = mean(law.value(), policy(), {8U, 128U, 100U});
      const auto summedVariance =
          variance(law.value(), policy(), {8U, 128U, 100U});
      VSS_CHECK(summedMean.hasValue() && summedVariance.hasValue());
      if (summedMean && summedVariance) {
        VSS_CHECK(std::abs(summedMean.value()) < 1.0e-14);
        VSS_CHECK(std::abs(summedVariance.value() - 2.0) < 1.0e-14);
      }
      const auto center = evaluate(law.value(), 0.0, policy());
      VSS_CHECK(center.hasValue());
      if (center) {
        VSS_CHECK(std::abs(center.value().density_or_mass -
                           (1.0 / std::sqrt(4.0 * std::numbers::pi))) <
                  1.0e-14);
        VSS_CHECK(center.value().cdf == 0.5);
        VSS_CHECK(center.value().survival == 0.5);
      }
    }

    const std::array<WeightedLaw, 2> identicalNormals{
        {{.law = standardNormal.value(), .weight = 0.5},
         {.law = standardNormal.value(), .weight = 0.5}}};
    const auto shortMixture = mixture(identicalNormals, policy());
    const auto boundedMixture =
        mixture(identicalNormals, policy(),
                {.elements = 2U, .bytes = 128U, .evaluations = 2U});
    VSS_CHECK(shortMixture.hasValue() && boundedMixture.hasValue());
    for (const auto& law : {shortMixture, boundedMixture}) {
      if (!law) {
        continue;
      }
      const auto center = evaluate(law.value(), 0.0, policy());
      VSS_CHECK(center.hasValue());
      if (center) {
        VSS_CHECK(std::abs(center.value().density_or_mass -
                           (1.0 / std::sqrt(2.0 * std::numbers::pi))) <
                  1.0e-14);
        VSS_CHECK(center.value().cdf == 0.5);
        VSS_CHECK(center.value().survival == 0.5);
        VSS_CHECK(std::abs(center.value().log_tails.log_cdf +
                           std::numbers::ln2) < 1.0e-14);
        VSS_CHECK(std::abs(center.value().log_tails.log_survival +
                           std::numbers::ln2) < 1.0e-14);
      }
    }

    std::vector<WeightedLaw> defaultOverCapTerms;
    defaultOverCapTerms.reserve(1025U);
    for (Index index = 0U; index < 1025U; ++index) {
      defaultOverCapTerms.push_back({standardNormal.value(), 1.0});
    }
    const auto defaultOverCap = mixture(defaultOverCapTerms, policy());
    VSS_CHECK(!defaultOverCap.hasValue());
    VSS_CHECK(defaultOverCap.status().code() == ErrorCode::ResourceLimit);
  }
}

Scalar negativeBinomialMassReference(Scalar successes, Scalar probability,
                                     Index count) {
  if (probability == 1.0) {
    return count == 0U ? 1.0 : 0.0;
  }
  const auto k = static_cast<Scalar>(count);
  return std::exp(std::lgamma(k + successes) - std::lgamma(successes) -
                  std::lgamma(k + 1.0) + successes * std::log(probability) +
                  k * std::log1p(-probability));
}

Scalar poissonMassReference(Scalar rate, Index count) {
  if (rate == 0.0) {
    return count == 0U ? 1.0 : 0.0;
  }
  const auto k = static_cast<Scalar>(count);
  return std::exp(-rate + k * std::log(rate) - std::lgamma(k + 1.0));
}

void c059DiscreteFactoryAcceptance() {
  constexpr Scalar tolerance = 2.0e-9;
  constexpr std::array<Scalar, 4> shapeGrid{0.5, 1.0, 2.0, 8.0};
  constexpr std::array<Scalar, 4> probabilityGrid{0.1, 0.25, 0.5, 1.0};

  for (const Scalar shape : shapeGrid) {
    for (const Scalar probability : probabilityGrid) {
      const auto law = negativeBinomial(shape, probability);
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      const Scalar expectedMean = shape * (1.0 - probability) / probability;
      const Scalar expectedVariance =
          shape * (1.0 - probability) / (probability * probability);
      const auto firstMoment = rawMoment(law.value(), 1U, policy());
      const auto secondMoment = rawMoment(law.value(), 2U, policy());
      VSS_CHECK(firstMoment.hasValue() && secondMoment.hasValue());
      if (firstMoment && secondMoment) {
        VSS_CHECK(std::abs(firstMoment.value() - expectedMean) < tolerance);
        VSS_CHECK(std::abs(secondMoment.value() -
                           (expectedMean * expectedMean + expectedVariance)) <
                  2.0e-7 * std::max(1.0, expectedMean * expectedMean));
      }

      const Scalar standardDeviation = std::sqrt(expectedVariance);
      const std::array<Index, 3> counts{
          0U, static_cast<Index>(std::floor(expectedMean)),
          static_cast<Index>(
              std::ceil(expectedMean + 3.0 * standardDeviation))};
      const auto tailLimit = static_cast<Index>(
          std::ceil(expectedMean + 20.0 * standardDeviation + 100.0));
      for (const Index count : counts) {
        const auto actual =
            evaluate(law.value(), static_cast<Scalar>(count), policy());
        VSS_CHECK(actual.hasValue());
        if (!actual) {
          continue;
        }
        Scalar expectedCdf = 0.0;
        for (Index term = 0U; term <= count; ++term) {
          expectedCdf +=
              negativeBinomialMassReference(shape, probability, term);
        }
        Scalar expectedSurvival = 0.0;
        for (Index term = count + 1U; term <= tailLimit; ++term) {
          expectedSurvival +=
              negativeBinomialMassReference(shape, probability, term);
        }
        const Scalar expectedMass =
            negativeBinomialMassReference(shape, probability, count);
        VSS_CHECK(std::abs(actual.value().density_or_mass - expectedMass) <
                  tolerance * std::max(1.0, expectedMass));
        VSS_CHECK(std::abs(actual.value().cdf - expectedCdf) < tolerance);
        VSS_CHECK(std::abs(actual.value().survival - expectedSurvival) <
                  tolerance);
        VSS_CHECK(actual.value().on_support);
      }
      if (shape == 1.0 && probability == 0.5) {
        const auto atZero = evaluate(law.value(), 0.0, policy());
        const auto atOne = evaluate(law.value(), 1.0, policy());
        VSS_CHECK(atZero.hasValue() && atOne.hasValue());
        if (atZero && atOne && firstMoment && secondMoment) {
          VSS_CHECK(std::abs(atZero.value().density_or_mass - 0.5) < tolerance);
          VSS_CHECK(std::abs(firstMoment.value() - 1.0) < tolerance);
          VSS_CHECK(std::abs(secondMoment.value() - 3.0) < tolerance);
          VSS_CHECK(std::abs(atOne.value().survival - 0.25) < tolerance);
        }
      }

      const auto negative = evaluate(law.value(), -1.0, policy());
      const auto noninteger = evaluate(law.value(), 1.5, policy());
      VSS_CHECK(negative.hasValue() && noninteger.hasValue());
      if (negative && noninteger) {
        VSS_CHECK(negative.value().density_or_mass == 0.0);
        VSS_CHECK(negative.value().cdf == 0.0);
        VSS_CHECK(negative.value().survival == 1.0);
        VSS_CHECK(!negative.value().on_support);
        VSS_CHECK(noninteger.value().density_or_mass == 0.0);
        VSS_CHECK(!noninteger.value().on_support);
        const auto atOne = evaluate(law.value(), 1.0, policy());
        VSS_CHECK(atOne.hasValue());
        if (atOne) {
          VSS_CHECK(std::abs(noninteger.value().cdf - atOne.value().cdf) <
                    tolerance);
          VSS_CHECK(std::abs(noninteger.value().survival -
                             atOne.value().survival) < tolerance);
        }
      }
    }
  }
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.variance
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.mixture.mean
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.mixture.variance
void mixtureCenteredMoments() {
  constexpr Limits limits{16U, 1024U, 100U};
  for (const Scalar shift : {0.0, 1.0e12}) {
    const auto first = normal(shift - 2.0, 0.5);
    const auto second = normal(shift + 2.0, 1.5);
    VSS_CHECK(first.hasValue() && second.hasValue());
    if (!first || !second) {
      continue;
    }
    const std::array<WeightedLaw, 2> terms{
        {{.law = first.value(), .weight = 1.0},
         {.law = second.value(), .weight = 3.0}}};
    const auto law = mixture(terms, policy(), limits);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    const auto center = mean(law.value(), policy(), limits);
    const auto spread = variance(law.value(), policy(), limits);
    VSS_CHECK(center.hasValue() && spread.hasValue());
    if (center && spread) {
      VSS_CHECK(std::abs(center.value() - (shift + 1.0)) < 1.0e-12);
      // Within-component variance plus variance of component means.
      VSS_CHECK(std::abs(spread.value() - 4.75) < 1.0e-12);
    }
  }
}

void empiricalCenteredVariance() {
  constexpr std::array<Scalar, 3> masses{1.0, 2.0, 3.0};
  const auto weights = ConstVectorView::create(masses, masses.size());
  VSS_CHECK(weights.hasValue());
  if (!weights) {
    return;
  }
  for (const Scalar offset : {0.0, 1.0e12}) {
    for (const Scalar scale : {0.25, 2.0}) {
      const std::array<Scalar, 3> values{offset, offset + scale,
                                         offset + scale};
      const auto observations = ConstVectorView::create(values, values.size());
      VSS_CHECK(observations.hasValue());
      if (!observations) {
        continue;
      }
      const auto law =
          empirical(observations.value(), weights.value(),
                    {.elements = 16U, .bytes = 1024U, .evaluations = 100U});
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      const auto actual = variance(law.value(), policy(), {16U, 1024U, 100U});
      VSS_CHECK(actual.hasValue());
      // The duplicate upper atom has mass 5/6. Center before squaring.
      const Scalar expected = scale * scale * (5.0 / 36.0);
      if (actual) {
        VSS_CHECK(std::abs(actual.value() - expected) <= 2.0e-12 * expected);
      }
    }
  }
}

void poissonLogProbabilityGrid() {
  // Sum independent log-PMF terms, retaining tails that underflow in binary64.
  const auto logAdd = [](long double a, long double b) {
    if (a < b) {
      std::swap(a, b);
    }
    return a + std::log1p(std::exp(b - a));
  };
  for (const Scalar rate : {1.0, 2.0, 15.0, 1000.0}) {
    const auto law = poisson(rate);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    const auto logMass = [rate](Index k) {
      const auto n = static_cast<long double>(k);
      return -static_cast<long double>(rate) +
             (n * std::log(static_cast<long double>(rate))) -
             std::lgamma(n + 1);
    };
    const auto near = static_cast<Index>(std::floor(rate));
    const auto far =
        static_cast<Index>(std::ceil(rate + (3.0 * std::sqrt(rate))));
    const std::array<Index, 4> counts{0U, 1U, near, far};
    for (const Index count : counts) {
      const auto actual =
          evaluate(law.value(), static_cast<Scalar>(count), policy());
      VSS_CHECK(actual.hasValue());
      if (!actual) {
        continue;
      }
      long double lower = logMass(0U);
      for (Index k = 1U; k <= count; ++k) {
        lower = logAdd(lower, logMass(k));
      }
      long double upper = logMass(count + 1U);
      const auto limit = static_cast<Index>(
          std::ceil(rate + (20.0 * std::sqrt(rate)) + 100.0));
      for (Index k = count + 2U; k <= limit; ++k) {
        upper = logAdd(upper, logMass(k));
      }
      const auto& value = actual.value();
      VSS_CHECK(value.on_support);
      VSS_CHECK(std::abs(value.log_density_or_mass - logMass(count)) <=
                2.0e-9L);
      VSS_CHECK(std::abs(value.log_tails.log_cdf - lower) <= 2.0e-9L);
      VSS_CHECK(std::abs(value.log_tails.log_survival - upper) <= 2.0e-9L);
    }
  }
}

void c059DiscreteFactoryEndpointsAndPoissonGrid() {
  constexpr Scalar tolerance = 2.0e-9;
  for (const Scalar shape : {0.5, 1.0, 2.0, 8.0}) {
    const auto negativeBinomialEndpoint = negativeBinomial(shape, 1.0);
    VSS_CHECK(negativeBinomialEndpoint.hasValue());
    if (negativeBinomialEndpoint) {
      for (const Scalar x : {0.0, 1.0, 12.0}) {
        const auto at = evaluate(negativeBinomialEndpoint.value(), x, policy());
        VSS_CHECK(at.hasValue());
        if (at) {
          VSS_CHECK(at.value().density_or_mass == (x == 0.0 ? 1.0 : 0.0));
          VSS_CHECK(at.value().cdf == 1.0);
          VSS_CHECK(at.value().survival == 0.0);
        }
      }
      for (const Index order : {1U, 2U, 3U, 4U}) {
        const auto moment =
            rawMoment(negativeBinomialEndpoint.value(), order, policy());
        VSS_CHECK(moment.hasValue());
        if (moment) {
          VSS_CHECK(moment.value() == 0.0);
        }
      }
    }
  }

  constexpr std::array<Scalar, 5> rates{0.0, 1.0, 2.0, 15.0, 1000.0};
  for (const Scalar rate : rates) {
    const auto law = poisson(rate);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    if (rate == 0.0) {
      const auto atZero = evaluate(law.value(), 0.0, policy());
      const auto positive = evaluate(law.value(), 5.0, policy());
      VSS_CHECK(atZero.hasValue() && positive.hasValue());
      if (atZero && positive) {
        VSS_CHECK(atZero.value().density_or_mass == 1.0);
        VSS_CHECK(atZero.value().cdf == 1.0);
        VSS_CHECK(positive.value().density_or_mass == 0.0);
        VSS_CHECK(positive.value().cdf == 1.0);
      }
      for (const Index order : {1U, 2U, 3U, 4U}) {
        const auto moment = rawMoment(law.value(), order, policy());
        VSS_CHECK(moment.hasValue());
        if (moment) {
          VSS_CHECK(moment.value() == 0.0);
        }
      }
      continue;
    }

    const auto firstMoment = rawMoment(law.value(), 1U, policy());
    const auto secondMoment = rawMoment(law.value(), 2U, policy());
    VSS_CHECK(firstMoment.hasValue() && secondMoment.hasValue());
    if (firstMoment && secondMoment) {
      VSS_CHECK(std::abs(firstMoment.value() - rate) <
                tolerance * std::max(1.0, rate));
      VSS_CHECK(std::abs(secondMoment.value() - (rate * rate + rate)) <
                2.0e-7 * std::max(1.0, rate * rate));
    }

    const auto nearRate = static_cast<Index>(std::floor(rate));
    const auto farTail =
        static_cast<Index>(std::ceil(rate + 3.0 * std::sqrt(rate)));
    const std::array<Index, 3> counts{0U, nearRate, farTail};
    const auto tailLimit =
        static_cast<Index>(std::ceil(rate + 20.0 * std::sqrt(rate) + 100.0));
    for (const Index count : counts) {
      const auto actual =
          evaluate(law.value(), static_cast<Scalar>(count), policy());
      VSS_CHECK(actual.hasValue());
      if (!actual) {
        continue;
      }
      Scalar expectedCdf = 0.0;
      for (Index term = 0U; term <= count; ++term) {
        expectedCdf += poissonMassReference(rate, term);
      }
      Scalar expectedSurvival = 0.0;
      for (Index term = count + 1U; term <= tailLimit; ++term) {
        expectedSurvival += poissonMassReference(rate, term);
      }
      const Scalar expectedMass = poissonMassReference(rate, count);
      VSS_CHECK(std::abs(actual.value().density_or_mass - expectedMass) <
                tolerance * std::max(1.0, expectedMass));
      VSS_CHECK(std::abs(actual.value().cdf - expectedCdf) < tolerance);
      VSS_CHECK(std::abs(actual.value().survival - expectedSurvival) <
                tolerance);
      VSS_CHECK(actual.value().on_support);
    }
    if (rate == 2.0 || rate == 15.0 || rate == 1000.0) {
      // Independent k=1 log-PMF anchor: log(lambda) - lambda. At rate 1000
      // the ordinary mass underflows, while the logarithmic result remains
      // finite and must still satisfy the specified absolute log tolerance.
      const auto atOne = evaluate(law.value(), 1.0, policy());
      VSS_CHECK(atOne.hasValue());
      if (atOne) {
        const Scalar expectedLogMass = std::log(rate) - rate;
        VSS_CHECK(std::abs(atOne.value().log_density_or_mass -
                           expectedLogMass) <= 2.0e-9);
        VSS_CHECK(atOne.value().on_support);
        const Scalar expectedMass = std::exp(expectedLogMass);
        VSS_CHECK(std::abs(atOne.value().density_or_mass - expectedMass) <=
                  2.0e-13 + 2.0e-11 * expectedMass);
      }
    }

    if (rate == 1.0) {
      const auto atZero = evaluate(law.value(), 0.0, policy());
      const auto atOne = evaluate(law.value(), 1.0, policy());
      VSS_CHECK(atZero.hasValue() && atOne.hasValue());
      if (atZero && atOne && firstMoment && secondMoment) {
        VSS_CHECK(std::abs(atZero.value().density_or_mass - std::exp(-1.0)) <
                  tolerance);
        VSS_CHECK(std::abs(firstMoment.value() - 1.0) < tolerance);
        VSS_CHECK(std::abs(atOne.value().cdf - 2.0 / std::numbers::e) <
                  tolerance);
      }
    }
    const auto negative = evaluate(law.value(), -1.0, policy());
    const auto noninteger = evaluate(law.value(), 1.5, policy());
    VSS_CHECK(negative.hasValue() && noninteger.hasValue());
    if (negative && noninteger) {
      VSS_CHECK(negative.value().density_or_mass == 0.0);
      VSS_CHECK(negative.value().cdf == 0.0);
      VSS_CHECK(negative.value().survival == 1.0);
      VSS_CHECK(!negative.value().on_support);
      VSS_CHECK(noninteger.value().density_or_mass == 0.0);
      VSS_CHECK(!noninteger.value().on_support);
      const auto atOne = evaluate(law.value(), 1.0, policy());
      VSS_CHECK(atOne.hasValue());
      if (atOne) {
        VSS_CHECK(std::abs(noninteger.value().cdf - atOne.value().cdf) <
                  tolerance);
        VSS_CHECK(std::abs(noninteger.value().survival -
                           atOne.value().survival) < tolerance);
      }
    }
  }
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.quantile
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.evaluate
void empiricalQuantileGrid() {
  constexpr std::array<Scalar, 4> masses{1.0, 0.0, 2.0, 1.0};
  const auto weights = ConstVectorView::create(masses, masses.size());
  VSS_CHECK(weights.hasValue());
  if (!weights) {
    return;
  }
  for (const Scalar offset : {0.0, 1.0e12}) {
    for (const Scalar scale : {0.25, 2.0}) {
      // Unsorted duplicate atoms and a zero-mass extreme are intentional.
      const std::array<Scalar, 4> values{
          offset + scale, offset - (10.0 * scale), offset, offset + scale};
      const auto observations = ConstVectorView::create(values, values.size());
      VSS_CHECK(observations.hasValue());
      if (!observations) {
        continue;
      }
      const auto law =
          empirical(observations.value(), weights.value(),
                    {.elements = 16U, .bytes = 1024U, .evaluations = 100U});
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      // The lower atom has mass 1/2, as does the coalesced upper atom.
      for (const Scalar coordinate : {-1.0, 0.0, 0.5, 1.0, 2.0}) {
        const auto value =
            evaluate(law.value(), offset + (coordinate * scale), policy());
        VSS_CHECK(value.hasValue());
        if (!value) {
          continue;
        }
        const Scalar expectedMass =
            (coordinate == 0.0 || coordinate == 1.0) ? 0.5 : 0.0;
        Scalar expectedCdf = 0.0;
        if (coordinate >= 1.0) {
          expectedCdf = 1.0;
        } else if (coordinate >= 0.0) {
          expectedCdf = 0.5;
        }
        VSS_CHECK(value.value().density_or_mass == expectedMass);
        VSS_CHECK(value.value().cdf == expectedCdf);
        VSS_CHECK(value.value().survival == 1.0 - expectedCdf);
        const auto logProbability = [](Scalar probability) {
          return probability == 0.0 ? -std::numeric_limits<Scalar>::infinity()
                                    : std::log(probability);
        };
        VSS_CHECK(value.value().log_density_or_mass ==
                  logProbability(expectedMass));
        VSS_CHECK(value.value().log_tails.log_cdf ==
                  logProbability(expectedCdf));
        VSS_CHECK(value.value().log_tails.log_survival ==
                  logProbability(1.0 - expectedCdf));
      }
      for (const Scalar p :
           {0.0, 0x1p-12, 0.01, 0.25, 0.5, std::nextafter(0.5, 1.0), 0.75, 0.99,
            1.0 - 0x1p-12, 1.0}) {
        const auto q = quantile(law.value(), p, policy());
        VSS_CHECK(q.hasValue());
        if (q) {
          VSS_CHECK(q.value() == (p <= 0.5 ? offset : offset + scale));
        }
      }
    }
  }
}

void c059NormalRawMomentAcceptance() {
  const auto law = normal(0.0, 1.0);
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  const std::array<std::pair<Index, Scalar>, 4> expected{
      {{0U, 1.0}, {1U, 0.0}, {2U, 1.0}, {4U, 3.0}}};
  for (const auto& [order, value] : expected) {
    const auto actual = rawMoment(law.value(), order, policy());
    VSS_CHECK(actual.hasValue());
    if (actual) {
      VSS_CHECK(std::abs(actual.value() - value) < 1.0e-12);
    }
  }
}

void c059RawMomentRegimesAcceptance() {
  const auto checkZerothMoment = [](const Distribution& law) {
    const auto zeroth = rawMoment(law, 0U, policy());
    VSS_CHECK(zeroth.hasValue() && zeroth.value() == 1.0);
  };
  const auto shiftedNormal = normal(2.0, 3.0);
  VSS_CHECK(shiftedNormal.hasValue());
  if (shiftedNormal) {
    checkZerothMoment(shiftedNormal.value());
    const auto secondMoment = rawMoment(shiftedNormal.value(), 2U, policy());
    VSS_CHECK(secondMoment.hasValue());
    if (secondMoment) {
      VSS_CHECK(std::abs(secondMoment.value() - 13.0) < 1.0e-12);
    }
  }

  const auto boundaryStudent = studentT(2.0, 0.0, 1.0);
  VSS_CHECK(boundaryStudent.hasValue());
  if (boundaryStudent) {
    checkZerothMoment(boundaryStudent.value());
    const auto secondMoment = rawMoment(boundaryStudent.value(), 2U, policy());
    VSS_CHECK(!secondMoment.hasValue());
    VSS_CHECK(secondMoment.status().code() == ErrorCode::InvalidDomain);
  }

  const auto wideLognormal = lognormal(0.0, 40.0);
  VSS_CHECK(wideLognormal.hasValue());
  if (wideLognormal) {
    checkZerothMoment(wideLognormal.value());
    const auto secondMoment = rawMoment(wideLognormal.value(), 2U, policy());
    VSS_CHECK(!secondMoment.hasValue());
    VSS_CHECK(secondMoment.status().code() == ErrorCode::NonFiniteResult);
  }
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.mixture.evaluate
void mixtureEvaluationGrid() {
  constexpr Scalar rootTwo = std::numbers::sqrt2;
  for (const Scalar scale : {0.25, 1.0, 4.0}) {
    const auto left = normal(-2.0 * scale, scale);
    const auto right = normal(2.0 * scale, scale);
    VSS_CHECK(left.hasValue() && right.hasValue());
    if (!left || !right) {
      continue;
    }
    const std::array<WeightedLaw, 3> terms{
        {{.law = left.value(), .weight = 1.0},
         {.law = right.value(), .weight = 3.0},
         {.law = left.value(), .weight = 0.0}}};
    const auto law = mixture(terms, policy());
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    for (const Scalar z : {-8.0, -2.0, 0.0, 2.0, 8.0}) {
      const auto actual = evaluate(law.value(), z * scale, policy());
      VSS_CHECK(actual.hasValue());
      if (!actual) {
        continue;
      }
      const auto density = [](Scalar x) {
        return std::exp(-0.5 * x * x) / std::sqrt(2.0 * std::numbers::pi);
      };
      const Scalar expectedDensity =
          (0.25 * density(z + 2.0) + 0.75 * density(z - 2.0)) / scale;
      const Scalar cdf = (0.125 * std::erfc(-(z + 2.0) / rootTwo)) +
                         (0.375 * std::erfc(-(z - 2.0) / rootTwo));
      const Scalar survival = (0.125 * std::erfc((z + 2.0) / rootTwo)) +
                              (0.375 * std::erfc((z - 2.0) / rootTwo));
      const auto close = [](Scalar observed, Scalar expected) {
        return std::abs(observed - expected) <= 2.0e-12 * expected;
      };
      VSS_CHECK(close(actual.value().density_or_mass, expectedDensity));
      VSS_CHECK(close(actual.value().cdf, cdf));
      VSS_CHECK(close(actual.value().survival, survival));
      VSS_CHECK(std::abs(actual.value().log_density_or_mass -
                         std::log(expectedDensity)) < 2.0e-12);
      VSS_CHECK(std::abs(actual.value().log_tails.log_cdf - std::log(cdf)) <
                2.0e-12);
      VSS_CHECK(std::abs(actual.value().log_tails.log_survival -
                         std::log(survival)) < 2.0e-12);
    }
  }
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.finite-convolution.evaluate
void convolutionEvaluationGrid() {
  for (const Scalar p : {0.25, 0.5, 0.75}) {
    for (const Scalar q : {0.25, 0.5, 0.75}) {
      const auto left = bernoulli(p);
      const auto right = bernoulli(q);
      VSS_CHECK(left.hasValue() && right.hasValue());
      if (!left || !right) {
        continue;
      }
      const std::array<Distribution, 2> terms{left.value(), right.value()};
      const auto law = finiteConvolution(terms, policy());
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      const std::array<Scalar, 3> masses{
          (1.0 - p) * (1.0 - q), (p * (1.0 - q)) + (q * (1.0 - p)), p * q};
      for (const Scalar x : {-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0}) {
        const auto actual = evaluate(law.value(), x, policy());
        VSS_CHECK(actual.hasValue());
        if (!actual) {
          continue;
        }
        Scalar mass = 0.0;
        if (x == 0.0) {
          mass = masses[0];
        } else if (x == 1.0) {
          mass = masses[1];
        } else if (x == 2.0) {
          mass = masses[2];
        }
        Scalar cdf = 0.0;
        if (x >= 2.0) {
          cdf = 1.0;
        } else if (x >= 1.0) {
          cdf = masses[0] + masses[1];
        } else if (x >= 0.0) {
          cdf = masses[0];
        }
        const auto logMatchesProbability = [](Scalar observed, Scalar value) {
          return value == 0.0
                     ? observed == -std::numeric_limits<Scalar>::infinity()
                     : std::abs(observed - std::log(value)) < 2.0e-14;
        };
        VSS_CHECK(actual.value().density_or_mass == mass);
        VSS_CHECK(actual.value().cdf == cdf);
        VSS_CHECK(actual.value().survival == 1.0 - cdf);
        VSS_CHECK(
            logMatchesProbability(actual.value().log_density_or_mass, mass));
        VSS_CHECK(logMatchesProbability(actual.value().log_tails.log_cdf, cdf));
        VSS_CHECK(logMatchesProbability(actual.value().log_tails.log_survival,
                                        1.0 - cdf));
      }
    }
  }
}

void convolutionRegimes() {
  const std::array<Distribution, 0> noTerms{};
  const auto empty = finiteConvolution(noTerms, policy());
  VSS_CHECK(empty.hasValue());
  if (empty) {
    VSS_CHECK(empty.value().measure() == Measure::atom_mass);
    for (const Scalar x : {-1.0, 0.0, 1.0}) {
      const auto value = evaluate(empty.value(), x, policy());
      VSS_CHECK(value.hasValue());
      if (value) {
        VSS_CHECK(value.value().density_or_mass == (x == 0.0 ? 1.0 : 0.0));
        VSS_CHECK(value.value().cdf == (x < 0.0 ? 0.0 : 1.0));
        VSS_CHECK(value.value().survival == (x < 0.0 ? 1.0 : 0.0));
        VSS_CHECK(value.value().on_support == (x == 0.0));
      }
    }
  }

  const auto point = normal(0.0, 1.0);
  VSS_CHECK(point.hasValue());
  if (point) {
    const std::vector<Distribution> atCap(32U, point.value());
    const std::vector<Distribution> overCap(33U, point.value());
    const Limits limits{128U, 8192U, 1000U};
    VSS_CHECK(finiteConvolution(atCap, policy(), limits).hasValue());
    const auto denied = finiteConvolution(overCap, policy(), limits);
    VSS_CHECK(!denied && denied.status().code() == ErrorCode::ResourceLimit);
  }

  const auto normalA = normal(1.0, 2.0);
  const auto normalB = normal(-2.0, 1.0);
  const std::array<Distribution, 2> normals{normalA.value(), normalB.value()};
  const auto normalSum = finiteConvolution(normals, policy());
  VSS_CHECK(normalSum.hasValue());
  if (normalSum) {
    VSS_CHECK(normalSum.value().family() == Family::normal);
    VSS_CHECK(
        std::abs(mean(normalSum.value(), policy(), {8U, 128U, 100U}).value() -
                 -1.0) < 1.0e-14);
    VSS_CHECK(
        std::abs(
            variance(normalSum.value(), policy(), {8U, 128U, 100U}).value() -
            5.0) < 1.0e-14);
  }

  const auto gaussian = normal(0.0, 1.0);
  const auto coin = bernoulli(0.5);
  VSS_CHECK(coin.hasValue());
  if (coin) {
    const std::array<Distribution, 2> coins{coin.value(), coin.value()};
    // Two products for the first atom table and four for the second.
    const auto withinBudget =
        finiteConvolution(coins, policy(), {32U, 1024U, 6U});
    const auto overBudget =
        finiteConvolution(coins, policy(), {32U, 1024U, 5U});
    VSS_CHECK(withinBudget.hasValue());
    VSS_CHECK(!overBudget &&
              overBudget.status().code() == ErrorCode::ResourceLimit);
  }
  const std::array<Distribution, 2> normalAndCoin{gaussian.value(),
                                                  coin.value()};
  const auto shiftedMixture = finiteConvolution(normalAndCoin, policy());
  VSS_CHECK(shiftedMixture.hasValue());
  if (shiftedMixture) {
    for (const Scalar x : {-2.0, 0.0, 0.5, 1.0, 3.0}) {
      const auto value = evaluate(shiftedMixture.value(), x, policy());
      VSS_CHECK(value.hasValue());
      if (value) {
        const Scalar scale = std::numbers::sqrt2;
        const Scalar cdf =
            0.25 * (std::erfc(-x / scale) + std::erfc((1.0 - x) / scale));
        const Scalar survival =
            0.25 * (std::erfc(x / scale) + std::erfc((x - 1.0) / scale));
        VSS_CHECK(std::abs(value.value().cdf - cdf) < 1.0e-12);
        VSS_CHECK(std::abs(value.value().survival - survival) < 1.0e-12);
      }
    }
    const auto atHalf = evaluate(shiftedMixture.value(), 0.5, policy());
    VSS_CHECK(atHalf.hasValue());
    if (atHalf) {
      const Scalar phi0 = 1.0 / std::sqrt(2.0 * std::numbers::pi);
      const Scalar phiHalf = phi0 * std::exp(-0.125);
      VSS_CHECK(std::abs(atHalf.value().density_or_mass -
                         0.5 * (phiHalf + phiHalf)) < 1.0e-12);
    }
    VSS_CHECK(
        std::abs(
            mean(shiftedMixture.value(), policy(), {8U, 128U, 100U}).value() -
            0.5) < 1.0e-12);
    VSS_CHECK(
        std::abs(variance(shiftedMixture.value(), policy(), {8U, 128U, 100U})
                     .value() -
                 1.25) < 1.0e-12);
  }

  const auto coinA = bernoulli(0.5);
  const auto coinB = bernoulli(0.25);
  const std::array<Distribution, 3> normalAndTwoCoins{
      gaussian.value(), coinA.value(), coinB.value()};
  const auto multiShift = finiteConvolution(normalAndTwoCoins, policy());
  VSS_CHECK(multiShift.hasValue());
  if (multiShift) {
    const auto atOne = evaluate(multiShift.value(), 1.0, policy());
    const auto atTwo = evaluate(multiShift.value(), 2.0, policy());
    const auto phi = [](Scalar x) {
      return std::exp(-0.5 * x * x) / std::sqrt(2.0 * std::numbers::pi);
    };
    VSS_CHECK(atOne.hasValue() && atTwo.hasValue());
    if (atOne && atTwo) {
      const Scalar expected =
          0.375 * phi(1.0) + 0.5 * phi(0.0) + 0.125 * phi(-1.0);
      VSS_CHECK(std::abs(atOne.value().density_or_mass - expected) < 1.0e-12);
      VSS_CHECK(std::abs(atTwo.value().density_or_mass -
                         (0.375 * phi(2.0) + 0.5 * phi(1.0) +
                          0.125 * phi(0.0))) < 1.0e-12);
      VSS_CHECK(
          std::abs(
              mean(multiShift.value(), policy(), {8U, 128U, 100U}).value() -
              0.75) < 1.0e-12);
      VSS_CHECK(
          std::abs(
              variance(multiShift.value(), policy(), {8U, 128U, 100U}).value() -
              1.4375) < 1.0e-12);
    }
  }

  const std::array<Distribution, 2> normalAndPoisson{gaussian.value(),
                                                     poisson(1.0).value()};
  const auto countMixture = finiteConvolution(normalAndPoisson, policy());
  VSS_CHECK(countMixture.hasValue());
  if (countMixture) {
    const auto atZero = evaluate(countMixture.value(), 0.0, policy());
    VSS_CHECK(atZero.hasValue());
    if (atZero) {
      long double mass = std::exp(-1.0L);
      long double density = 0.0L;
      long double cdf = 0.0L;
      long double survival = 0.0L;
      for (Index count = 0U; count <= 20U; ++count) {
        const long double coordinate = -static_cast<long double>(count);
        const long double normalDensity =
            std::exp(-coordinate * coordinate / 2.0L) /
            std::sqrt(2.0L * std::numbers::pi_v<long double>);
        const long double normalCdf =
            0.5L * std::erfc(-coordinate / std::numbers::sqrt2_v<long double>);
        density += mass * normalDensity;
        cdf += mass * normalCdf;
        survival += mass * (1.0L - normalCdf);
        mass /= static_cast<long double>(count + 1U);
      }
      VSS_CHECK(std::abs(atZero.value().density_or_mass - density) < 1.0e-12);
      VSS_CHECK(std::abs(atZero.value().cdf - cdf) < 1.0e-12);
      VSS_CHECK(std::abs(atZero.value().survival - survival) < 1.0e-12);
    }
    auto cappedPolicy = policy();
    cappedPolicy.iteration.max_evaluations = 1U;
    VSS_CHECK(
        evaluate(countMixture.value(), 0.0, cappedPolicy).status().code() ==
        ErrorCode::ResourceLimit);
  }

  const std::array<Distribution, 2> poissonAndGamma{gamma(0.5, 1.0).value(),
                                                    poisson(1.0).value()};
  const auto poleMixture = finiteConvolution(poissonAndGamma, policy());
  VSS_CHECK(poleMixture.hasValue());
  if (poleMixture) {
    const Scalar sqrtPi = std::sqrt(std::numbers::pi_v<Scalar>);
    const auto referenceAt = [sqrtPi](Scalar x) {
      Scalar mass = std::exp(-1.0);
      Scalar density = 0.0;
      Scalar cdf = 0.0;
      Scalar survival = 0.0;
      Scalar cumulativeCountMass = 0.0;
      const auto lastCount = static_cast<Index>(std::floor(x));
      for (Index count = 0U; count <= lastCount; ++count) {
        const Scalar residual = x - static_cast<Scalar>(count);
        if (residual == 0.0) {
          density = std::numeric_limits<Scalar>::infinity();
          survival += mass;
        } else {
          density +=
              mass * std::exp(-residual) / (sqrtPi * std::sqrt(residual));
          cdf += mass * std::erf(std::sqrt(residual));
          survival += mass * std::erfc(std::sqrt(residual));
        }
        cumulativeCountMass += mass;
        mass /= static_cast<Scalar>(count + 1U);
      }
      survival += std::max(0.0, 1.0 - cumulativeCountMass);
      return std::array<Scalar, 3>{density, cdf, survival};
    };
    for (const Scalar x : {0.0, 1.0, 2.0, 1.0 - 0x1p-16, 1.0 + 0x1p-16,
                           2.0 - 0x1p-16, 2.0 + 0x1p-16}) {
      const auto actual = evaluate(poleMixture.value(), x, policy());
      const auto expected = referenceAt(x);
      VSS_CHECK(actual.hasValue());
      if (actual) {
        if (std::isinf(expected[0])) {
          VSS_CHECK(actual.value().density_or_mass == expected[0]);
        } else {
          VSS_CHECK(std::abs(actual.value().density_or_mass - expected[0]) <=
                    2.0e-12 * expected[0]);
        }
        VSS_CHECK(std::abs(actual.value().cdf - expected[1]) < 2.0e-14);
        VSS_CHECK(std::abs(actual.value().survival - expected[2]) < 2.0e-14);
      }
    }
  }

  const std::array<Distribution, 2> commonScaleGammas{gamma(2.0, 2.0).value(),
                                                      chiSquare(4.0).value()};
  const auto gammaSum = finiteConvolution(commonScaleGammas, policy());
  VSS_CHECK(gammaSum.hasValue());
  if (gammaSum) {
    VSS_CHECK(gammaSum.value().family() == Family::gamma);
    const auto expected = gamma(4.0, 2.0);
    const auto actualAtFive = evaluate(gammaSum.value(), 5.0, policy());
    const auto expectedAtFive = evaluate(expected.value(), 5.0, policy());
    VSS_CHECK(actualAtFive.hasValue() && expectedAtFive.hasValue());
    if (actualAtFive && expectedAtFive) {
      VSS_CHECK(std::abs(actualAtFive.value().cdf -
                         expectedAtFive.value().cdf) < 1.0e-13);
      VSS_CHECK(std::abs(actualAtFive.value().density_or_mass -
                         expectedAtFive.value().density_or_mass) < 1.0e-13);
    }
  }

  for (const auto& [firstShape, secondShape] :
       {std::pair{0.25, 0.25}, std::pair{0.5, 0.5}, std::pair{0.75, 0.75},
        std::pair{0.25, 2.0}}) {
    const std::array<Distribution, 2> terms{gamma(firstShape, 1.0).value(),
                                            gamma(secondShape, 1.0).value()};
    const auto sum = finiteConvolution(terms, policy());
    VSS_CHECK(sum.hasValue());
    if (!sum) {
      continue;
    }
    const Scalar shape = firstShape + secondShape;
    const auto atZero = evaluate(sum.value(), 0.0, policy());
    VSS_CHECK(atZero.hasValue());
    if (atZero) {
      Scalar expectedEndpoint = 0.0;
      if (shape < 1.0) {
        expectedEndpoint = std::numeric_limits<Scalar>::infinity();
      } else if (shape == 1.0) {
        expectedEndpoint = 1.0;
      }
      VSS_CHECK(atZero.value().density_or_mass == expectedEndpoint);
    }
    const auto nearZero = evaluate(sum.value(), 1.0e-6, policy());
    const auto interior = evaluate(sum.value(), 2.0, policy());
    VSS_CHECK(nearZero.hasValue() && interior.hasValue());
    if (nearZero && interior) {
      const auto reference = gamma(shape, 1.0);
      VSS_CHECK(reference.hasValue());
      if (reference) {
        const auto expectedNearZero =
            evaluate(reference.value(), 1.0e-6, policy());
        const auto expectedInterior =
            evaluate(reference.value(), 2.0, policy());
        VSS_CHECK(expectedNearZero.hasValue() && expectedInterior.hasValue());
        if (expectedNearZero && expectedInterior) {
          VSS_CHECK(std::abs(nearZero.value().density_or_mass -
                             expectedNearZero.value().density_or_mass) <
                    1.0e-12);
          VSS_CHECK(std::abs(interior.value().cdf -
                             expectedInterior.value().cdf) < 1.0e-12);
        }
      }
    }
  }

  const auto betaGammaDensityReference = [](Scalar a, Scalar b, Scalar x) {
    if (x == 0.0) {
      const Scalar exponent = a + b - 1.0;
      if (exponent < 0.0) {
        return std::numeric_limits<Scalar>::infinity();
      }
      return exponent == 0.0 ? std::tgamma(a + 1.0) : 0.0;
    }
    if (x == 1.0 && a + b <= 1.0) {
      return std::numeric_limits<Scalar>::infinity();
    }
    constexpr Index midpointCount = 131072U;
    const long double normalizer =
        static_cast<long double>(a) / std::tgamma(static_cast<long double>(b));
    const auto integrate = [&](Scalar lower, Scalar upper, Index power,
                               bool zeroLower, bool collision) {
      if (!(upper > lower)) {
        return 0.0L;
      }
      long double total = 0.0L;
      const long double width = upper - lower;
      for (Index index = 0U; index <= midpointCount; ++index) {
        if (index == 0U && zeroLower) {
          continue;
        }
        const long double z = static_cast<long double>(index) / midpointCount;
        const long double q = lower + width * std::pow(z, power);
        const long double jacobian =
            width * power * std::pow(z, static_cast<long double>(power - 1U));
        const long double betaGap = x < 1.0 ? (1.0L - x) + q : q;
        const long double gammaCoordinate = x < 1.0 ? q : (x - 1.0L) + q;
        long double exponent = a - 1.0L;
        if (collision) {
          exponent = a + b - 2.0L;
        } else if (x < 1.0) {
          exponent = b - 1.0L;
        }
        const long double integrand =
            normalizer * (collision ? 1.0L : std::pow(betaGap, a - 1.0L)) *
            (collision ? std::pow(q, exponent)
                       : std::pow(gammaCoordinate, b - 1.0L)) *
            std::exp(-gammaCoordinate) * jacobian;
        long double weight = 4.0L;
        if (index == 0U || index == midpointCount) {
          weight = 1.0L;
        } else if (index % 2U == 0U) {
          weight = 2.0L;
        }
        total += weight * integrand;
      }
      return total / (3.0L * midpointCount);
    };
    long double density = 0.0L;
    if (x < 1.0) {
      const Scalar split = std::min(x, 1.0 - x);
      const auto power = static_cast<Index>(std::ceil(2.0 / b));
      density += integrate(0.0, split, power, true, false);
      for (Scalar lower = split; lower < x;) {
        const Scalar upper = std::min(x, 2.0 * lower);
        density += integrate(lower, upper, 1U, false, false);
        lower = upper;
      }
    } else if (x > 1.0) {
      const Scalar split = std::min(1.0, x - 1.0);
      const auto power = static_cast<Index>(std::ceil(2.0 / a));
      density += integrate(0.0, split, power, true, false);
      for (Scalar lower = split; lower < 1.0;) {
        const Scalar upper = std::min(1.0, 2.0 * lower);
        density += integrate(lower, upper, 1U, false, false);
        lower = upper;
      }
    } else {
      const Scalar alpha = a + b - 1.0;
      const auto power = static_cast<Index>(std::ceil(2.0 / alpha));
      density += integrate(0.0, 1.0, power, true, true);
    }
    return static_cast<Scalar>(density);
  };
  const auto betaGammaCollisionTailReference = [](Scalar a, Scalar b) {
    constexpr Index intervalCount = 16384U;
    const Index power =
        std::max<Index>(2U, static_cast<Index>(std::ceil(2.0 / a)));
    const Distribution gammaLaw = gamma(b, 1.0).value();
    std::array<long double, 2> total{};
    for (Index index = 0U; index <= intervalCount; ++index) {
      if (index == 0U) {
        continue;
      }
      const long double z = static_cast<long double>(index) / intervalCount;
      const long double coordinate = std::pow(z, power);
      const long double jacobian = power * std::pow(z, power - 1U);
      const long double density = a * std::pow(coordinate, a - 1.0L) * jacobian;
      const auto gammaTails =
          evaluate(gammaLaw, static_cast<Scalar>(coordinate), policy());
      long double weight = 4.0L;
      if (index == intervalCount) {
        weight = 1.0L;
      } else if (index % 2U == 0U) {
        weight = 2.0L;
      }
      total[0] += weight * density * gammaTails.value().cdf;
      total[1] += weight * density * gammaTails.value().survival;
    }
    return std::array<Scalar, 2>{
        static_cast<Scalar>(total[0] / (3.0L * intervalCount)),
        static_cast<Scalar>(total[1] / (3.0L * intervalCount))};
  };
  for (const auto& [betaShape, gammaShape] :
       {std::pair{0.25, 0.25}, std::pair{0.5, 0.5}, std::pair{0.75, 0.75},
        std::pair{0.25, 0.4}, std::pair{0.72, 0.81}}) {
    const std::array<Distribution, 2> terms{beta(1.0, betaShape).value(),
                                            gamma(gammaShape, 1.0).value()};
    const auto sum = finiteConvolution(terms, policy());
    VSS_CHECK(sum.hasValue());
    if (!sum) {
      continue;
    }
    auto compositePolicy = policy();
    compositePolicy.iteration.rel = 2.0e-11;
    compositePolicy.iteration.max_evaluations = 100000U;
    for (const Scalar x :
         {0.0, 0.5, 1.0 - 0x1p-8, 1.0 - 0x1p-16, 1.0 - 0x1p-24, 1.0,
          1.0 + 0x1p-24, 1.0 + 0x1p-16, 1.0 + 0x1p-8, 2.0, 10.0}) {
      const auto value = evaluate(sum.value(), x, compositePolicy);
      VSS_CHECK(value.hasValue());
      if (value) {
        const Scalar expected =
            betaGammaDensityReference(betaShape, gammaShape, x);
        if (std::isinf(expected)) {
          VSS_CHECK(value.value().density_or_mass == expected);
        } else {
          VSS_CHECK(std::abs(value.value().density_or_mass - expected) <=
                    5.0e-11 * std::max(1.0, expected));
        }
        VSS_CHECK(std::abs(value.value().cdf + value.value().survival - 1.0) <
                  2.0e-12);
        if (x == 1.0 && betaShape <= 0.5) {
          const auto expectedTails =
              betaGammaCollisionTailReference(betaShape, gammaShape);
          VSS_CHECK(std::abs(value.value().cdf - expectedTails[0]) < 5.0e-11);
          VSS_CHECK(std::abs(value.value().survival - expectedTails[1]) <
                    5.0e-11);
        }
      }
    }
  }
  const std::array<Distribution, 2> reversedBetaGammaTerms{
      gamma(0.72, 1.0).value(), beta(1.0, 0.81).value()};
  const auto reversedBetaGamma =
      finiteConvolution(reversedBetaGammaTerms, policy());
  const std::array<Distribution, 2> orderedBetaGammaTerms{
      beta(1.0, 0.81).value(), gamma(0.72, 1.0).value()};
  const auto orderedBetaGamma =
      finiteConvolution(orderedBetaGammaTerms, policy());
  VSS_CHECK(reversedBetaGamma.hasValue() && orderedBetaGamma.hasValue());
  if (reversedBetaGamma && orderedBetaGamma) {
    for (const Scalar x : {0.5, 1.0, 2.0}) {
      const auto reversed = evaluate(reversedBetaGamma.value(), x, policy());
      const auto ordered = evaluate(orderedBetaGamma.value(), x, policy());
      VSS_CHECK(reversed.hasValue() && ordered.hasValue());
      if (reversed && ordered) {
        VSS_CHECK(std::abs(reversed.value().density_or_mass -
                           ordered.value().density_or_mass) < 2.0e-12);
        VSS_CHECK(std::abs(reversed.value().cdf - ordered.value().cdf) <
                  2.0e-12);
        VSS_CHECK(std::abs(reversed.value().survival -
                           ordered.value().survival) < 2.0e-12);
      }
    }
  }

  const auto checkBetaGammaOriginDensity = [&](Scalar betaShape,
                                               Scalar gammaShape,
                                               Scalar expectedDensity) {
    const std::array<Distribution, 2> terms{beta(1.0, betaShape).value(),
                                            gamma(gammaShape, 1.0).value()};
    const auto sum = finiteConvolution(terms, policy());
    VSS_CHECK(sum.hasValue());
    if (sum) {
      const auto value = evaluate(sum.value(), 0.0, policy());
      VSS_CHECK(value.hasValue());
      if (value) {
        if (std::isinf(expectedDensity)) {
          VSS_CHECK(value.value().density_or_mass == expectedDensity);
        } else {
          VSS_CHECK(std::abs(value.value().density_or_mass - expectedDensity) <
                    5.0e-14 * std::max(1.0, expectedDensity));
        }
        VSS_CHECK(value.value().cdf == 0.0);
        VSS_CHECK(value.value().survival == 1.0);
      }
    }
  };
  checkBetaGammaOriginDensity(0.25, 0.25,
                              std::numeric_limits<Scalar>::infinity());
  checkBetaGammaOriginDensity(0.25, 0.75, std::tgamma(1.25));
  checkBetaGammaOriginDensity(0.75, 0.75, 0.0);

  const std::array<Distribution, 2> extremeBetaGammaTerms{
      beta(1.0, 0.72).value(), gamma(0.81, 1.0).value()};
  const auto extremeBetaGamma =
      finiteConvolution(extremeBetaGammaTerms, policy());
  VSS_CHECK(extremeBetaGamma.hasValue());
  if (extremeBetaGamma) {
    const auto extremeLowerTails =
        evaluate(extremeBetaGamma.value(), 1.0e-300, policy());
    VSS_CHECK(extremeLowerTails.hasValue());
    if (extremeLowerTails) {
      VSS_CHECK(extremeLowerTails.value().cdf == 0.0);
      VSS_CHECK(std::isfinite(extremeLowerTails.value().log_tails.log_cdf));
      VSS_CHECK(extremeLowerTails.value().log_tails.log_cdf < -700.0);
      VSS_CHECK(std::abs(extremeLowerTails.value().log_tails.log_survival) <
                1.0e-12);
    }
    const auto extremeTails =
        evaluate(extremeBetaGamma.value(), 1000.0, policy());
    VSS_CHECK(extremeTails.hasValue());
    if (extremeTails) {
      VSS_CHECK(extremeTails.value().survival == 0.0);
      VSS_CHECK(std::isfinite(extremeTails.value().log_density_or_mass));
      VSS_CHECK(extremeTails.value().log_density_or_mass < -700.0);
      VSS_CHECK(std::isfinite(extremeTails.value().log_tails.log_survival));
      VSS_CHECK(extremeTails.value().log_tails.log_survival < -700.0);
      VSS_CHECK(std::abs(extremeTails.value().log_tails.log_cdf) < 1.0e-12);
    }
    const auto farTails = evaluate(extremeBetaGamma.value(), 1.0e6, policy());
    VSS_CHECK(farTails.hasValue());
    if (farTails) {
      VSS_CHECK(farTails.value().survival == 0.0);
      VSS_CHECK(std::isfinite(farTails.value().log_tails.log_survival));
      VSS_CHECK(farTails.value().log_tails.log_survival < -1.0e6);
    }
    const auto representableLogTail =
        evaluate(extremeBetaGamma.value(), 1.0e300, policy());
    VSS_CHECK(representableLogTail.hasValue());
    if (representableLogTail) {
      VSS_CHECK(representableLogTail.value().survival == 0.0);
      VSS_CHECK(
          std::isfinite(representableLogTail.value().log_tails.log_survival));
      VSS_CHECK(representableLogTail.value().log_tails.log_survival < -1.0e299);
    }
  }

  const std::array<Distribution, 2> poissonTerms{poisson(1.25).value(),
                                                 poisson(2.75).value()};
  const auto poissonSum = finiteConvolution(poissonTerms, policy());
  VSS_CHECK(poissonSum.hasValue());
  if (poissonSum) {
    VSS_CHECK(poissonSum.value().family() == Family::poisson);
    const auto summedMass = evaluate(poissonSum.value(), 3.0, policy());
    const auto referenceMass = evaluate(poisson(4.0).value(), 3.0, policy());
    VSS_CHECK(summedMass.hasValue() && referenceMass.hasValue());
    if (summedMass && referenceMass) {
      VSS_CHECK(std::abs(summedMass.value().density_or_mass -
                         referenceMass.value().density_or_mass) < 1.0e-14);
    }
  }

  const std::array<Distribution, 2> binomialTerms{binomial(2U, 0.25).value(),
                                                  binomial(3U, 0.25).value()};
  const auto binomialSum = finiteConvolution(binomialTerms, policy());
  VSS_CHECK(binomialSum.hasValue());
  if (binomialSum) {
    VSS_CHECK(binomialSum.value().family() == Family::binomial);
    VSS_CHECK(std::abs(evaluate(binomialSum.value(), 2.0, policy())
                           .value()
                           .density_or_mass -
                       evaluate(binomial(5U, 0.25).value(), 2.0, policy())
                           .value()
                           .density_or_mass) < 1.0e-14);
  }

  const std::array<Distribution, 2> negativeBinomialTerms{
      negativeBinomial(1.25, 0.4).value(), negativeBinomial(2.75, 0.4).value()};
  const auto negativeBinomialSum =
      finiteConvolution(negativeBinomialTerms, policy());
  VSS_CHECK(negativeBinomialSum.hasValue());
  if (negativeBinomialSum) {
    VSS_CHECK(negativeBinomialSum.value().family() ==
              Family::negative_binomial);
    VSS_CHECK(
        std::abs(evaluate(negativeBinomialSum.value(), 3.0, policy())
                     .value()
                     .density_or_mass -
                 evaluate(negativeBinomial(4.0, 0.4).value(), 3.0, policy())
                     .value()
                     .density_or_mass) < 1.0e-14);
  }

  const auto uniformA = uniform(0.0, 1.0);
  const auto uniformB = uniform(0.0, 1.0);
  const std::array<Distribution, 2> uniforms{uniformA.value(),
                                             uniformB.value()};
  const auto triangular = finiteConvolution(uniforms, policy());
  VSS_CHECK(triangular.hasValue());
  if (triangular) {
    const auto atOne = evaluate(triangular.value(), 1.0, policy());
    VSS_CHECK(atOne.hasValue());
    if (atOne) {
      VSS_CHECK(std::abs(atOne.value().density_or_mass - 1.0) < 1.0e-14);
      VSS_CHECK(std::abs(atOne.value().cdf - 0.5) < 1.0e-14);
      VSS_CHECK(std::abs(atOne.value().survival - 0.5) < 1.0e-14);
    }
  }
}

void familyQuantileMomentAndReplayGrid() {
  const std::array<Distribution, 18> laws{
      normal(1.0, 2.0).value(),
      studentT(5.0, 0.0, 1.0).value(),
      laplace(0.5, 1.5).value(),
      logistic(-1.0, 0.75).value(),
      lognormal(0.0, 0.5).value(),
      gamma(2.0, 1.5).value(),
      beta(2.0, 3.0).value(),
      weibull(2.0, 1.5).value(),
      skewNormal(0.0, 1.0, 1.5).value(),
      uniform(-2.0, 3.0).value(),
      triangular(-1.0, 0.25, 2.0).value(),
      truncatedNormal(0.0, 1.0, -2.0, 3.0).value(),
      bernoulli(0.25).value(),
      binomial(10U, 0.4).value(),
      poisson(3.0).value(),
      negativeBinomial(3.0, 0.5).value(),
      chiSquare(4.0).value(),
      fisherF(5.0, 10.0).value()};
  for (const auto& law : laws) {
    const auto median = quantile(law, 0.5, policy());
    VSS_CHECK(median.hasValue());
    if (!median) {
      continue;
    }
    const auto atMedian = evaluate(law, median.value(), policy());
    VSS_CHECK(atMedian.hasValue());
    if (atMedian) {
      VSS_CHECK(atMedian.value().cdf >= 0.5);
      if (law.measure() == Measure::integer_mass) {
        const auto below = evaluate(law, median.value() - 1.0, policy());
        VSS_CHECK(below.hasValue());
        if (below) {
          VSS_CHECK(below.value().cdf < 0.5);
        }
      }
    }
    Rng first(0xA123456789ABCDEFULL);
    Rng second(0xA123456789ABCDEFULL);
    const auto draw1 = sample(law, first, policy());
    const auto draw2 = sample(law, second, policy());
    VSS_CHECK(draw1.hasValue() && draw2.hasValue());
    if (draw1 && draw2) {
      VSS_CHECK(std::isfinite(draw1.value()));
      VSS_CHECK(draw1.value() == draw2.value());
    }
    const auto firstMoment = rawMoment(law, 1U, policy());
    const auto secondMoment = rawMoment(law, 2U, policy());
    const auto lawMean = mean(law, policy(), {32U, 1024U, 10000U});
    const auto lawVariance = variance(law, policy(), {32U, 1024U, 10000U});
    VSS_CHECK(firstMoment.hasValue() && secondMoment.hasValue());
    VSS_CHECK(lawMean.hasValue() && lawVariance.hasValue());
    if (firstMoment && lawMean) {
      VSS_CHECK(std::abs(firstMoment.value() - lawMean.value()) < 1.0e-10);
    }
    if (firstMoment && secondMoment && lawVariance) {
      VSS_CHECK(std::abs(secondMoment.value() -
                         firstMoment.value() * firstMoment.value() -
                         lawVariance.value()) < 1.0e-8);
    }
  }
}

void c059QuantileRegimes() {
  const auto law = binomial(2U, 0.5);
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  const std::array<Scalar, 8> probabilities{0.0,
                                            std::nextafter(0.25, 0.0),
                                            0.25,
                                            std::nextafter(0.25, 1.0),
                                            std::nextafter(0.75, 0.0),
                                            0.75,
                                            std::nextafter(0.75, 1.0),
                                            1.0};
  const std::array<Scalar, 8> expected{0, 0, 0, 1, 1, 1, 2, 2};
  for (Index index = 0; index < probabilities.size(); ++index) {
    const auto value = quantile(law.value(), probabilities.at(index), policy());
    VSS_CHECK(value.hasValue());
    if (value) {
      if (value.value() != expected.at(index)) {
        std::cerr << "binomial quantile index=" << index
                  << " actual=" << value.value() << '\n';
      }
      VSS_CHECK(value.value() == expected.at(index));
    }
  }
  for (const Scalar endpoint : {0.0, 1.0}) {
    const auto atZero = quantile(binomial(2U, 0.0).value(), endpoint, policy());
    const auto atTwo = quantile(binomial(2U, 1.0).value(), endpoint, policy());
    VSS_CHECK(atZero.hasValue() && atTwo.hasValue());
    if (atZero && atTwo) {
      VSS_CHECK(atZero.value() == 0.0 && atTwo.value() == 2.0);
    }
  }
  const auto gaussian = normal(0.0, 1.0);
  VSS_CHECK(gaussian.hasValue());
  if (!gaussian) {
    return;
  }
  for (const Scalar probability : {0.0, 1.0e-12, 1.0 - 1.0e-12, 1.0}) {
    const auto value = quantile(gaussian.value(), probability, policy());
    VSS_CHECK(value.hasValue());
    if (!value) {
      continue;
    }
    if (probability == 0.0 || probability == 1.0) {
      VSS_CHECK(value.value() == (probability == 0.0 ? -infinity : infinity));
    } else {
      const auto tail =
          0.5 * std::erfc(std::abs(value.value()) / std::numbers::sqrt2);
      const auto target = std::min(probability, 1.0 - probability);
      VSS_CHECK(std::abs(std::log(tail) - std::log(target)) < 2.0e-9);
      const auto lower = std::abs(value.value()) - 1.0e-8;
      const auto upper = std::abs(value.value()) + 1.0e-8;
      VSS_CHECK(0.5 * std::erfc(lower / std::numbers::sqrt2) >= target);
      VSS_CHECK(0.5 * std::erfc(upper / std::numbers::sqrt2) <= target);
    }
  }
  auto limited = policy();
  limited.iteration.max_evaluations = 1U;
  const auto exhausted = quantile(gaussian.value(), 0.01, limited);
  VSS_CHECK(!exhausted.hasValue());
  VSS_CHECK(exhausted.status().code() == ErrorCode::NoConvergence);
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.S02.quantile-regimes
void quantilePolicyAndTailBoundaries() {
  const auto law = normal(0.0, 1.0);
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  constexpr Scalar infinity = std::numeric_limits<Scalar>::infinity();
  constexpr Scalar nan = std::numeric_limits<Scalar>::quiet_NaN();
  for (const Scalar invalid : {-0.01, 1.01, -infinity, infinity, nan}) {
    const auto result = quantile(law.value(), invalid, policy());
    VSS_CHECK(!result.hasValue());
    const auto expected = std::isfinite(invalid) ? ErrorCode::InvalidDomain
                                                 : ErrorCode::NonFiniteInput;
    VSS_CHECK(result.status().code() == expected);
  }
  auto invalidPolicy = policy();
  invalidPolicy.iteration.abs = 0.0;
  VSS_CHECK(quantile(law.value(), 0.5, invalidPolicy).status().code() ==
            ErrorCode::InvalidTolerance);
  auto noWork = policy();
  noWork.iteration.max_evaluations = 0U;
  VSS_CHECK(quantile(law.value(), 0.5, noWork).status().code() ==
            ErrorCode::InvalidDomain);
  for (const Scalar p : {0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12}) {
    const auto result = quantile(law.value(), p, policy());
    VSS_CHECK(result.hasValue());
    if (!result) {
      continue;
    }
    const Scalar tail =
        0.5 * std::erfc(std::abs(result.value()) / std::numbers::sqrt2);
    const Scalar target = std::min(p, 1.0 - p);
    VSS_CHECK(std::abs(std::log(tail) - std::log(target)) < 2.0e-9);
    const Scalar lower = std::abs(result.value()) - 1.0e-8;
    const Scalar upper = std::abs(result.value()) + 1.0e-8;
    if (lower >= 0.0) {
      VSS_CHECK(0.5 * std::erfc(lower / std::numbers::sqrt2) >= target);
      VSS_CHECK(0.5 * std::erfc(upper / std::numbers::sqrt2) <= target);
    }
  }
}

// Independent small-tail formulas at the representable point just inside
// each finite support boundary. Ordinary probabilities can round to zero or
// one here, so check the corresponding logarithms as well.
void c059AdjacentSupportTails() {
  constexpr Scalar inf = std::numeric_limits<Scalar>::infinity();
  constexpr Scalar tolerance = 2.0e-9;
  const auto arcsine = beta(0.5, 0.5);
  const auto flat = uniform(-1.0, 2.0);
  const auto triangle = triangular(-1.0, 0.0, 2.0);
  VSS_CHECK(arcsine && flat && triangle);
  if (!arcsine || !flat || !triangle) {
    return;
  }
  for (const bool lower : {true, false}) {
    const Scalar betaX = std::nextafter(lower ? 0.0 : 1.0, lower ? inf : -inf);
    const auto betaValue = evaluate(arcsine.value(), betaX, policy());
    VSS_CHECK(betaValue);
    if (betaValue) {
      const Scalar smallTail =
          2.0 / std::numbers::pi *
          std::asin(std::sqrt(lower ? betaX : 1.0 - betaX));
      const Scalar logTail = lower ? betaValue.value().log_tails.log_cdf
                                   : betaValue.value().log_tails.log_survival;
      const Scalar logDensity = -std::log(std::numbers::pi) -
                                (0.5 * (std::log(betaX) + std::log1p(-betaX)));
      VSS_CHECK(std::abs(logTail - std::log(smallTail)) < tolerance);
      VSS_CHECK(std::abs(betaValue.value().log_density_or_mass - logDensity) <
                tolerance);
    }

    const Scalar x = std::nextafter(lower ? -1.0 : 2.0, lower ? inf : -inf);
    const Scalar distance = lower ? x + 1.0 : 2.0 - x;
    for (const bool triangularLaw : {false, true}) {
      const auto value = evaluate(
          triangularLaw ? triangle.value() : flat.value(), x, policy());
      VSS_CHECK(value);
      if (!value) {
        continue;
      }
      const Scalar expectedTail =
          triangularLaw ? distance * distance / (lower ? 3.0 : 6.0)
                        : distance / 3.0;
      const Scalar expectedDensity =
          triangularLaw ? 2.0 * distance / (lower ? 3.0 : 6.0) : 1.0 / 3.0;
      const Scalar logTail = lower ? value.value().log_tails.log_cdf
                                   : value.value().log_tails.log_survival;
      VSS_CHECK(std::abs(logTail - std::log(expectedTail)) < tolerance);
      VSS_CHECK(std::abs(value.value().log_density_or_mass -
                         std::log(expectedDensity)) < tolerance);
    }
  }
}

// At the first positive binary64 value, ordinary probabilities can underflow.
// The leading small-x terms below have negligible relative remainder at this
// x and independently determine the logarithmic density and lower tail.
void c059PositiveSupportAdjacentTails() {
  constexpr Scalar tolerance = 2.0e-9;
  const Scalar x = std::nextafter(0.0, 1.0);
  const Scalar logX = std::log(x);
  struct Case final {
    Distribution law;
    Scalar logTail;
    Scalar logDensity;
  };
  const Scalar z = logX;
  const Scalar inverseSquare = 1.0 / (z * z);
  // Mills expansion at |z| > 700; the next term is below 1e-16.
  const Scalar logNormalTail =
      (-0.5 * z * z) - std::log(-z) - (0.5 * std::log(2.0 * std::numbers::pi)) +
      std::log1p(-inverseSquare + (3.0 * inverseSquare * inverseSquare));
  const std::array<Case, 5> cases{{
      {.law = gamma(2.0, 1.0).value(),
       .logTail = (2.0 * logX) - std::numbers::ln2,
       .logDensity = logX},
      {.law = chiSquare(2.0).value(),
       .logTail = logX - std::numbers::ln2,
       .logDensity = -std::numbers::ln2},
      {.law = fisherF(2.0, 4.0).value(), .logTail = logX, .logDensity = 0.0},
      {.law = weibull(2.0, 1.0).value(),
       .logTail = 2.0 * logX,
       .logDensity = std::numbers::ln2 + logX},
      {.law = lognormal(0.0, 1.0).value(),
       .logTail = logNormalTail,
       .logDensity =
           ((-0.5 * z * z) - logX) - (0.5 * std::log(2.0 * std::numbers::pi))},
  }};
  for (const auto& entry : cases) {
    const auto value = evaluate(entry.law, x, policy());
    VSS_CHECK(value);
    if (value) {
      if (!(std::abs(value.value().log_tails.log_cdf - entry.logTail) <
            tolerance)) {
        std::cerr << "family=" << static_cast<int>(entry.law.family())
                  << " logcdf=" << value.value().log_tails.log_cdf
                  << " expected=" << entry.logTail << '\n';
      }
      VSS_CHECK(std::abs(value.value().log_tails.log_cdf - entry.logTail) <
                tolerance);
      VSS_CHECK(std::abs(value.value().log_density_or_mass - entry.logDensity) <
                tolerance);
    }
  }
}

void c059DiscreteSupportAdjacentTails() {
  constexpr Scalar tolerance = 2.0e-9;
  constexpr Scalar inf = std::numeric_limits<Scalar>::infinity();
  struct Case final {
    Distribution law;
    Scalar upper;
    Scalar lowerMass;
    Scalar lastMass;
  };
  const std::array<Case, 4> cases{{
      {.law = bernoulli(0.25).value(),
       .upper = 1.0,
       .lowerMass = 0.75,
       .lastMass = 0.25},
      {.law = binomial(2U, 0.5).value(),
       .upper = 2.0,
       .lowerMass = 0.25,
       .lastMass = 0.25},
      {.law = poisson(1.0).value(),
       .upper = inf,
       .lowerMass = std::exp(-1.0),
       .lastMass = 0.0},
      {.law = negativeBinomial(1.0, 0.5).value(),
       .upper = inf,
       .lowerMass = 0.5,
       .lastMass = 0.0},
  }};
  for (const auto& entry : cases) {
    for (const bool lower : {true, false}) {
      if (!lower && !std::isfinite(entry.upper)) {
        continue;
      }
      const Scalar x =
          std::nextafter(lower ? 0.0 : entry.upper, lower ? inf : -inf);
      const auto value = evaluate(entry.law, x, policy());
      VSS_CHECK(value);
      if (!value) {
        continue;
      }
      const Scalar cdf = lower ? entry.lowerMass : 1.0 - entry.lastMass;
      const Scalar survival = lower ? 1.0 - entry.lowerMass : entry.lastMass;
      VSS_CHECK(!value.value().on_support);
      VSS_CHECK(value.value().density_or_mass == 0.0);
      VSS_CHECK(std::abs(value.value().log_tails.log_cdf - std::log(cdf)) <
                tolerance);
      VSS_CHECK(std::abs(value.value().log_tails.log_survival -
                         std::log(survival)) < tolerance);
    }
  }
}

void c059TruncatedAndUnboundedAdjacentTails() {
  constexpr Scalar tolerance = 2.0e-9;
  constexpr Scalar inf = std::numeric_limits<Scalar>::infinity();
  const auto truncated = truncatedNormal(0.0, 1.0, -1.0, 1.0);
  const auto student = studentT(3.0, 0.0, 1.0);
  const auto doubleExponential = laplace(0.0, 1.0);
  const auto sigmoid = logistic(0.0, 1.0);
  VSS_CHECK(truncated && student && doubleExponential && sigmoid);
  if (!truncated || !student || !doubleExponential || !sigmoid) {
    return;
  }
  for (const bool lower : {true, false}) {
    const Scalar endpoint = lower ? -1.0 : 1.0;
    const Scalar x = std::nextafter(endpoint, 0.0);
    const auto value = evaluate(truncated.value(), x, policy());
    VSS_CHECK(value);
    if (value) {
      // The density changes by less than one ulp over this interval.
      const Scalar logEndpointDensity =
          -0.5 - std::log(std::sqrt(2.0 * std::numbers::pi) *
                          std::erf(1.0 / std::numbers::sqrt2));
      const Scalar expectedTail =
          std::log(std::abs(x - endpoint)) + logEndpointDensity;
      const Scalar actualTail = lower ? value.value().log_tails.log_cdf
                                      : value.value().log_tails.log_survival;
      VSS_CHECK(std::abs(actualTail - expectedTail) < tolerance);
    }

    // At the nearest finite coordinate to infinity, t tails still have
    // representable logarithms even though squaring the coordinate overflows.
    const Scalar extreme = std::nextafter(lower ? -inf : inf, 0.0);
    const auto t = evaluate(student.value(), extreme, policy());
    VSS_CHECK(t);
    if (t) {
      const Scalar logAbs = std::log(std::abs(extreme));
      const Scalar expectedTail =
          std::log(2.0 * std::numbers::sqrt3 / std::numbers::pi) -
          (3.0 * logAbs);
      const Scalar expectedDensity =
          std::log(6.0 * std::numbers::sqrt3 / std::numbers::pi) -
          (4.0 * logAbs);
      const Scalar actualTail = lower ? t.value().log_tails.log_cdf
                                      : t.value().log_tails.log_survival;
      VSS_CHECK(std::abs(actualTail - expectedTail) < tolerance);
      VSS_CHECK(std::abs(t.value().log_density_or_mass - expectedDensity) <
                tolerance);
    }
    for (const auto* law : {&doubleExponential.value(), &sigmoid.value()}) {
      const auto tail = evaluate(*law, extreme, policy());
      VSS_CHECK(tail);
      if (tail) {
        const Scalar expected = -std::abs(extreme);
        const Scalar actual = lower ? tail.value().log_tails.log_cdf
                                    : tail.value().log_tails.log_survival;
        // The additive log(2) in the Laplace tail rounds away at this scale.
        VSS_CHECK(actual == expected);
      }
    }
  }
}

void c059ScaledExtremeTails() {
  constexpr Scalar tolerance = 2.0e-9;
  constexpr Scalar maximum = std::numeric_limits<Scalar>::max();
  const auto f = fisherF(2.0, 4.0);
  const auto scaled = studentT(3.0, -maximum, maximum);
  const auto standard = studentT(3.0, 0.0, 1.0);
  VSS_CHECK(f && scaled && standard);
  if (!f || !scaled || !standard) {
    return;
  }
  for (const Scalar x : {1.0e30, maximum}) {
    const auto value = evaluate(f.value(), x, policy());
    VSS_CHECK(value);
    if (value) {
      const Scalar logSurvival = -2.0 * std::log1p(x / 2.0);
      VSS_CHECK(std::abs(value.value().log_tails.log_survival - logSurvival) <
                tolerance);
    }
  }
  // The unscaled subtraction overflows, while the standardized coordinate
  // is exactly two.
  const auto actual = evaluate(scaled.value(), maximum, policy());
  const auto reference = evaluate(standard.value(), 2.0, policy());
  VSS_CHECK(actual && reference);
  if (actual && reference) {
    VSS_CHECK(std::abs(actual.value().log_tails.log_survival -
                       reference.value().log_tails.log_survival) < tolerance);
    VSS_CHECK(
        std::abs((actual.value().log_density_or_mass + std::log(maximum)) -
                 reference.value().log_density_or_mass) < tolerance);
  }
}

void c059SupportEndpointRegimes() {
  const auto infinity = std::numeric_limits<Scalar>::infinity();
  struct EndpointCase final {
    Distribution law;
    Scalar lower;
    Scalar upper;
    Scalar lowerDensity;
    Scalar upperDensity;
    bool discrete;
  };
  const auto atoms = [] {
    const std::array<Scalar, 2> locations{0.0, 2.0};
    const std::array<Scalar, 2> weights{1.0, 3.0};
    const auto locationView =
        ConstVectorView::create(locations, locations.size());
    const auto weightView = ConstVectorView::create(weights, weights.size());
    return empirical(locationView.value(), weightView.value(),
                     {.elements = 16U, .bytes = 1024U, .evaluations = 100U})
        .value();
  }();
  const auto flat = uniform(-1.0, 2.0).value();
  const std::array<WeightedLaw, 2> mixedTerms{{
      {.law = flat, .weight = 0.5},
      {.law = triangular(-1.0, 0.0, 2.0).value(), .weight = 0.5},
  }};
  const std::array<Distribution, 2> flatTerms{flat, flat};
  const auto coin = bernoulli(0.5).value();
  const std::array<Distribution, 2> coinTerms{coin, coin};
  const auto clipped = truncatedDistribution(normal(0.0, 1.0).value(),
                                             {.lower = -1.0,
                                              .upper = 2.0,
                                              .include_lower = true,
                                              .include_upper = true},
                                             policy());
  const auto clippedMass = 0.5 * (std::erf(2.0 / std::numbers::sqrt2) +
                                  std::erf(1.0 / std::numbers::sqrt2));
  const std::array<EndpointCase, 24> cases{{
      {normal(0.0, 1.0).value(), -infinity, infinity, 0.0, 0.0, false},
      {studentT(3.0, 0.0, 1.0).value(), -infinity, infinity, 0.0, 0.0, false},
      {laplace(0.0, 1.0).value(), -infinity, infinity, 0.0, 0.0, false},
      {logistic(0.0, 1.0).value(), -infinity, infinity, 0.0, 0.0, false},
      {skewNormal(0.0, 1.0, 1.0).value(), -infinity, infinity, 0.0, 0.0, false},
      {fisherF(2.0, 4.0).value(), 0.0, infinity, 1.0, 0.0, false},
      {gamma(2.0, 1.0).value(), 0.0, infinity, 0.0, 0.0, false},
      {chiSquare(2.0).value(), 0.0, infinity, 0.5, 0.0, false},
      {beta(0.5, 0.5).value(), 0.0, 1.0, infinity, infinity, false},
      {beta(1.0, 1.0).value(), 0.0, 1.0, 1.0, 1.0, false},
      {weibull(2.0, 1.0).value(), 0.0, infinity, 0.0, 0.0, false},
      {lognormal(0.0, 1.0).value(), 0.0, infinity, 0.0, 0.0, false},
      {uniform(-1.0, 2.0).value(), -1.0, 2.0, 1.0 / 3.0, 1.0 / 3.0, false},
      {triangular(-1.0, 0.0, 2.0).value(), -1.0, 2.0, 0.0, 0.0, false},
      {truncatedNormal(0.0, 1.0, -1.0, 1.0).value(), -1.0, 1.0,
       std::exp(-0.5) / (std::sqrt(2.0 * std::numbers::pi) *
                         std::erf(1.0 / std::numbers::sqrt2)),
       std::exp(-0.5) / (std::sqrt(2.0 * std::numbers::pi) *
                         std::erf(1.0 / std::numbers::sqrt2)),
       false},
      {bernoulli(0.25).value(), 0.0, 1.0, 0.75, 0.25, true},
      {binomial(2U, 0.5).value(), 0.0, 2.0, 0.25, 0.25, true},
      {poisson(1.0).value(), 0.0, infinity, std::exp(-1.0), 0.0, true},
      {negativeBinomial(1.0, 0.5).value(), 0.0, infinity, 0.5, 0.0, true},
      {.law = atoms,
       .lower = 0.0,
       .upper = 2.0,
       .lowerDensity = 0.25,
       .upperDensity = 0.75,
       .discrete = true},
      {.law = mixture(mixedTerms, policy()).value(),
       .lower = -1.0,
       .upper = 2.0,
       .lowerDensity = 1.0 / 6.0,
       .upperDensity = 1.0 / 6.0,
       .discrete = false},
      {.law = finiteConvolution(flatTerms, policy()).value(),
       .lower = -2.0,
       .upper = 4.0,
       .lowerDensity = 0.0,
       .upperDensity = 0.0,
       .discrete = false},
      {.law = finiteConvolution(coinTerms, policy()).value(),
       .lower = 0.0,
       .upper = 2.0,
       .lowerDensity = 0.25,
       .upperDensity = 0.25,
       .discrete = true},
      {.law = clipped.value(),
       .lower = -1.0,
       .upper = 2.0,
       .lowerDensity =
           std::exp(-0.5) / (std::sqrt(2.0 * std::numbers::pi) * clippedMass),
       .upperDensity =
           std::exp(-2.0) / (std::sqrt(2.0 * std::numbers::pi) * clippedMass),
       .discrete = false},
  }};
  for (const auto& entry : cases) {
    for (const bool lower : {true, false}) {
      const auto endpoint = lower ? entry.lower : entry.upper;
      const auto expectedDensity =
          lower ? entry.lowerDensity : entry.upperDensity;
      const auto at = evaluate(entry.law, endpoint, policy());
      VSS_CHECK(at.hasValue());
      if (!at) {
        continue;
      }
      if (std::isinf(expectedDensity)) {
        VSS_CHECK(at.value().density_or_mass == infinity);
        VSS_CHECK(at.value().log_density_or_mass == infinity);
      } else {
        if (!(std::abs(at.value().density_or_mass - expectedDensity) <
              1.0e-12)) {
          std::cerr << "density family=" << static_cast<int>(entry.law.family())
                    << " lower=" << lower
                    << " actual=" << at.value().density_or_mass
                    << " expected=" << expectedDensity << '\n';
        }
        VSS_CHECK(std::abs(at.value().density_or_mass - expectedDensity) <
                  1.0e-12);
      }
      if (!std::isfinite(endpoint)) {
        VSS_CHECK(at.value().cdf == (lower ? 0.0 : 1.0));
        VSS_CHECK(at.value().survival == (lower ? 1.0 : 0.0));
        const auto adjacent =
            evaluate(entry.law, std::nextafter(endpoint, 0.0), policy());
        VSS_CHECK(adjacent.hasValue());
        if (adjacent) {
          VSS_CHECK(adjacent.value().on_support);
          VSS_CHECK(adjacent.value().density_or_mass == 0.0);
          VSS_CHECK(adjacent.value().cdf == (lower ? 0.0 : 1.0));
          VSS_CHECK(adjacent.value().survival == (lower ? 1.0 : 0.0));
          if (entry.law.family() == Family::student_t) {
            const auto expected =
                std::log(2.0 * std::numbers::sqrt3 / std::numbers::pi) -
                (3.0 * std::log(std::numeric_limits<Scalar>::max()));
            const auto actual = lower ? adjacent.value().log_tails.log_cdf
                                      : adjacent.value().log_tails.log_survival;
            VSS_CHECK(std::abs(actual - expected) < 1.0e-10);
          }
          if (entry.law.family() == Family::fisher_f) {
            const auto expected =
                -2.0 * std::log1p(std::numeric_limits<Scalar>::max() / 2.0);
            VSS_CHECK(std::abs(adjacent.value().log_tails.log_survival -
                               expected) < 1.0e-10);
          }
        }
        continue;
      }
      if (!(lower && entry.discrete)) {
        VSS_CHECK(at.value().on_support);
      }
      if (!entry.discrete) {
        VSS_CHECK(at.value().cdf == (lower ? 0.0 : 1.0));
        VSS_CHECK(at.value().survival == (lower ? 1.0 : 0.0));
      }
      const auto outside =
          std::nextafter(endpoint, lower ? -infinity : infinity);
      const auto inside =
          std::nextafter(endpoint, lower ? infinity : -infinity);
      const auto out = evaluate(entry.law, outside, policy());
      const auto in = evaluate(entry.law, inside, policy());
      if (!out || !in) {
        std::cerr << "endpoint family=" << static_cast<int>(entry.law.family())
                  << " lower=" << lower
                  << " out=" << static_cast<int>(out.status().code())
                  << " in=" << static_cast<int>(in.status().code()) << '\n';
      }
      VSS_CHECK(out.hasValue() && in.hasValue());
      if (out && in) {
        if (out.value().density_or_mass != 0.0) {
          std::cerr << "outside family=" << static_cast<int>(entry.law.family())
                    << " lower=" << lower
                    << " density=" << out.value().density_or_mass << '\n';
        }
        VSS_CHECK(out.value().density_or_mass == 0.0);
        VSS_CHECK(out.value().cdf == (lower ? 0.0 : 1.0));
        if (entry.discrete) {
          VSS_CHECK(in.value().density_or_mass == 0.0);
          VSS_CHECK(!in.value().on_support);
        } else {
          VSS_CHECK(in.value().on_support);
        }
      }
    }
  }
  // At a one-sided endpoint the short interval has mass f(endpoint)*dx
  // to floating-point accuracy. Check both tails independently.
  const auto truncated = truncatedNormal(0.0, 1.0, -1.0, 1.0).value();
  const Scalar logEndpointDensity =
      -0.5 - std::log(std::sqrt(2.0 * std::numbers::pi) *
                      std::erf(1.0 / std::numbers::sqrt2));
  for (const bool lower : {true, false}) {
    const Scalar endpoint = lower ? -1.0 : 1.0;
    const Scalar x = std::nextafter(endpoint, 0.0);
    const auto value = evaluate(truncated, x, policy());
    VSS_CHECK(value.hasValue());
    if (value) {
      const Scalar logSmall =
          std::log(std::abs(x - endpoint)) + logEndpointDensity;
      const Scalar actualSmall = lower ? value.value().log_tails.log_cdf
                                       : value.value().log_tails.log_survival;
      const Scalar actualLarge = lower ? value.value().log_tails.log_survival
                                       : value.value().log_tails.log_cdf;
      VSS_CHECK(std::abs(actualSmall - logSmall) < 2.0e-9);
      VSS_CHECK(std::abs(actualLarge - std::log1p(-std::exp(logSmall))) <
                1.0e-30);
    }
  }
  const Scalar smallest = std::nextafter(0.0, infinity);
  const auto gammaTail = evaluate(gamma(2.0, 1.0).value(), smallest, policy());
  const auto weibullTail =
      evaluate(weibull(2.0, 1.0).value(), smallest, policy());
  VSS_CHECK(gammaTail.hasValue() && weibullTail.hasValue());
  if (gammaTail && weibullTail) {
    VSS_CHECK(gammaTail.value().cdf == 0.0 && weibullTail.value().cdf == 0.0);
    VSS_CHECK(std::abs(gammaTail.value().log_tails.log_cdf -
                       ((2.0 * std::log(smallest)) - std::numbers::ln2)) <
              2.0e-9);
    VSS_CHECK(std::abs(weibullTail.value().log_tails.log_cdf -
                       (2.0 * std::log(smallest))) < 2.0e-9);
  }
  const auto arcsine = beta(0.5, 0.5).value();
  for (const bool lower : {true, false}) {
    const Scalar x = lower ? smallest : std::nextafter(1.0, 0.0);
    const Scalar distance = lower ? x : 1.0 - x;
    const Scalar expected =
        std::log((2.0 / std::numbers::pi) * std::asin(std::sqrt(distance)));
    const auto value = evaluate(arcsine, x, policy());
    VSS_CHECK(value.hasValue());
    if (value) {
      const Scalar actual = lower ? value.value().log_tails.log_cdf
                                  : value.value().log_tails.log_survival;
      VSS_CHECK(std::abs(actual - expected) < 2.0e-9);
    }
  }
  // The inward neighbours of infinite endpoints are finite coordinates.
  // Their ordinary tails underflow, and the skew-normal and Poisson log
  // tails at this magnitude are themselves outside the scalar range.
  const Scalar largest = std::numeric_limits<Scalar>::max();
  const auto skew = skewNormal(0.0, 1.0, 1.0).value();
  for (const Scalar x : {-largest, largest}) {
    const auto value = evaluate(skew, x, policy());
    VSS_CHECK(value.hasValue());
    if (value) {
      VSS_CHECK(value.value().on_support);
      VSS_CHECK(value.value().density_or_mass == 0.0);
      VSS_CHECK(value.value().cdf == (x < 0.0 ? 0.0 : 1.0));
      VSS_CHECK(value.value().survival == (x < 0.0 ? 1.0 : 0.0));
      VSS_CHECK((x < 0.0 ? value.value().log_tails.log_cdf
                         : value.value().log_tails.log_survival) == -infinity);
    }
  }
  const auto counts = evaluate(poisson(1.0).value(), largest, policy());
  VSS_CHECK(counts.hasValue());
  if (counts) {
    VSS_CHECK(counts.value().on_support);
    VSS_CHECK(counts.value().density_or_mass == 0.0);
    VSS_CHECK(counts.value().cdf == 1.0 && counts.value().survival == 0.0);
    VSS_CHECK(counts.value().log_tails.log_survival == -infinity);
  }
  const auto gaussian = normal(0.0, 1.0).value();
  const auto tail = evaluate(gaussian, 40.0, policy());
  VSS_CHECK(tail.hasValue());
  if (tail) {
    VSS_CHECK(tail.value().survival == 0.0);
    VSS_CHECK(std::abs(tail.value().log_tails.log_survival +
                       804.6084420137539) < 2.0e-9);
  }
}

} // namespace

namespace {
// Integer beta shapes permit an independent finite binomial-tail oracle.
Scalar fisherReferenceCdf(Scalar x, unsigned d1, unsigned d2) {
  if (x <= 0.0) {
    return 0.0;
  }
  const long double z = (static_cast<long double>(d1) * x) /
                        (static_cast<long double>(d1) * x + d2);
  const unsigned a = d1 / 2U;
  const unsigned b = d2 / 2U;
  const unsigned n = a + b - 1U;
  long double coefficient = 1.0L;
  long double sum = 0.0L;
  for (unsigned k = 0; k <= n; ++k) {
    if (k >= a) {
      sum += coefficient * std::pow(z, k) * std::pow(1.0L - z, n - k);
    }
    if (k < n) {
      coefficient *= static_cast<long double>(n - k) / (k + 1U);
    }
  }
  return static_cast<Scalar>(sum);
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.finite-convolution.quantile
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.finite-convolution.mean
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.finite-convolution.variance
void convolutionMomentGrid() {
  constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 100U};
  for (const Scalar p : {0.25, 0.5, 0.75}) {
    const auto left = bernoulli(p);
    const auto right = bernoulli(0.5);
    VSS_CHECK(left.hasValue() && right.hasValue());
    if (!left || !right) {
      continue;
    }
    const std::array<Distribution, 2> terms{left.value(), right.value()};
    const auto law = finiteConvolution(terms, policy());
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    const auto center = mean(law.value(), policy(), limits);
    const auto spread = variance(law.value(), policy(), limits);
    VSS_CHECK(center.hasValue() && spread.hasValue());
    if (center && spread) {
      VSS_CHECK(std::abs(center.value() - (p + 0.5)) < 1.0e-12);
      VSS_CHECK(std::abs(spread.value() - (p * (1.0 - p) + 0.25)) < 1.0e-12);
    }
  }
}

void convolutionQuantileGrid() {
  for (const Scalar probability : {0.25, 0.5, 0.75}) {
    const auto left = bernoulli(probability);
    const auto right = bernoulli(0.5);
    VSS_CHECK(left.hasValue() && right.hasValue());
    if (!left || !right) {
      continue;
    }
    const std::array<Distribution, 2> terms{left.value(), right.value()};
    const auto law = finiteConvolution(terms, policy());
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    const Scalar first = (1.0 - probability) * 0.5;
    const Scalar second = first + 0.5;
    for (const Scalar p :
         {0.0, 0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12, 1.0}) {
      const auto q = quantile(law.value(), p, policy());
      VSS_CHECK(q.hasValue());
      if (q) {
        Scalar expected = 0.0;
        if (p > second) {
          expected = 2.0;
        } else if (p > first) {
          expected = 1.0;
        }
        VSS_CHECK(q.value() == expected);
      }
    }
  }
}

void fisherGrid() {
  constexpr Limits limits{16U, 1024U, 100U};
  const std::array<std::pair<unsigned, unsigned>, 4> degrees{
      {{2, 2}, {2, 4}, {4, 2}, {8, 16}}};
  for (const auto& [d1, d2] : degrees) {
    const auto law = fisherF(d1, d2);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    for (const Scalar x : {0.0, 0.01, 0.25, 1.0, 2.0, 10.0, 100.0}) {
      const auto e = evaluate(law.value(), x, policy());
      VSS_CHECK(e.hasValue());
      if (!e) {
        continue;
      }
      const Scalar cdf = fisherReferenceCdf(x, d1, d2);
      VSS_CHECK(std::abs(e.value().cdf - cdf) <= 3.0e-12);
      VSS_CHECK(std::abs(e.value().survival - (1.0 - cdf)) <= 3.0e-12);
      if (x > 0.0) {
        const Scalar a = d1 / 2.0;
        const Scalar b = d2 / 2.0;
        const Scalar logDensity =
            a * std::log(static_cast<Scalar>(d1) / d2) +
            (a - 1.0) * std::log(x) - (a + b) * std::log1p(d1 * x / d2) -
            (std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b));
        VSS_CHECK(std::abs(e.value().log_density_or_mass - logDensity) <=
                  2.0e-10);
        VSS_CHECK(std::abs(cdf + fisherReferenceCdf(1.0 / x, d2, d1) - 1.0) <=
                  3.0e-12);
      }
    }
    const auto m = mean(law.value(), policy(), limits);
    const auto v = variance(law.value(), policy(), limits);
    if (d2 <= 2U) {
      VSS_CHECK(m.status().code() == ErrorCode::InvalidDomain);
    } else {
      VSS_CHECK(m.hasValue());
      if (m) {
        VSS_CHECK(std::abs(m.value() - static_cast<Scalar>(d2) / (d2 - 2U)) <=
                  1.0e-12);
      }
    }
    if (d2 <= 4U) {
      VSS_CHECK(v.status().code() == ErrorCode::InvalidDomain);
    } else {
      VSS_CHECK(v.hasValue());
      const Scalar expected = 2.0 * d2 * d2 * (d1 + d2 - 2.0) /
                              (d1 * (d2 - 2.0) * (d2 - 2.0) * (d2 - 4.0));
      if (v) {
        VSS_CHECK(std::abs(v.value() - expected) <= 1.0e-12);
      }
    }
    constexpr Index draws = 4096U;
    const Scalar delta = std::sqrt(std::log(2.0 * 65536.0 / 0.001) /
                                   (2.0 * static_cast<Scalar>(draws))) +
                         1.0e-8;
    const auto seed = std::uint64_t{0x4649534845524600ULL} +
                      static_cast<std::uint64_t>(d1) * 32U + d2;
    Rng rng(seed);
    Rng replay(seed);
    Rng expectedState(seed);
    std::array<Index, 16> bins{};
    for (Index i = 0U; i < draws; ++i) {
      const auto a = sample(law.value(), rng, policy());
      const auto b = sample(law.value(), replay, policy());
      VSS_CHECK(a.hasValue() && b.hasValue());
      if (a && b) {
        VSS_CHECK(a.value() == b.value() && a.value() >= 0.0);
        const auto bin = std::min<Index>(
            15U,
            static_cast<Index>(16.0 * fisherReferenceCdf(a.value(), d1, d2)));
        ++bins.at(bin);
      }
      static_cast<void>(expectedState.next());
    }
    Index cumulative = 0U;
    for (Index i = 0U; i < bins.size(); ++i) {
      cumulative += bins.at(i);
      VSS_CHECK(std::abs(static_cast<Scalar>(cumulative) / draws -
                         static_cast<Scalar>(i + 1U) / 16.0) <= delta);
    }
    const auto next = expectedState.next();
    VSS_CHECK(rng.next() == next && replay.next() == next);
    for (const Scalar p :
         {0.000244140625, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999755859375}) {
      const auto q = quantile(law.value(), p, policy());
      VSS_CHECK(q.hasValue());
      if (q) {
        VSS_CHECK(std::abs(fisherReferenceCdf(q.value(), d1, d2) - p) <=
                  2.0e-10);
      }
    }
  }
  VSS_CHECK(fisherF(0.0, 2.0).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(fisherF(2.0, 0.0).status().code() == ErrorCode::InvalidDomain);
}
} // namespace

namespace {
// Negative-binomial CDF from the independent mass recurrence.
long double negativeBinomialCdfReference(Scalar shape, Scalar p, Index k) {
  if (p == 1.0) {
    return 1.0L;
  }
  long double term = std::pow(static_cast<long double>(p), shape);
  long double total = term;
  for (Index i = 0U; i < k; ++i) {
    term *= (static_cast<long double>(i) + shape) /
            static_cast<long double>(i + 1U) * (1.0L - p);
    total += term;
  }
  return total;
}

void discreteQuantileBoundaries() {
  constexpr std::array<Scalar, 9> targets{
      0.0, 0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12, 1.0};
  for (const Scalar shape : {0.5, 1.0, 2.0, 8.0}) {
    for (const Scalar p : {0.1, 0.25, 0.5, 1.0}) {
      const auto law = negativeBinomial(shape, p);
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      for (const Scalar target : targets) {
        const auto result = quantile(law.value(), target, policy());
        VSS_CHECK(result.hasValue());
        if (!result) {
          continue;
        }
        if (target == 0.0 || p == 1.0) {
          VSS_CHECK(result.value() == 0.0);
        } else if (target == 1.0) {
          VSS_CHECK(result.value() == std::numeric_limits<Scalar>::infinity());
        } else {
          Index expected = 0U;
          while (expected < 4096U &&
                 negativeBinomialCdfReference(shape, p, expected) < target) {
            ++expected;
          }
          VSS_CHECK(expected < 4096U);
          VSS_CHECK(result.value() == static_cast<Scalar>(expected));
        }
      }
    }
  }

  for (const auto& degrees : std::array<std::pair<unsigned, unsigned>, 4>{
           {{2U, 2U}, {2U, 4U}, {4U, 2U}, {8U, 16U}}}) {
    const auto [d1, d2] = degrees;
    const auto law = fisherF(d1, d2);
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    for (const Scalar target : targets) {
      const auto result = quantile(law.value(), target, policy());
      VSS_CHECK(result.hasValue());
      if (!result) {
        continue;
      }
      if (target == 0.0) {
        VSS_CHECK(result.value() == 0.0);
      } else if (target == 1.0) {
        VSS_CHECK(result.value() == std::numeric_limits<Scalar>::infinity());
      } else {
        const Scalar cdf = fisherReferenceCdf(result.value(), d1, d2);
        VSS_CHECK(std::abs(cdf - target) <= 2.0e-10);
      }
    }
  }
}
} // namespace

namespace {
void normalAndStudentMomentGrid() {
  constexpr Limits limits{
      .elements = 16U, .bytes = 1024U, .evaluations = 1000U};
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  for (const Scalar location : {-2.0, 0.0, 3.0}) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      const auto gaussian = normal(location, scale);
      VSS_CHECK(gaussian);
      if (gaussian) {
        const auto m = mean(gaussian.value(), policy(), limits);
        const auto v = variance(gaussian.value(), policy(), limits);
        VSS_CHECK(m && v);
        if (m && v) {
          VSS_CHECK(m.value() == location);
          VSS_CHECK(std::abs(v.value() - (scale * scale)) <= 1.0e-13);
        }
      }
      for (const Scalar degrees :
           {std::nextafter(1.0, 0.0), 1.0, std::nextafter(1.0, infinity),
            std::nextafter(2.0, 0.0), 2.0, std::nextafter(2.0, infinity), 3.0,
            4.0, 30.0}) {
        const auto law = studentT(degrees, location, scale);
        VSS_CHECK(law);
        if (!law) {
          continue;
        }
        const auto m = mean(law.value(), policy(), limits);
        const auto v = variance(law.value(), policy(), limits);
        if (degrees <= 1.0) {
          VSS_CHECK(!m && m.status().code() == ErrorCode::InvalidDomain);
        } else {
          VSS_CHECK(m && m.value() == location);
        }
        if (degrees <= 2.0) {
          VSS_CHECK(!v && v.status().code() == ErrorCode::InvalidDomain);
        } else {
          const long double expected = static_cast<long double>(scale) * scale *
                                       degrees / (degrees - 2.0L);
          VSS_CHECK(v && std::abs((v.value() / expected) - 1.0L) < 1.0e-12L);
        }
      }
    }
  }
}

void scalarMomentAnchors() {
  constexpr Limits limits{16U, 1024U, 1000U};
  const auto infinity = std::numeric_limits<Scalar>::infinity();
  struct Fixture {
    Result<Distribution> law;
    Scalar center{};
    Scalar variance{};
  };
  const std::array<Fixture, 10> fixtures{{
      {skewNormal(0.0, 1.0, 1.0), 1.0 / std::sqrt(std::numbers::pi),
       1.0 - 1.0 / std::numbers::pi},
      {skewNormal(0.0, 1.0, -1.0), -1.0 / std::sqrt(std::numbers::pi),
       1.0 - 1.0 / std::numbers::pi},
      {uniform(0.0, 2.0), 1.0, 1.0 / 3.0},
      {triangular(0.0, 1.0, 2.0), 1.0, 1.0 / 6.0},
      {truncatedNormal(0.0, 1.0, 0.0, infinity),
       std::sqrt(2.0 / std::numbers::pi), 1.0 - 2.0 / std::numbers::pi},
      {bernoulli(0.25), 0.25, 3.0 / 16.0},
      {binomial(4U, 0.25), 1.0, 0.75},
      {poisson(2.0), 2.0, 2.0},
      {negativeBinomial(2.0, 0.5), 2.0, 4.0},
      {chiSquare(4.0), 4.0, 8.0},
  }};
  const auto check = [&](const Fixture& fixture) {
    VSS_CHECK(fixture.law.hasValue());
    if (!fixture.law) {
      return;
    }
    const auto m = mean(fixture.law.value(), policy(), limits);
    const auto v = variance(fixture.law.value(), policy(), limits);
    VSS_CHECK(m.hasValue() && v.hasValue());
    if (m && v) {
      VSS_CHECK(std::abs(m.value() - fixture.center) <= 2.0e-9);
      VSS_CHECK(std::abs(v.value() - fixture.variance) <= 2.0e-9);
    }
  };
  for (const auto& fixture : fixtures) {
    check(fixture);
  }
  check({fisherF(4.0, 6.0), 1.5, 4.5});
  for (const Scalar d1 : {2.0, 4.0, 8.0}) {
    for (const Scalar d2 : {1.0, 2.0, 4.0, 6.0, 16.0}) {
      const auto law = fisherF(d1, d2);
      VSS_CHECK(law.hasValue());
      if (!law) {
        continue;
      }
      const auto m = mean(law.value(), policy(), limits);
      const auto v = variance(law.value(), policy(), limits);
      if (d2 <= 2.0) {
        VSS_CHECK(!m && m.status().code() == ErrorCode::InvalidDomain);
      } else {
        const Scalar expected = d2 / (d2 - 2.0);
        VSS_CHECK(m && std::abs(m.value() - expected) <= 1e-12 * expected);
      }
      if (d2 <= 4.0) {
        VSS_CHECK(!v && v.status().code() == ErrorCode::InvalidDomain);
      } else {
        const Scalar expected = 2.0 * d2 * d2 * (d1 + d2 - 2.0) /
                                (d1 * (d2 - 2.0) * (d2 - 2.0) * (d2 - 4.0));
        VSS_CHECK(v && std::abs(v.value() - expected) <= 1e-12 * expected);
      }
    }
  }
  const auto fisherBoundary = fisherF(2.0, 4.0);
  VSS_CHECK(fisherBoundary.hasValue());
  if (fisherBoundary) {
    const auto m = mean(fisherBoundary.value(), policy(), limits);
    VSS_CHECK(m.hasValue() && m.value() == 2.0);
    VSS_CHECK(
        variance(fisherBoundary.value(), policy(), limits).status().code() ==
        ErrorCode::InvalidDomain);
  }
  const auto undefined = studentT(1.0, 0.0, 1.0);
  VSS_CHECK(undefined.hasValue());
  if (undefined) {
    VSS_CHECK(mean(undefined.value(), policy(), limits).status().code() ==
              ErrorCode::InvalidDomain);
  }
  const auto boundary = studentT(2.0, 3.0, 1.0);
  VSS_CHECK(boundary.hasValue());
  if (boundary) {
    const auto m = mean(boundary.value(), policy(), limits);
    VSS_CHECK(m.hasValue() && m.value() == 3.0);
    VSS_CHECK(variance(boundary.value(), policy(), limits).status().code() ==
              ErrorCode::InvalidDomain);
  }
  const auto huge = normal(1.0e150, 1.0);
  VSS_CHECK(huge.hasValue());
  if (huge) {
    const auto m = mean(huge.value(), policy(), limits);
    const auto v = variance(huge.value(), policy(), limits);
    VSS_CHECK(m.hasValue() && m.value() == 1.0e150);
    VSS_CHECK(v.hasValue() && v.value() == 1.0);
  }
  const auto overflow = lognormal(0.0, 40.0);
  VSS_CHECK(overflow.hasValue());
  if (overflow) {
    VSS_CHECK(variance(overflow.value(), policy(), limits).status().code() ==
              ErrorCode::NonFiniteResult);
  }
}
} // namespace

int main() {
  normalAndStudentMomentGrid();
  scalarMomentAnchors();
  discreteQuantileBoundaries();
  fisherGrid();
  try {
    positiveNormalTruncationMass();
    discreteLogTailEndpoints();
    boundedLogTails();
    normalEndpointLogTails();
    triangularSubnormalLogTails();
    narrowTruncatedVariance();
    independentSumMomentBoundaries();
    factoriesAcceptNominalFamilies();
    varianceRejectsInvalidPolicyAndExhaustedWork();
    factoriesRejectInvalidParameters();
    compositeConstructionBoundaries();
    evaluateNominalLawAnchors();
    acceptedFactoryFixturesAndEndpoints();
    quantilesMomentsSamplingAndComposites();
    compositeInputLimitsPreflight();
    c059DiscreteCompositeAcceptance();
    c059DiscreteFactoryAcceptance();
    c059DiscreteFactoryEndpointsAndPoissonGrid();
    poissonLogProbabilityGrid();
    empiricalCenteredVariance();
    mixtureCenteredMoments();
    c059NormalRawMomentAcceptance();
    empiricalQuantileGrid();
    c059RawMomentRegimesAcceptance();
    c059QuantileRegimes();
    quantilePolicyAndTailBoundaries();
    c059SupportEndpointRegimes();
    c059AdjacentSupportTails();
    c059PositiveSupportAdjacentTails();
    c059DiscreteSupportAdjacentTails();
    c059TruncatedAndUnboundedAdjacentTails();
    c059ScaledExtremeTails();
    mixtureEvaluationGrid();
    convolutionEvaluationGrid();
    convolutionRegimes();
    convolutionMomentGrid();
    convolutionQuantileGrid();
    familyQuantileMomentAndReplayGrid();
  } catch (const std::exception& error) {
    std::cerr << "Unexpected exception in distribution tests: " << error.what()
              << '\n';
    return EXIT_FAILURE;
  } catch (...) {
    std::cerr << "Unexpected non-standard exception in distribution tests\n";
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.normal.factory
// VSS-MATH-TRACEABILITY: C059 CASE-C059.normal.factory.invalid
// VSS-MATH-TRACEABILITY: C059 CASE-C059.bernoulli.factory
// VSS-MATH-TRACEABILITY: C059 CASE-C059.bernoulli.factory.invalid
// VSS-MATH-TRACEABILITY: C059 CASE-C059.chi-square.factory
// VSS-MATH-TRACEABILITY: C059 CASE-C059.chi-square.factory.invalid
// VSS-MATH-TRACEABILITY: C059 CASE-C059.bernoulli.factory.endpoint
// VSS-MATH-TRACEABILITY: C059 CASE-C059.beta.factory
// VSS-MATH-TRACEABILITY: C059 CASE-C059.beta.factory.invalid
// VSS-MATH-TRACEABILITY: C059 CASE-C059.binomial.factory
// VSS-MATH-TRACEABILITY: C059 CASE-C059.binomial.factory.endpoint
// VSS-MATH-TRACEABILITY: C059 CASE-C059.binomial.factory.invalid
// VSS-MATH-TRACEABILITY: C059 CASE-C059.empirical.factory
// VSS-MATH-TRACEABILITY: C059 CASE-C059.empirical.factory.invalid
// VSS-MATH-TRACEABILITY: C059 CASE-C059.empirical.owning-copy
// VSS-MATH-TRACEABILITY: C059 CASE-C059.fisher-f.factory
// VSS-MATH-TRACEABILITY: C059 CASE-C059.fisher-f.factory.invalid
// VSS-MATH-TRACEABILITY: C059 CASE-C059.gamma.factory
// VSS-MATH-TRACEABILITY: C059 CASE-C059.gamma.factory.invalid
// VSS-MATH-TRACEABILITY: C059 CASE-C059.laplace.factory
// VSS-MATH-TRACEABILITY: C059 CASE-C059.laplace.factory.invalid
// VSS-MATH-TRACEABILITY: C059 CASE-C059.logistic.factory
// VSS-MATH-TRACEABILITY: C059 CASE-C059.logistic.factory.invalid
// VSS-MATH-TRACEABILITY: C059 CASE-C059.lognormal.factory
// VSS-MATH-TRACEABILITY: C059 CASE-C059.lognormal.factory.invalid
// VSS-MATH-TRACEABILITY: C059 CASE-C059.S02.convolution-bernoulli
// VSS-MATH-TRACEABILITY: C059 CASE-C059.S02.convolution-bernoulli-limits
// VSS-MATH-TRACEABILITY: C059 CASE-C059.S02.mixture-discrete
// VSS-MATH-TRACEABILITY: C059 CASE-C059.S02.mixture-discrete-limits
// VSS-MATH-TRACEABILITY: C059 CASE-C059.convolution.wrapper
// VSS-MATH-TRACEABILITY: C059 CASE-C059.mixture.owning-children
// VSS-MATH-TRACEABILITY: C059 CASE-C059.mixture.wrapper
// VSS-MATH-TRACEABILITY: C059 CASE-C059.negative-binomial.factory
// VSS-MATH-TRACEABILITY: C059 CASE-C059.negative-binomial.factory.endpoint
// VSS-MATH-TRACEABILITY: C059 CASE-C059.poisson.factory
// VSS-MATH-TRACEABILITY: C059 CASE-C059.poisson.factory.endpoint
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.poisson.evaluate
// VSS-MATH-TRACEABILITY: C059 CASE-C059.raw-moment.normal
// VSS-MATH-TRACEABILITY: C059 CASE-C059.S02.raw-moment-regimes

// VSS-MATH-TRACEABILITY: C059 CASE-C059.S02.quantile-regimes

// VSS-MATH-TRACEABILITY: C059 CASE-C059.S02.evaluate-endpoints
