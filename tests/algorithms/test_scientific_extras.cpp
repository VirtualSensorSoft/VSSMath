#include "Test.hpp"

#include <array>
#include <cmath>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <numbers>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/ScientificExtras.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/probability/Composite.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
Vector vector(std::initializer_list<Scalar> values) {
  return Vector(std::vector<Scalar>(values));
}

void matrixExponentialIdentities() {
  const SolvePolicy solve{.iteration = {.abs = 1.0e-13,
                                        .rel = 1.0e-13,
                                        .max_iterations = 2000U,
                                        .max_evaluations = 0U,
                                        .bracket = std::nullopt},
                          .rank_abs = 0.0,
                          .rank_rel = 1.0e-14,
                          .reciprocal_condition_floor = 1.0e-15,
                          .rank = RankPolicy::reject,
                          .restart = 0U};
  const auto empty = matrixExponential(
      Matrix{}, solve, {.elements = 0U, .bytes = 0U, .evaluations = 0U});
  VSS_CHECK(empty && empty.value().rows() == 0U &&
            empty.value().columns() == 0U);
  const auto zero = matrixExponential(
      Matrix(2U, 2U, 0.0), solve,
      {.elements = 1000U, .bytes = 100000U, .evaluations = 0U});
  VSS_CHECK(zero);
  for (Index row = 0U; row < 2U; ++row) {
    for (Index column = 0U; column < 2U; ++column) {
      VSS_CHECK(zero.value().at(row, column) == (row == column ? 1.0 : 0.0));
    }
  }
  Matrix diagonal(2U, 2U, 0.0);
  diagonal.at(1U, 1U) = std::numbers::ln2;
  const auto result = matrixExponential(
      std::move(diagonal), solve,
      {.elements = 1000U, .bytes = 100000U, .evaluations = 0U});
  VSS_CHECK(result);
  VSS_CHECK(std::abs(result.value().at(0U, 0U) - 1.0) < 1.0e-14);
  VSS_CHECK(std::abs(result.value().at(1U, 1U) - 2.0) < 1.0e-13);

  Matrix nilpotent(2U, 2U, 0.0);
  nilpotent.at(0U, 1U) = 100.0;
  const auto shear = matrixExponential(
      std::move(nilpotent), solve,
      {.elements = 1000U, .bytes = 100000U, .evaluations = 0U});
  VSS_CHECK(shear && shear.value().at(0U, 1U) == 100.0);

  Matrix rotation(2U, 2U, 0.0);
  rotation.at(0U, 1U) = -std::numbers::pi / 3.0;
  rotation.at(1U, 0U) = std::numbers::pi / 3.0;
  const auto rotated = matrixExponential(
      std::move(rotation), solve,
      {.elements = 1000U, .bytes = 100000U, .evaluations = 0U});
  VSS_CHECK(rotated);
  VSS_CHECK(std::abs(rotated.value().at(0U, 0U) - 0.5) < 2e-14);
  VSS_CHECK(std::abs(rotated.value().at(0U, 1U) + (std::sqrt(3.0) / 2.0)) <
            2e-14);

  Matrix jordan(2U, 2U, 0.0);
  jordan.at(0U, 0U) = 1.0;
  jordan.at(1U, 1U) = 1.0;
  jordan.at(0U, 1U) = 1.0;
  const auto jordanResult = matrixExponential(
      std::move(jordan), solve,
      {.elements = 1000U, .bytes = 100000U, .evaluations = 0U});
  VSS_CHECK(jordanResult && std::abs(jordanResult.value().at(0U, 1U) -
                                     std::numbers::e) < 2e-14);

  const Scalar delta = std::ldexp(1.0, -40);
  Matrix nearJordan(2U, 2U, 0.0);
  nearJordan.at(0U, 0U) = 1.0;
  nearJordan.at(0U, 1U) = 1.0;
  nearJordan.at(1U, 1U) = 1.0 + delta;
  const auto nearResult = matrixExponential(
      std::move(nearJordan), solve,
      {.elements = 1000U, .bytes = 100000U, .evaluations = 0U});
  VSS_CHECK(nearResult);
  const Scalar exactOffDiagonal = std::numbers::e * std::expm1(delta) / delta;
  VSS_CHECK(std::abs(nearResult.value().at(0U, 1U) - exactOffDiagonal) < 1e-12);

  Matrix overflow(1U, 1U);
  overflow.at(0U, 0U) = 1000.0;
  const auto overflowResult = matrixExponential(
      std::move(overflow), solve,
      {.elements = 100U, .bytes = 100000U, .evaluations = 0U});
  VSS_CHECK(!overflowResult &&
            overflowResult.status().code() == ErrorCode::NonFiniteResult);
  Matrix underflow(1U, 1U);
  underflow.at(0U, 0U) = -1000.0;
  const auto underflowResult = matrixExponential(
      std::move(underflow), solve,
      {.elements = 100U, .bytes = 100000U, .evaluations = 0U});
  VSS_CHECK(underflowResult && underflowResult.value().at(0U, 0U) == 0.0);
  SolvePolicy shortSolve = solve;
  shortSolve.iteration.max_iterations = 1U;
  const auto cap = matrixExponential(
      Matrix(1U, 1U, 1000.0), shortSolve,
      {.elements = 100U, .bytes = 100000U, .evaluations = 1U});
  VSS_CHECK(!cap && cap.status().code() == ErrorCode::ResourceLimit);
  const auto nonsquare = matrixExponential(
      Matrix(1U, 2U), solve,
      {.elements = 100U, .bytes = 100000U, .evaluations = 0U});
  VSS_CHECK(!nonsquare &&
            nonsquare.status().code() == ErrorCode::DimensionMismatch);
}

void pValueAdjustment() {
  const Vector p = vector({0.01, 0.04, 0.03});
  const Limits cap{.elements = 20U, .bytes = 1024U, .evaluations = 0U};
  const auto bonferroni =
      adjustPValues(p.view(), MultiplicityRule::bonferroni, cap);
  const auto holm = adjustPValues(p.view(), MultiplicityRule::holm, cap);
  const auto bh =
      adjustPValues(p.view(), MultiplicityRule::benjamini_hochberg, cap);
  VSS_CHECK(bonferroni && holm && bh);
  const std::array<Scalar, 3U> expectedBonferroni{0.03, 0.12, 0.09};
  const std::array<Scalar, 3U> expectedHolm{0.03, 0.06, 0.06};
  const std::array<Scalar, 3U> expectedBh{0.03, 0.04, 0.04};
  for (Index i = 0U; i < p.size(); ++i) {
    VSS_CHECK(std::abs(bonferroni.value().at(i) - expectedBonferroni.at(i)) <
              1e-15);
    VSS_CHECK(std::abs(holm.value().at(i) - expectedHolm.at(i)) < 1e-15);
    VSS_CHECK(std::abs(bh.value().at(i) - expectedBh.at(i)) < 1e-15);
  }
  const Vector empty;
  const auto emptyResult =
      adjustPValues(empty.view(), MultiplicityRule::holm, cap);
  VSS_CHECK(emptyResult && emptyResult.value().empty());
  const Vector invalid = vector({0.2, -0.1});
  const auto bad = adjustPValues(invalid.view(), MultiplicityRule::holm, cap);
  VSS_CHECK(!bad && bad.status().code() == ErrorCode::InvalidDomain);
  const auto denied =
      adjustPValues(p.view(), MultiplicityRule::holm,
                    {.elements = 2U, .bytes = 1024U, .evaluations = 0U});
  VSS_CHECK(!denied && denied.status().code() == ErrorCode::ResourceLimit);
}

ProbabilityPolicy probabilityPolicy() {
  return {.iteration = {.abs = 2.0e-10,
                        .rel = 2.0e-10,
                        .max_iterations = 1000U,
                        .max_evaluations = 100'000U,
                        .bracket = std::nullopt},
          .max_draws = 0U,
          .abs_log_error = 2.0e-9};
}

ProbabilityPolicy deepProbabilityPolicy() {
  ProbabilityPolicy value = probabilityPolicy();
  value.iteration.abs = 2.0e-9;
  value.iteration.max_iterations = 1'000'000U;
  value.iteration.max_evaluations = 100'000'000U;
  return value;
}

void smoothCompositeEntropy() {
  const auto centered = probability::normal(0.0, 1.0);
  const auto positive = probability::normal(1.0, 2.0);
  const auto negative = probability::normal(-1.0, 2.0);
  VSS_CHECK(centered && positive && negative);
  const std::array<probability::Distribution, 2> positiveTerms{
      centered.value(), positive.value()};
  const std::array<probability::Distribution, 2> negativeTerms{
      centered.value(), negative.value()};
  const auto positiveSum =
      probability::finiteConvolution(positiveTerms, deepProbabilityPolicy());
  const auto negativeSum =
      probability::finiteConvolution(negativeTerms, deepProbabilityPolicy());
  VSS_CHECK(positiveSum && negativeSum);
  const std::array<probability::WeightedLaw, 2> terms{{
      {.law = positiveSum.value(), .weight = 0.5},
      {.law = negativeSum.value(), .weight = 0.5},
  }};
  const auto mixture = probability::mixture(terms, deepProbabilityPolicy());
  VSS_CHECK(mixture);
  const probability::IntervalSupport allReal{
      .lower = -std::numeric_limits<Scalar>::infinity(),
      .upper = std::numeric_limits<Scalar>::infinity(),
      .include_lower = true,
      .include_upper = true};
  // Both sums have variance 1^2 + 2^2 = 5, so their entropies agree.
  const Scalar sumReference =
      0.5 * std::log(2.0 * std::numbers::pi * std::numbers::e * 5.0);
  for (const auto* law : {&positiveSum.value(), &negativeSum.value()}) {
    const auto entropy =
        numericalEntropy(*law, allReal, deepProbabilityPolicy());
    VSS_CHECK(entropy && std::abs(entropy.value() - sumReference) < 2.0e-9);
  }
  // Independent high-precision integral of -f(x) log f(x), where f is the
  // equally weighted mixture of N(1,5) and N(-1,5), using variance notation.
  constexpr Scalar mixtureReference = 2.3147481763848325515;
  const auto entropy =
      numericalEntropy(mixture.value(), allReal, deepProbabilityPolicy());
  VSS_CHECK(entropy && std::abs(entropy.value() - mixtureReference) <=
                           2.0e-9 + 2.0e-9 * std::abs(mixtureReference));
}

void klSupportBoundaryProfiles() {
  const auto uniform = probability::uniform(0.0, 1.0);
  VSS_CHECK(uniform);
  constexpr probability::IntervalSupport support{
      .lower = 0.0, .upper = 1.0, .include_lower = true, .include_upper = true};
  for (const Scalar shape : {1.25, 1.5, 3.0}) {
    const auto power = probability::beta(shape, 1.0);
    VSS_CHECK(power);
    const auto kl = numericalKLDivergence(uniform.value(), power.value(),
                                          support, deepProbabilityPolicy());
    // q(x) = shape * x^(shape-1), and E_uniform[log(x)] = -1.
    const Scalar reference = shape - 1.0 - std::log(shape);
    VSS_CHECK(kl && std::abs(kl.value() - reference) <=
                        2.0e-9 + 2.0e-9 * std::abs(reference));
  }
  // E_uniform[log(x)] = -1 and E_uniform[log(x)^2] = 2.
  for (const auto& [mean, deviation] :
       {std::pair{1.0, 2.0}, std::pair{-1.0, 0.75}}) {
    const auto lognormal = probability::lognormal(mean, deviation);
    VSS_CHECK(lognormal);
    const auto lognormalKl = numericalKLDivergence(
        uniform.value(), lognormal.value(), support, deepProbabilityPolicy());
    const Scalar reference =
        -1.0 + std::log(deviation * std::sqrt(2.0 * std::numbers::pi)) +
        (2.0 + 2.0 * mean + mean * mean) / (2.0 * deviation * deviation);
    VSS_CHECK(lognormalKl && std::abs(lognormalKl.value() - reference) <=
                                 2.0e-9 + 2.0e-9 * std::abs(reference));
  }
  const auto narrowLognormal = probability::lognormal(-1.0, 0.75);
  VSS_CHECK(narrowLognormal);
  const auto underflow = probability::evaluate(
      narrowLognormal.value(), 0x1p-100, deepProbabilityPolicy());
  VSS_CHECK(underflow && underflow.value().density_or_mass == 0.0 &&
            std::isfinite(underflow.value().log_density_or_mass));
  const auto widerUniform = probability::uniform(-1.0, 1.0);
  VSS_CHECK(widerUniform);
  const auto outsideSupport =
      numericalKLDivergence(widerUniform.value(), narrowLognormal.value(),
                            {.lower = -1.0,
                             .upper = 1.0,
                             .include_lower = true,
                             .include_upper = true},
                            deepProbabilityPolicy());
  VSS_CHECK(outsideSupport && std::isinf(outsideSupport.value()) &&
            outsideSupport.value() > 0.0);

  // Touching supports cover the unit interval. Any positive gap has
  // positive p-mass and therefore gives infinite KL.
  for (const Scalar gap : {0.0, 0x1p-12, 0x1p-20}) {
    const auto left = probability::uniform(0.0, 0.5 - gap);
    const auto right = probability::uniform(0.5 + gap, 1.0);
    VSS_CHECK(left && right);
    const std::array<probability::WeightedLaw, 2> terms{{
        {.law = left.value(), .weight = 0.5},
        {.law = right.value(), .weight = 0.5},
    }};
    const auto mixture = probability::mixture(terms, deepProbabilityPolicy());
    VSS_CHECK(mixture);
    const auto kl = numericalKLDivergence(uniform.value(), mixture.value(),
                                          support, deepProbabilityPolicy());
    VSS_CHECK(kl);
    if (gap == 0.0) {
      VSS_CHECK(std::abs(kl.value()) <= 2.0e-9);
    } else {
      VSS_CHECK(std::isinf(kl.value()) && kl.value() > 0.0);
    }
  }
}

void probabilityLogIntegrals() {
  const auto bernoulli = probability::bernoulli(0.5);
  const auto uniform = probability::uniform(0.0, 2.0);
  const probability::IntervalSupport allReal{
      .lower = -std::numeric_limits<Scalar>::infinity(),
      .upper = std::numeric_limits<Scalar>::infinity(),
      .include_lower = true,
      .include_upper = true};
  VSS_CHECK(bernoulli && uniform);
  const auto hBernoulli =
      numericalEntropy(bernoulli.value(), allReal, probabilityPolicy());
  const auto hUniform = numericalEntropy(uniform.value(),
                                         {.lower = 0.0,
                                          .upper = 2.0,
                                          .include_lower = true,
                                          .include_upper = true},
                                         probabilityPolicy());
  // Pair each entropy scalar with the reference measure of its input law.
  VSS_CHECK(bernoulli.value().measure() == probability::Measure::integer_mass &&
            hBernoulli && std::abs(hBernoulli.value() - std::log(2.0)) < 1e-14);
  VSS_CHECK(uniform.value().measure() == probability::Measure::real_density &&
            hUniform && std::abs(hUniform.value() - std::log(2.0)) < 1e-14);
  // The infinite support enclosure must include all mass for both measures.
  const auto fullUniform =
      numericalEntropy(uniform.value(), allReal, probabilityPolicy());
  const auto boundedBernoulli = numericalEntropy(bernoulli.value(),
                                                 {.lower = 0.0,
                                                  .upper = 1.0,
                                                  .include_lower = true,
                                                  .include_upper = true},
                                                 probabilityPolicy());
  VSS_CHECK(fullUniform && hUniform && fullUniform.value() == hUniform.value());
  VSS_CHECK(boundedBernoulli && hBernoulli &&
            boundedBernoulli.value() == hBernoulli.value());
  const auto n0 = probability::normal(0.0, 1.0);
  const auto n1 = probability::normal(1.0, 1.0);
  VSS_CHECK(n0 && n1);
  const auto klNormal = numericalKLDivergence(n1.value(), n0.value(), allReal,
                                              probabilityPolicy());
  VSS_CHECK(klNormal && std::abs(klNormal.value() - 0.5) < 1e-14);
  const auto identicalNormal = numericalKLDivergence(
      n0.value(), n0.value(), allReal, probabilityPolicy());
  VSS_CHECK(identicalNormal && identicalNormal.value() == 0.0);
  const Scalar smallShift = std::ldexp(1.0, -20);
  const auto nearbyNormal = probability::normal(smallShift, 1.0);
  VSS_CHECK(nearbyNormal);
  const auto nearZeroKl = numericalKLDivergence(
      nearbyNormal.value(), n0.value(), allReal, probabilityPolicy());
  VSS_CHECK(nearZeroKl && nearZeroKl.value() >= 0.0 &&
            std::abs(nearZeroKl.value() - 0.5 * smallShift * smallShift) <
                1e-18);
  auto movedFrom = probability::normal(0.0, 1.0);
  VSS_CHECK(movedFrom);
  const probability::Distribution movedLaw(std::move(movedFrom.value()));
  const auto movedFromKl = numericalKLDivergence(movedFrom.value(), movedLaw,
                                                 allReal, probabilityPolicy());
  VSS_CHECK(!movedFromKl &&
            movedFromKl.status().code() == ErrorCode::InvalidDomain);
  const auto b25 = probability::bernoulli(0.25);
  VSS_CHECK(b25);
  const auto klBernoulli = numericalKLDivergence(b25.value(), bernoulli.value(),
                                                 {.lower = 0.0,
                                                  .upper = 1.0,
                                                  .include_lower = true,
                                                  .include_upper = true},
                                                 probabilityPolicy());
  const Scalar expected = (0.25 * std::log(0.5)) + (0.75 * std::log(1.5));
  VSS_CHECK(klBernoulli && std::abs(klBernoulli.value() - expected) < 1e-14);
  const auto uniform01 = probability::uniform(0.0, 1.0);
  const auto beta22 = probability::beta(2.0, 2.0);
  VSS_CHECK(uniform01 && beta22);
  const auto boundaryZeroKl =
      numericalKLDivergence(uniform01.value(), beta22.value(),
                            {.lower = 0.0,
                             .upper = 1.0,
                             .include_lower = true,
                             .include_upper = true},
                            deepProbabilityPolicy());
  VSS_CHECK(boundaryZeroKl &&
            std::abs(boundaryZeroKl.value() - (2.0 - std::log(6.0))) < 2.0e-9);
  // The lognormal density vanishes at zero only. Under Uniform(0,1),
  // integrating log(x) and log(x)^2 gives KL = log(2*pi)/2.
  const auto lognormal = probability::lognormal(0.0, 1.0);
  VSS_CHECK(lognormal);
  const auto lognormalBoundaryKl =
      numericalKLDivergence(uniform01.value(), lognormal.value(),
                            {.lower = 0.0,
                             .upper = 1.0,
                             .include_lower = true,
                             .include_upper = true},
                            deepProbabilityPolicy());
  VSS_CHECK(lognormalBoundaryKl && std::isfinite(lognormalBoundaryKl.value()) &&
            std::abs(lognormalBoundaryKl.value() -
                     0.5 * std::log(2.0 * std::numbers::pi)) < 4.0e-9);
  const auto leftUniform = probability::uniform(0.0, 0.4);
  const auto rightUniform = probability::uniform(0.6, 1.0);
  VSS_CHECK(leftUniform && rightUniform);
  const std::array<probability::WeightedLaw, 2> separatedTerms{
      probability::WeightedLaw{.law = leftUniform.value(), .weight = 0.5},
      probability::WeightedLaw{.law = rightUniform.value(), .weight = 0.5}};
  const auto separated =
      probability::mixture(separatedTerms, deepProbabilityPolicy());
  VSS_CHECK(separated);
  const auto gapKl = numericalKLDivergence(uniform01.value(), separated.value(),
                                           {.lower = 0.0,
                                            .upper = 1.0,
                                            .include_lower = true,
                                            .include_upper = true},
                                           deepProbabilityPolicy());
  VSS_CHECK(gapKl && std::isinf(gapKl.value()) && gapKl.value() > 0.0);
  const auto omittedKl =
      numericalKLDivergence(uniform01.value(), uniform.value(),
                            {.lower = 0.2,
                             .upper = 1.0,
                             .include_lower = true,
                             .include_upper = true},
                            probabilityPolicy());
  VSS_CHECK(!omittedKl &&
            omittedKl.status().code() == ErrorCode::InvalidDomain);
  const auto mixedMeasureKl =
      numericalKLDivergence(bernoulli.value(), uniform01.value(),
                            {.lower = 0.0,
                             .upper = 1.0,
                             .include_lower = true,
                             .include_upper = true},
                            probabilityPolicy());
  VSS_CHECK(!mixedMeasureKl &&
            mixedMeasureKl.status().code() == ErrorCode::InvalidDomain);
  const auto missing = probability::bernoulli(0.0);
  VSS_CHECK(missing);
  const auto infinite =
      numericalKLDivergence(bernoulli.value(), missing.value(),
                            {.lower = 0.0,
                             .upper = 1.0,
                             .include_lower = true,
                             .include_upper = true},
                            probabilityPolicy());
  VSS_CHECK(infinite && std::isinf(infinite.value()) && infinite.value() > 0.0);
  const auto omitted = numericalEntropy(uniform.value(),
                                        {.lower = 0.0,
                                         .upper = 1.0,
                                         .include_lower = true,
                                         .include_upper = true},
                                        probabilityPolicy());
  VSS_CHECK(!omitted && omitted.status().code() == ErrorCode::InvalidDomain);
  const auto gamma = probability::gamma(0.5, 1.0);
  VSS_CHECK(gamma);
  const auto gammaEntropy =
      numericalEntropy(gamma.value(),
                       {.lower = 0.0,
                        .upper = std::numeric_limits<Scalar>::infinity(),
                        .include_lower = true,
                        .include_upper = false},
                       probabilityPolicy());
  VSS_CHECK(gammaEntropy && std::isfinite(gammaEntropy.value()));
  const Scalar gammaHalfReference =
      0.5 + (0.5 * std::log(std::numbers::pi)) +
      (0.5 * (-std::numbers::egamma - 2.0 * std::numbers::ln2));
  VSS_CHECK(std::abs(gammaEntropy.value() - gammaHalfReference) < 2e-8);
  const auto gammaQuarter = probability::gamma(0.25, 1.0);
  VSS_CHECK(gammaQuarter);
  const auto gammaQuarterEntropy =
      numericalEntropy(gammaQuarter.value(),
                       {.lower = 0.0,
                        .upper = std::numeric_limits<Scalar>::infinity(),
                        .include_lower = true,
                        .include_upper = false},
                       probabilityPolicy());
  VSS_CHECK(gammaQuarterEntropy && std::abs(gammaQuarterEntropy.value() +
                                            1.6325676253341215) < 2.0e-9);
  const auto beta = probability::beta(0.25, 0.25);
  VSS_CHECK(beta);
  const auto betaEntropy = numericalEntropy(beta.value(),
                                            {.lower = 0.0,
                                             .upper = 1.0,
                                             .include_lower = true,
                                             .include_upper = true},
                                            probabilityPolicy());
  VSS_CHECK(betaEntropy &&
            std::abs(betaEntropy.value() + 1.392235154560808) < 2.0e-9);
  for (const auto& [shapeA, shapeB, reference] :
       {std::tuple{0.25, 0.25, 0.0906099299139882}, std::tuple{0.5, 0.5, 1.0},
        std::tuple{0.75, 0.75, 1.3609727753754666},
        std::tuple{0.25, 2.0, 1.6591886316127282}}) {
    const auto first = probability::gamma(shapeA, 1.0);
    const auto second = probability::gamma(shapeB, 1.0);
    VSS_CHECK(first && second);
    const std::array<probability::Distribution, 2> terms{first.value(),
                                                         second.value()};
    const auto sum = probability::finiteConvolution(terms, probabilityPolicy());
    VSS_CHECK(sum);
    const auto entropy =
        numericalEntropy(sum.value(),
                         {.lower = 0.0,
                          .upper = std::numeric_limits<Scalar>::infinity(),
                          .include_lower = true,
                          .include_upper = false},
                         probabilityPolicy());
    VSS_CHECK(entropy && std::abs(entropy.value() - reference) < 2.0e-9);
  }
  for (const auto& [degrees, reference] :
       {std::pair{3.0, 0.645460961341382},
        std::pair{5.0, 0.1247691941236102}}) {
    const auto student = probability::studentT(degrees, 0.0, 1.0);
    VSS_CHECK(student);
    const auto studentNormal = numericalKLDivergence(
        student.value(), n0.value(), allReal, probabilityPolicy());
    VSS_CHECK(studentNormal && std::isfinite(studentNormal.value()));
    VSS_CHECK(std::abs(studentNormal.value() - reference) <
              2.0e-9 + (2.0e-9 * std::abs(reference)));
  }
  for (const Scalar degrees : {0.5, 1.0, 2.0, 2.0 - std::ldexp(1.0, -20)}) {
    const auto infiniteStudent = probability::studentT(degrees, 0.0, 1.0);
    VSS_CHECK(infiniteStudent);
    const auto divergent = numericalKLDivergence(
        infiniteStudent.value(), n0.value(), allReal, probabilityPolicy());
    VSS_CHECK(divergent && std::isinf(divergent.value()) &&
              divergent.value() > 0.0);
  }
  const Scalar aboveTwo = 2.0 + std::ldexp(1.0, -20);
  const auto barelyFiniteStudent = probability::studentT(aboveTwo, 0.0, 1.0);
  VSS_CHECK(barelyFiniteStudent);
  const auto barelyFiniteKl =
      numericalKLDivergence(barelyFiniteStudent.value(), n0.value(), allReal,
                            deepProbabilityPolicy());
  VSS_CHECK(barelyFiniteKl && std::isfinite(barelyFiniteKl.value()));
  VSS_CHECK(std::abs(barelyFiniteKl.value() - 1048575.4586595736) < 0.01);
  for (const auto& [degrees, reference] :
       {std::pair{0.5, 0.49917928622267915},
        std::pair{1.0, 0.25924453248886237},
        std::pair{2.0, 0.11722851713864935},
        std::pair{3.0, 0.06915159848517671}}) {
    const auto studentTail = probability::studentT(degrees, 0.0, 1.0);
    VSS_CHECK(studentTail);
    const auto reverse = numericalKLDivergence(
        n0.value(), studentTail.value(), allReal, deepProbabilityPolicy());
    VSS_CHECK(reverse && std::isfinite(reverse.value()));
    VSS_CHECK(std::abs(reverse.value() - reference) <
              2.0e-9 + (2.0e-9 * std::abs(reference)));
  }
  const auto normalOne = probability::normal(0.0, 1.0);
  const auto normalTwo = probability::normal(1.0, 2.0);
  VSS_CHECK(normalOne && normalTwo);
  const std::array<probability::Distribution, 2> normalTerms{normalOne.value(),
                                                             normalTwo.value()};
  const auto normalSum =
      probability::finiteConvolution(normalTerms, probabilityPolicy());
  VSS_CHECK(normalSum);
  const auto normalSumEntropy =
      numericalEntropy(normalSum.value(), allReal, probabilityPolicy());
  const Scalar normalSumReference =
      0.5 * std::log(2.0 * std::numbers::pi * std::numbers::e * 5.0);
  VSS_CHECK(normalSumEntropy &&
            std::abs(normalSumEntropy.value() - normalSumReference) < 2e-14);
  const std::array<probability::WeightedLaw, 2> normalMixture{
      probability::WeightedLaw{.law = normalOne.value(), .weight = 0.5},
      probability::WeightedLaw{.law = normalTwo.value(), .weight = 0.5}};
  const auto mixture = probability::mixture(normalMixture, probabilityPolicy());
  VSS_CHECK(mixture);
  const auto mixtureEntropy =
      numericalEntropy(mixture.value(), allReal, probabilityPolicy());
  VSS_CHECK(mixtureEntropy && std::isfinite(mixtureEntropy.value()));
  const auto coin = probability::bernoulli(0.25);
  const auto count = probability::poisson(0.125);
  VSS_CHECK(coin && count);
  const std::array<probability::Distribution, 2> coinNormalTerms{
      coin.value(), normalOne.value()};
  const auto coinNormal =
      probability::finiteConvolution(coinNormalTerms, probabilityPolicy());
  VSS_CHECK(coinNormal);
  const auto coinNormalEntropy =
      numericalEntropy(coinNormal.value(), allReal, probabilityPolicy());
  // Independent integral of -f log(f), f(x) = .75 phi(x) + .25 phi(x-1).
  constexpr Scalar coinNormalReference = 1.5043879198658461327;
  VSS_CHECK(coinNormalEntropy &&
            std::abs(coinNormalEntropy.value() - coinNormalReference) <=
                2.0e-9 + 2.0e-9 * std::abs(coinNormalReference));
  const std::array<probability::Distribution, 2> poissonNormalTerms{
      count.value(), normalOne.value()};
  const auto poissonNormal =
      probability::finiteConvolution(poissonNormalTerms, probabilityPolicy());
  VSS_CHECK(poissonNormal);
  const auto poissonNormalEntropy =
      numericalEntropy(poissonNormal.value(), allReal, deepProbabilityPolicy());
  VSS_CHECK(poissonNormalEntropy &&
            std::isfinite(poissonNormalEntropy.value()));
  VSS_CHECK(std::abs(poissonNormalEntropy.value() - 1.476841221530215) <
            4.0e-9);
  for (const Scalar rate : {1.0, 8.0}) {
    const auto countLaw = probability::poisson(rate);
    VSS_CHECK(countLaw);
    const std::array<probability::Distribution, 2> terms{countLaw.value(),
                                                         normalOne.value()};
    const auto sum =
        probability::finiteConvolution(terms, deepProbabilityPolicy());
    VSS_CHECK(sum);
    const auto entropy =
        numericalEntropy(sum.value(), allReal, deepProbabilityPolicy());
    const Scalar reference =
        rate == 1.0 ? 1.755392643469712 : 2.509974814992024;
    VSS_CHECK(entropy && std::abs(entropy.value() - reference) < 4.0e-9);
  }
  const auto gammaHalf = probability::gamma(0.5, 1.0);
  const auto poissonOne = probability::poisson(1.0);
  VSS_CHECK(gammaHalf && poissonOne);
  const std::array<probability::Distribution, 2> poissonGammaTerms{
      poissonOne.value(), gammaHalf.value()};
  const auto poissonGamma = probability::finiteConvolution(
      poissonGammaTerms, deepProbabilityPolicy());
  VSS_CHECK(poissonGamma);
  const auto poissonGammaEntropy =
      numericalEntropy(poissonGamma.value(),
                       {.lower = 0.0,
                        .upper = std::numeric_limits<Scalar>::infinity(),
                        .include_lower = true,
                        .include_upper = false},
                       deepProbabilityPolicy());
  VSS_CHECK(poissonGammaEntropy && std::isfinite(poissonGammaEntropy.value()) &&
            std::abs(poissonGammaEntropy.value() - 0.987297799874736) < 4.0e-9);

  const std::array<std::array<Scalar, 3>, 6> betaGammaCases{
      {{0.25, 0.25, 0.311252338158},
       {0.5, 0.5, 0.887476400712},
       {0.75, 0.75, 1.094002759925},
       {0.25, 0.75, 1.054938086996},
       {0.25, 0.5, 0.796208979422},
       {0.5, 0.75, 1.098939348322}}};
  for (const auto& [betaShape, gammaShape, reference] : betaGammaCases) {
    const auto betaInterior = probability::beta(1.0, betaShape);
    const auto gammaInterior = probability::gamma(gammaShape, 1.0);
    VSS_CHECK(betaInterior && gammaInterior);
    const std::array<probability::Distribution, 2> betaGammaTerms{
        betaInterior.value(), gammaInterior.value()};
    const auto betaGamma =
        probability::finiteConvolution(betaGammaTerms, deepProbabilityPolicy());
    VSS_CHECK(betaGamma);
    const auto betaGammaEntropy =
        numericalEntropy(betaGamma.value(),
                         {.lower = 0.0,
                          .upper = std::numeric_limits<Scalar>::infinity(),
                          .include_lower = true,
                          .include_upper = false},
                         deepProbabilityPolicy());
    if (!betaGammaEntropy) {
      std::cerr << "Beta-Gamma(" << betaShape << ',' << gammaShape
                << "): " << betaGammaEntropy.status().message() << '\n';
    }
    VSS_CHECK(betaGammaEntropy && std::isfinite(betaGammaEntropy.value()));
    VSS_CHECK(std::abs(betaGammaEntropy.value() - reference) <
              2.0e-9 + (2.0e-9 * std::abs(reference)));
    if (betaShape == 0.25 && gammaShape == 0.25) {
      const auto collision = probability::evaluate(betaGamma.value(), 1.0,
                                                   deepProbabilityPolicy());
      VSS_CHECK(collision && std::isinf(collision.value().density_or_mass));
      ProbabilityPolicy shortBudget = deepProbabilityPolicy();
      shortBudget.iteration.max_evaluations = 31U;
      const auto denied =
          numericalEntropy(betaGamma.value(),
                           {.lower = 0.0,
                            .upper = std::numeric_limits<Scalar>::infinity(),
                            .include_lower = true,
                            .include_upper = false},
                           shortBudget);
      VSS_CHECK(!denied && denied.status().code() == ErrorCode::ResourceLimit);
    }
    if (betaShape == 0.5 && gammaShape == 0.5) {
      const auto collision = probability::evaluate(betaGamma.value(), 1.0,
                                                   deepProbabilityPolicy());
      VSS_CHECK(collision && std::isinf(collision.value().density_or_mass));
    }
    if (betaShape == 0.75 && gammaShape == 0.75) {
      const auto collision = probability::evaluate(betaGamma.value(), 1.0,
                                                   deepProbabilityPolicy());
      const Scalar referenceDensity = 0.75 * std::sqrt(std::numbers::pi) *
                                      std::erf(1.0) / std::tgamma(0.75);
      VSS_CHECK(collision && std::abs(collision.value().density_or_mass -
                                      referenceDensity) < 2.0e-8);
    }
  }
  for (const Scalar gammaShape :
       {0.5 - std::ldexp(1.0, -12), 0.5 + std::ldexp(1.0, -12)}) {
    const auto betaThreshold = probability::beta(1.0, 0.5);
    const auto gammaThreshold = probability::gamma(gammaShape, 1.0);
    VSS_CHECK(betaThreshold && gammaThreshold);
    const std::array<probability::Distribution, 2> terms{
        betaThreshold.value(), gammaThreshold.value()};
    const auto law =
        probability::finiteConvolution(terms, deepProbabilityPolicy());
    VSS_CHECK(law);
    const auto entropy =
        numericalEntropy(law.value(),
                         {.lower = 0.0,
                          .upper = std::numeric_limits<Scalar>::infinity(),
                          .include_lower = true,
                          .include_upper = false},
                         deepProbabilityPolicy());
    VSS_CHECK(entropy && std::isfinite(entropy.value()));
    const Scalar reference =
        gammaShape < 0.5 ? 0.8872292742524058 : 0.8877234256850304;
    VSS_CHECK(std::abs(entropy.value() - reference) <
              2.0e-9 + (2.0e-9 * std::abs(reference)));
  }

  const auto normalForNested = probability::normal(0.0, 1.0);
  const auto uniformForNested = probability::uniform(-1.0, 1.0);
  VSS_CHECK(normalForNested && uniformForNested);
  const std::array<probability::Distribution, 2> innerTerms{
      normalForNested.value(), uniformForNested.value()};
  const auto innerSum =
      probability::finiteConvolution(innerTerms, deepProbabilityPolicy());
  VSS_CHECK(innerSum);
  const auto innerTruncated =
      probability::truncatedDistribution(innerSum.value(),
                                         {.lower = -1.0,
                                          .upper = 2.0,
                                          .include_lower = true,
                                          .include_upper = true},
                                         deepProbabilityPolicy());
  VSS_CHECK(innerTruncated);
  VSS_CHECK(std::abs(std::exp(innerTruncated.value().parameters()[2U]) -
                     0.7633075529723792) < 2.0e-9);
  const auto gammaOuter = probability::gamma(0.75, 1.0);
  VSS_CHECK(gammaOuter);
  const std::array<probability::Distribution, 2> gammaTerms{
      innerTruncated.value(), gammaOuter.value()};
  const auto gammaSum =
      probability::finiteConvolution(gammaTerms, deepProbabilityPolicy());
  VSS_CHECK(gammaSum);
  const auto nestedGamma =
      probability::truncatedDistribution(gammaSum.value(),
                                         {.lower = 0.0,
                                          .upper = 3.0,
                                          .include_lower = true,
                                          .include_upper = true},
                                         deepProbabilityPolicy());
  VSS_CHECK(nestedGamma);
  VSS_CHECK(std::abs(std::exp(nestedGamma.value().parameters()[2U]) -
                     0.7576918664596104) < 2.0e-9);
  const auto nestedGammaEntropy = numericalEntropy(nestedGamma.value(),
                                                   {.lower = 0.0,
                                                    .upper = 3.0,
                                                    .include_lower = true,
                                                    .include_upper = true},
                                                   deepProbabilityPolicy());
  VSS_CHECK(nestedGammaEntropy &&
            std::abs(nestedGammaEntropy.value() - 1.000067421724897) < 4.0e-9);
  const auto nestedPoissonOuter = probability::poisson(1.0);
  VSS_CHECK(nestedPoissonOuter);
  const std::array<probability::Distribution, 2> poissonTerms{
      innerTruncated.value(), nestedPoissonOuter.value()};
  const auto poissonSum =
      probability::finiteConvolution(poissonTerms, deepProbabilityPolicy());
  VSS_CHECK(poissonSum);
  const auto nestedPoisson =
      probability::truncatedDistribution(poissonSum.value(),
                                         {.lower = 0.0,
                                          .upper = 3.0,
                                          .include_lower = true,
                                          .include_upper = true},
                                         deepProbabilityPolicy());
  VSS_CHECK(nestedPoisson);
  VSS_CHECK(std::abs(std::exp(nestedPoisson.value().parameters()[2U]) -
                     0.7602400948478492) < 2.0e-9);
  const auto poissonEntropy = numericalEntropy(nestedPoisson.value(),
                                               {.lower = 0.0,
                                                .upper = 3.0,
                                                .include_lower = true,
                                                .include_upper = true},
                                               deepProbabilityPolicy());
  VSS_CHECK(poissonEntropy &&
            std::abs(poissonEntropy.value() - 1.065923226102197) < 4.0e-9);
  constexpr probability::IntervalSupport nestedSupport{
      .lower = 0.0, .upper = 3.0, .include_lower = true, .include_upper = true};
  ProbabilityPolicy evaluationCap = deepProbabilityPolicy();
  evaluationCap.iteration.max_evaluations = 31U;
  const auto deniedEvaluation =
      numericalEntropy(nestedGamma.value(), nestedSupport, evaluationCap);
  VSS_CHECK(!deniedEvaluation &&
            deniedEvaluation.status().code() == ErrorCode::ResourceLimit);
  // Poisson count terms share the evaluation ledger with quadrature nodes.
  // At this budget a translated count term exhausts the ledger mid-panel.
  const auto deniedCountWork =
      numericalEntropy(nestedPoisson.value(), nestedSupport, evaluationCap);
  VSS_CHECK(!deniedCountWork &&
            deniedCountWork.status().code() == ErrorCode::ResourceLimit);
  VSS_CHECK(deniedCountWork.status().message() ==
            "nested entropy work ledger exhausted");
  // The bounded truncation overload rejects insufficient storage before
  // constructing the outer law, for both nested profiles.
  constexpr Limits byteCap{.elements = 100U, .bytes = 0U, .evaluations = 100U};
  for (const auto* sum : {&gammaSum.value(), &poissonSum.value()}) {
    const auto deniedBytes = probability::truncatedDistribution(
        *sum, nestedSupport, deepProbabilityPolicy(), byteCap);
    VSS_CHECK(!deniedBytes &&
              deniedBytes.status().code() == ErrorCode::ResourceLimit);
  }
  // A tighter tolerance forces refinement in both profiles.
  ProbabilityPolicy subdivisionCap = deepProbabilityPolicy();
  subdivisionCap.iteration.abs = 1.0e-14;
  subdivisionCap.iteration.max_iterations = 1U;
  for (const auto* law : {&nestedGamma.value(), &nestedPoisson.value()}) {
    const auto deniedSubdivision =
        numericalEntropy(*law, nestedSupport, subdivisionCap);
    VSS_CHECK(!deniedSubdivision &&
              deniedSubdivision.status().code() == ErrorCode::NoConvergence);
  }
}
} // namespace

int main() try {
  matrixExponentialIdentities();
  pValueAdjustment();
  smoothCompositeEntropy();
  klSupportBoundaryProfiles();
  probabilityLogIntegrals();
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
