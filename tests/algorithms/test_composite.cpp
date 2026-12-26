#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <type_traits>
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

void publicSignatures() {
  using Truncate = Result<Distribution> (*)(const Distribution&,
                                            IntervalSupport, ProbabilityPolicy);
  using TruncateLimited = Result<Distribution> (*)(
      const Distribution&, IntervalSupport, ProbabilityPolicy, Limits);
  using IntervalLog = Result<Scalar> (*)(const Distribution&, IntervalSupport,
                                         ProbabilityPolicy);
  using MixtureLogPdf =
      Result<Scalar> (*)(const Distribution&, Scalar, ProbabilityPolicy);
  using EmpiricalCdf = Result<Scalar> (*)(const Distribution&, Scalar);
  static_assert(
      std::is_same_v<decltype(static_cast<Truncate>(&truncatedDistribution)),
                     Truncate>);
  static_assert(std::is_same_v<decltype(static_cast<TruncateLimited>(
                                   &truncatedDistribution)),
                               TruncateLimited>);
  static_assert(std::is_same_v<decltype(static_cast<IntervalLog>(
                                   &censoredLogProbability)),
                               IntervalLog>);
  static_assert(
      std::is_same_v<decltype(static_cast<IntervalLog>(&quantizedLikelihood)),
                     IntervalLog>);
  static_assert(std::is_same_v<decltype(&mixtureLogPdf), MixtureLogPdf>);
  static_assert(std::is_same_v<decltype(&empiricalCDF), EmpiricalCdf>);
}

ProbabilityPolicy policy() {
  return {{1.0e-12, 1.0e-12, 4096U, 100000U, std::nullopt}, 100000U, 1.0e-10};
}

void mixtureMomentGrid() {
  constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 100U};
  for (const Scalar location : {-2.0, 0.0, 3.0}) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      for (const Scalar weight : {0.0, 0.25, 0.5, 1.0}) {
        const auto first = normal(location, scale);
        const auto second = normal(location + (2.0 * scale), scale);
        VSS_CHECK(first.hasValue() && second.hasValue());
        if (!first || !second) {
          continue;
        }
        const std::array<WeightedLaw, 2> terms{
            {{.law = first.value(), .weight = weight},
             {.law = second.value(), .weight = 1.0 - weight}}};
        const auto law = mixture(terms, policy());
        VSS_CHECK(law.hasValue());
        if (!law) {
          continue;
        }
        const auto center = mean(law.value(), policy(), limits);
        const auto spread = variance(law.value(), policy(), limits);
        VSS_CHECK(center.hasValue() && spread.hasValue());
        if (center && spread) {
          const Scalar expectedCenter =
              location + ((1.0 - weight) * 2.0 * scale);
          const Scalar expectedVariance =
              (scale * scale) + (weight * (1.0 - weight) * 4.0 * scale * scale);
          VSS_CHECK(std::abs(center.value() - expectedCenter) <= 1.0e-12);
          VSS_CHECK(std::abs(spread.value() - expectedVariance) <=
                    1.0e-12 * expectedVariance);
        }
      }
    }
  }
  for (const Scalar degrees : {1.0, 2.0, 3.0, 4.0, 30.0}) {
    const auto student = studentT(degrees, 1.0, 2.0);
    const auto gaussian = normal(-1.0, 1.0);
    VSS_CHECK(student.hasValue() && gaussian.hasValue());
    if (!student || !gaussian) {
      continue;
    }
    const std::array<WeightedLaw, 2> terms{
        {{.law = student.value(), .weight = 0.25},
         {.law = gaussian.value(), .weight = 0.75}}};
    const auto law = mixture(terms, policy());
    VSS_CHECK(law.hasValue());
    if (!law) {
      continue;
    }
    const auto center = mean(law.value(), policy(), limits);
    const auto spread = variance(law.value(), policy(), limits);
    if (degrees <= 1.0) {
      VSS_CHECK(!center.hasValue() &&
                center.status().code() == ErrorCode::InvalidDomain);
    } else {
      VSS_CHECK(center.hasValue());
      if (center) {
        VSS_CHECK(std::abs(center.value() + 0.5) <= 1.0e-12);
      }
    }
    if (degrees <= 2.0) {
      VSS_CHECK(!spread.hasValue() &&
                spread.status().code() == ErrorCode::InvalidDomain);
    } else {
      VSS_CHECK(spread.hasValue());
      if (spread) {
        const Scalar expected =
            (0.25 * 4.0 * degrees / (degrees - 2.0)) + 0.75 + 0.75;
        VSS_CHECK(std::abs(spread.value() - expected) <= 1.0e-12 * expected);
      }
    }
  }
}

void empiricalCdfAndMixtureLogDensity() {
  const std::array<Scalar, 2> values{0.0, 2.0};
  const std::array<Scalar, 2> weights{1.0, 3.0};
  const auto valueView = ConstVectorView::create(values, values.size());
  const auto weightView = ConstVectorView::create(weights, weights.size());
  const auto empiricalLaw =
      empirical(valueView.value(), weightView.value(), {32U, 4096U, 256U});
  VSS_CHECK(empiricalLaw.hasValue());
  if (empiricalLaw) {
    VSS_CHECK(std::abs(empiricalCDF(empiricalLaw.value(), 0.0).value() - 0.25) <
              1.0e-15);
    const auto notEmpirical = empiricalCDF(normal(0.0, 1.0).value(), 0.0);
    VSS_CHECK(!notEmpirical.hasValue());
    VSS_CHECK(notEmpirical.status().code() == ErrorCode::InvalidDomain);
    VSS_CHECK(std::abs(empiricalCDF(empiricalLaw.value(), 1.0).value() - 0.25) <
              1.0e-15);
  }
  const auto normalLaw = normal(0.0, 1.0);
  VSS_CHECK(normalLaw.hasValue());
  if (normalLaw) {
    const std::array<WeightedLaw, 2> same{
        {{normalLaw.value(), 1.0}, {normalLaw.value(), 1.0}}};
    const auto mixed = mixture(same, policy());
    VSS_CHECK(mixed.hasValue());
    if (mixed) {
      const auto actual = mixtureLogPdf(mixed.value(), 0.0, policy());
      VSS_CHECK(actual.hasValue());
      if (actual) {
        VSS_CHECK(std::abs(actual.value() +
                           0.5 * std::log(2.0 * std::numbers::pi)) < 2.0e-12);
      }
    }
  }
}

void mixtureOwnershipAndLimits() {
  const auto owned = [] {
    const auto left = normal(-1.0, 1.0);
    const auto right = normal(2.0, 2.0);
    VSS_CHECK(left && right);
    const std::array<WeightedLaw, 2> terms{
        {{.law = left.value(), .weight = 1.0},
         {.law = right.value(), .weight = 3.0}}};
    return mixture(terms, policy());
  }();
  VSS_CHECK(owned);
  if (owned) {
    constexpr Scalar x = 0.5;
    const auto density = evaluate(owned.value(), x, policy());
    const Scalar normalizer = 1.0 / std::sqrt(2.0 * std::numbers::pi);
    const Scalar expected =
        0.25 * normalizer * std::exp(-0.5 * (x + 1.0) * (x + 1.0)) +
        0.75 * normalizer * 0.5 *
            std::exp(-0.5 * ((x - 2.0) / 2.0) * ((x - 2.0) / 2.0));
    VSS_CHECK(density);
    if (density) {
      VSS_CHECK(std::abs(density.value().density_or_mass - expected) < 2e-13);
      VSS_CHECK(std::abs(density.value().log_density_or_mass -
                         std::log(expected)) < 2e-12);
    }
  }

  const auto left = normal(-1.0, 1.0);
  const auto right = normal(2.0, 2.0);
  VSS_CHECK(left && right);
  if (!left || !right) {
    return;
  }
  const std::array<WeightedLaw, 2> terms{
      {{.law = left.value(), .weight = 1.0},
       {.law = right.value(), .weight = 3.0}}};
  constexpr std::size_t retainedBytes =
      2U * (sizeof(std::shared_ptr<const void>) + sizeof(Scalar));
  const auto exact = mixture(terms, policy(), {2U, retainedBytes, 2U});
  const auto elementCap = mixture(terms, policy(), {1U, retainedBytes, 2U});
  const auto byteCap = mixture(terms, policy(), {2U, retainedBytes - 1U, 2U});
  VSS_CHECK(exact);
  VSS_CHECK(!elementCap &&
            elementCap.status().code() == ErrorCode::ResourceLimit);
  VSS_CHECK(!byteCap && byteCap.status().code() == ErrorCode::ResourceLimit);
}

void truncatedNormalSharedNormalizer() {
  const auto base = normal(0.0, 1.0);
  VSS_CHECK(base);
  if (!base) {
    return;
  }
  const IntervalSupport interval{0.0, 1.0, true, true};
  const auto law = truncatedDistribution(base.value(), interval, policy());
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  const Scalar z = 0.5 * std::erf(1.0 / std::numbers::sqrt2);
  const Scalar phiZero = 1.0 / std::sqrt(2.0 * std::numbers::pi);
  const Scalar phiOne = phiZero * std::exp(-0.5);
  const auto at = evaluate(law.value(), 0.5, policy());
  const auto zeroth = rawMoment(law.value(), 0U, policy());
  const auto first = rawMoment(law.value(), 1U, policy());
  const auto second = rawMoment(law.value(), 2U, policy());
  const auto logMass = censoredLogProbability(base.value(), interval, policy());
  VSS_CHECK(at && zeroth && first && second && logMass);
  if (at && zeroth && first && second && logMass) {
    VSS_CHECK(std::abs(logMass.value() - std::log(z)) < 2e-12);
    VSS_CHECK(std::abs(at.value().density_or_mass -
                       phiZero * std::exp(-0.125) / z) < 2e-12);
    VSS_CHECK(std::abs(zeroth.value() - 1.0) < 2e-12);
    VSS_CHECK(std::abs(first.value() - (phiZero - phiOne) / z) < 2e-12);
    VSS_CHECK(std::abs(second.value() - (1.0 - phiOne / z)) < 2e-12);
  }
}

void convolutionDepthAndWorkLimits() {
  const auto base = normal(0.0, 1.0);
  const auto gammaLaw = gamma(2.0, 1.0);
  VSS_CHECK(base && gammaLaw);
  if (!base || !gammaLaw) {
    return;
  }
  const IntervalSupport full{-std::numeric_limits<Scalar>::infinity(),
                             std::numeric_limits<Scalar>::infinity(), true,
                             true};
  auto nested = base;
  for (Index depth = 1U; depth < 31U; ++depth) {
    auto next = truncatedDistribution(nested.value(), full, policy());
    VSS_CHECK(next);
    if (!next) {
      return;
    }
    nested = std::move(next);
  }
  // The retained child has depth 31, so the new convolution reaches 32.
  const std::array<Distribution, 2> atLimit{gammaLaw.value(), nested.value()};
  const auto accepted = finiteConvolution(atLimit, policy());
  VSS_CHECK(accepted);
  const auto deeper = truncatedDistribution(nested.value(), full, policy());
  VSS_CHECK(deeper);
  if (deeper) {
    const std::array<Distribution, 2> beyondLimit{gammaLaw.value(),
                                                  deeper.value()};
    const auto rejected = finiteConvolution(beyondLimit, policy());
    VSS_CHECK(!rejected &&
              rejected.status().code() == ErrorCode::ResourceLimit);
  }

  const auto first = bernoulli(0.25);
  const auto second = bernoulli(0.75);
  VSS_CHECK(first && second);
  if (!first || !second) {
    return;
  }
  const std::array<Distribution, 2> coins{first.value(), second.value()};
  // Two first-stage and four second-stage products consume six evaluations.
  const auto exact = finiteConvolution(coins, policy(), {16U, 4096U, 6U});
  const auto exhausted = finiteConvolution(coins, policy(), {16U, 4096U, 5U});
  VSS_CHECK(exact);
  VSS_CHECK(!exhausted &&
            exhausted.status().code() == ErrorCode::ResourceLimit);
}

void truncationUnresolvedPositiveMass() {
  const auto base = normal(0.0, 1.0);
  VSS_CHECK(base.hasValue());
  if (!base) {
    return;
  }
  // The interval has positive normal mass, but its endpoint log tails
  // currently round to the same value.
  const auto unresolved =
      truncatedDistribution(base.value(),
                            IntervalSupport{.lower = 0.0,
                                            .upper = 1.0e-20,
                                            .include_lower = true,
                                            .include_upper = true},
                            policy());
  VSS_CHECK(!unresolved.hasValue());
  VSS_CHECK(unresolved.status().code() == ErrorCode::NoConvergence);
}

void compositeBoundaryContracts() {
  const auto base = normal(0.0, 1.0);
  VSS_CHECK(base.hasValue());
  if (!base) {
    return;
  }
  // Retain each nested law so the depth cap is exercised independently of
  // source lifetime. The full-support interval has probability one.
  const IntervalSupport full{.lower = -std::numeric_limits<Scalar>::infinity(),
                             .upper = std::numeric_limits<Scalar>::infinity(),
                             .include_lower = true,
                             .include_upper = true};
  auto nested = base;
  for (Index depth = 1U; depth < 32U; ++depth) {
    auto next = truncatedDistribution(nested.value(), full, policy());
    VSS_CHECK(next.hasValue());
    if (!next) {
      return;
    }
    nested = std::move(next);
  }
  const auto overDepth = truncatedDistribution(nested.value(), full, policy());
  VSS_CHECK(!overDepth.hasValue());
  VSS_CHECK(overDepth.status().code() == ErrorCode::ResourceLimit);

  const auto finite = truncatedDistribution(
      base.value(), IntervalSupport{0.0, 1.0, true, true}, policy());
  VSS_CHECK(finite.hasValue());
  if (finite) {
    // Z = Phi(1)-Phi(0); integrate x and x² against the same normalizer.
    const Scalar z = 0.5 * std::erf(1.0 / std::numbers::sqrt2);
    const Scalar phi0 = 1.0 / std::sqrt(2.0 * std::numbers::pi);
    const Scalar phi1 = phi0 * std::exp(-0.5);
    const auto at = evaluate(finite.value(), 0.5, policy());
    const auto first = rawMoment(finite.value(), 1U, policy());
    const auto second = rawMoment(finite.value(), 2U, policy());
    VSS_CHECK(at.hasValue() && first.hasValue() && second.hasValue());
    if (at && first && second) {
      VSS_CHECK(std::abs(at.value().density_or_mass -
                         phi0 * std::exp(-0.125) / z) < 2.0e-10);
      VSS_CHECK(std::abs(first.value() - (phi0 - phi1) / z) < 2.0e-10);
      VSS_CHECK(std::abs(second.value() - (1.0 - phi1 / z)) < 2.0e-10);
    }
  }

  const std::array<Distribution, 0> noTerms{};
  const auto empty = finiteConvolution(noTerms, policy());
  VSS_CHECK(empty.hasValue());
  if (empty) {
    const auto atZero = evaluate(empty.value(), 0.0, policy());
    const auto outside = evaluate(empty.value(), 1.0, policy());
    const auto atoms = empty.value().finiteAtoms();
    VSS_CHECK(atZero.hasValue() && outside.hasValue());
    VSS_CHECK(atoms.locations.size() == 1U && atoms.masses.size() == 1U);
    if (atZero && outside && atoms.locations.size() == 1U &&
        atoms.masses.size() == 1U) {
      VSS_CHECK(atoms.locations[0] == 0.0 && atoms.masses[0] == 1.0);
      VSS_CHECK(atZero.value().density_or_mass == 1.0);
      VSS_CHECK(outside.value().density_or_mass == 0.0);
      VSS_CHECK(outside.value().cdf == 1.0);
    }
  }
  // Convolution has an explicit 32-term admission cap before evaluation.
  const auto tooManyTerms = [&]() {
    std::vector<Distribution> terms(33U, base.value());
    return finiteConvolution(terms, policy());
  }();
  VSS_CHECK(!tooManyTerms.hasValue());
  VSS_CHECK(tooManyTerms.status().code() == ErrorCode::ResourceLimit);

  // Distinct children must remain owned after the source array is destroyed.
  const auto owned = []() {
    auto left = normal(-1.0, 1.0);
    auto right = normal(2.0, 1.0);
    if (!left) {
      return left;
    }
    if (!right) {
      return right;
    }
    const std::array<WeightedLaw, 2> terms{
        {{left.value(), 0.25}, {right.value(), 0.75}}};
    return mixture(terms, policy());
  }();
  VSS_CHECK(owned.hasValue());
  if (owned) {
    const auto at = evaluate(owned.value(), 0.0, policy());
    VSS_CHECK(at.hasValue());
    if (at) {
      const Scalar expected = (0.25 * std::exp(-0.5) + 0.75 * std::exp(-2.0)) /
                              std::sqrt(2.0 * std::numbers::pi);
      VSS_CHECK(std::abs(at.value().density_or_mass - expected) < 1.0e-12);
    }
  }

  // A mixture retains one pointer and one scalar per component.
  const std::array<WeightedLaw, 2> byteTerms{
      {{base.value(), 1.0}, {base.value(), 1.0}}};
  constexpr std::size_t exactBytes =
      2U * (sizeof(std::shared_ptr<const void>) + sizeof(Scalar));
  const auto exact = mixture(byteTerms, policy(), {2U, exactBytes, 100U});
  const auto shortBytes =
      mixture(byteTerms, policy(), {2U, exactBytes - 1U, 100U});
  VSS_CHECK(exact.hasValue());
  VSS_CHECK(!shortBytes.hasValue());
  VSS_CHECK(shortBytes.status().code() == ErrorCode::ResourceLimit);

  const std::array<WeightedLaw, 2> terms{
      {{base.value(), 1.0}, {base.value(), 1.0}}};
  const auto tooFew = mixture(terms, policy(), {1U, 4096U, 100U});
  const auto tooSmall = mixture(terms, policy(), {2U, 1U, 100U});
  VSS_CHECK(!tooFew.hasValue() && !tooSmall.hasValue());
  VSS_CHECK(tooFew.status().code() == ErrorCode::ResourceLimit);
  VSS_CHECK(tooSmall.status().code() == ErrorCode::ResourceLimit);
}

void truncationAndIntervalLikelihoods() {
  const auto uniformLaw = uniform(0.0, 2.0);
  VSS_CHECK(uniformLaw.hasValue());
  if (uniformLaw) {
    const auto truncated = truncatedDistribution(
        uniformLaw.value(), IntervalSupport{0.0, 1.0, true, true}, policy());
    VSS_CHECK(truncated.hasValue());
    if (truncated) {
      const auto median = quantile(truncated.value(), 0.5, policy());
      const auto atHalf = evaluate(truncated.value(), 0.5, policy());
      const auto secondMoment = rawMoment(truncated.value(), 2U, policy());
      VSS_CHECK(truncated.value().family() == Family::truncated);
      VSS_CHECK(median.hasValue());
      VSS_CHECK(atHalf.hasValue());
      VSS_CHECK(secondMoment.hasValue());
      if (median && atHalf && secondMoment) {
        VSS_CHECK(std::abs(median.value() - 0.5) < 2.0e-10);
        VSS_CHECK(std::abs(atHalf.value().density_or_mass - 1.0) < 1.0e-14);
        VSS_CHECK(std::abs(secondMoment.value() - (1.0 / 3.0)) < 1.0e-11);
      }
    }
    const auto zeroMass = truncatedDistribution(
        uniformLaw.value(), IntervalSupport{3.0, 4.0, true, true}, policy());
    VSS_CHECK(!zeroMass.hasValue());
    VSS_CHECK(zeroMass.status().code() == ErrorCode::InvalidDomain);
    const auto limited = truncatedDistribution(
        uniformLaw.value(), IntervalSupport{0.0, 1.0, true, true}, policy(),
        Limits{0U, 0U, 0U});
    VSS_CHECK(!limited.hasValue());
    VSS_CHECK(limited.status().code() == ErrorCode::ResourceLimit);

    const auto rightUnbounded = truncatedDistribution(
        uniformLaw.value(),
        IntervalSupport{0.0, std::numeric_limits<Scalar>::infinity(), true,
                        false},
        policy());
    VSS_CHECK(rightUnbounded.hasValue());
    if (rightUnbounded) {
      const auto first = rawMoment(rightUnbounded.value(), 1U, policy());
      const auto second = rawMoment(rightUnbounded.value(), 2U, policy());
      VSS_CHECK(first.hasValue() && second.hasValue());
      if (first && second) {
        VSS_CHECK(std::abs(first.value() - 1.0) < 1.0e-13);
        VSS_CHECK(std::abs(second.value() - 4.0 / 3.0) < 1.0e-12);
      }
    }
  }

  const auto halfNormalBase =
      truncatedNormal(0.0, 1.0, 0.0, std::numeric_limits<Scalar>::infinity());
  VSS_CHECK(halfNormalBase.hasValue());
  if (halfNormalBase) {
    const auto noOpTruncation = truncatedDistribution(
        halfNormalBase.value(),
        IntervalSupport{-std::numeric_limits<Scalar>::infinity(),
                        std::numeric_limits<Scalar>::infinity(), true, true},
        policy());
    VSS_CHECK(noOpTruncation.hasValue());
    if (noOpTruncation) {
      const auto mean = rawMoment(noOpTruncation.value(), 1U, policy());
      VSS_CHECK(mean.hasValue());
      if (mean) {
        VSS_CHECK(std::abs(mean.value() - std::sqrt(2.0 / std::numbers::pi)) <
                  1.0e-12);
      }
    }
  }

  const std::array<Scalar, 3> atomValues{0.0, 1.0, 2.0};
  const std::array<Scalar, 3> atomWeights{1.0, 2.0, 1.0};
  const auto atomValueView =
      ConstVectorView::create(atomValues, atomValues.size());
  const auto atomWeightView =
      ConstVectorView::create(atomWeights, atomWeights.size());
  const auto empiricalLaw = empirical(
      atomValueView.value(), atomWeightView.value(), {32U, 4096U, 256U});
  if (empiricalLaw) {
    const auto atomTruncation = truncatedDistribution(
        empiricalLaw.value(), IntervalSupport{1.0, 2.0, true, false}, policy());
    VSS_CHECK(atomTruncation.hasValue());
    if (atomTruncation) {
      const auto atOne = evaluate(atomTruncation.value(), 1.0, policy());
      VSS_CHECK(atOne.hasValue());
      if (atOne) {
        VSS_CHECK(atOne.value().density_or_mass == 1.0);
        VSS_CHECK(atOne.value().cdf == 1.0);
      }
      VSS_CHECK(
          std::abs(rawMoment(atomTruncation.value(), 1U, policy()).value() -
                   1.0) < 1.0e-14);
    }
  }

  const auto coin = bernoulli(0.25);
  const auto normalLaw = normal(0.0, 1.0);
  VSS_CHECK(coin.hasValue() && normalLaw.hasValue());
  if (coin && normalLaw) {
    const auto atom = censoredLogProbability(
        coin.value(), IntervalSupport{1.0, 1.0, true, true}, policy());
    const auto halfNormal = censoredLogProbability(
        normalLaw.value(),
        IntervalSupport{-std::numeric_limits<Scalar>::infinity(), 0.0, false,
                        true},
        policy());
    const auto empty = censoredLogProbability(
        normalLaw.value(), IntervalSupport{1.0, 1.0, false, false}, policy());
    const auto bin = quantizedLikelihood(
        normalLaw.value(), IntervalSupport{-0.5, 0.5, true, true}, policy());
    const auto discreteAtomBin = quantizedLikelihood(
        coin.value(), IntervalSupport{1.0, 1.0, true, true}, policy());
    const auto discreteUpperBin = quantizedLikelihood(
        coin.value(), IntervalSupport{0.0, 1.0, false, true}, policy());
    const auto lowerOnly = quantizedLikelihood(
        coin.value(), IntervalSupport{0.0, 1.0, true, false}, policy());
    const auto upperOnly = censoredLogProbability(
        coin.value(), IntervalSupport{0.0, 1.0, false, true}, policy());
    VSS_CHECK(atom.hasValue() && halfNormal.hasValue() && empty.hasValue() &&
              bin.hasValue() && discreteAtomBin.hasValue() &&
              discreteUpperBin.hasValue());
    VSS_CHECK(lowerOnly.hasValue() && upperOnly.hasValue());
    if (atom && halfNormal && empty && bin && discreteAtomBin &&
        discreteUpperBin && lowerOnly && upperOnly) {
      VSS_CHECK(std::abs(atom.value() - std::log(0.25)) < 1.0e-14);
      VSS_CHECK(std::abs(halfNormal.value() - std::log(0.5)) < 1.0e-14);
      VSS_CHECK(std::abs(lowerOnly.value() - std::log(0.75)) < 1.0e-14);
      VSS_CHECK(std::abs(upperOnly.value() - std::log(0.25)) < 1.0e-14);
      VSS_CHECK(std::isinf(empty.value()) && empty.value() < 0.0);
      VSS_CHECK(std::abs(bin.value() -
                         std::log(std::erf(0.5 / std::numbers::sqrt2))) <
                2.0e-10);
      VSS_CHECK(std::abs(discreteAtomBin.value() - std::log(0.25)) < 1.0e-14);
      VSS_CHECK(std::abs(discreteUpperBin.value() - std::log(0.25)) < 1.0e-14);
    }
    const auto reversed = quantizedLikelihood(
        normalLaw.value(), IntervalSupport{2.0, 1.0, true, true}, policy());
    VSS_CHECK(!reversed.hasValue());
    VSS_CHECK(reversed.status().code() == ErrorCode::InvalidDomain);
  }
}
} // namespace

int main() {
  mixtureMomentGrid();
  publicSignatures();
  empiricalCdfAndMixtureLogDensity();
  mixtureOwnershipAndLimits();
  convolutionDepthAndWorkLimits();
  truncatedNormalSharedNormalizer();
  truncationAndIntervalLikelihoods();
  truncationUnresolvedPositiveMass();
  compositeBoundaryContracts();
}

// VSS-MATH-TRACEABILITY: C062 CASE-C062.empirical-cdf
// VSS-MATH-TRACEABILITY: C062 CASE-C062.mixture-logpdf
// VSS-MATH-TRACEABILITY: C062 CASE-C062.truncated-wrapper
// VSS-MATH-TRACEABILITY: C062 CASE-P09.truncation.mass
// VSS-MATH-TRACEABILITY: C062 CASE-P09.truncation.zero-mass
// VSS-MATH-TRACEABILITY: C062 CASE-P09.truncation.limit
// VSS-MATH-TRACEABILITY: C090 CASE-C090.censored-log-probability
// VSS-MATH-TRACEABILITY: C090 CASE-C090.quantized-likelihood

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.mixture.mean
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.mixture.variance
