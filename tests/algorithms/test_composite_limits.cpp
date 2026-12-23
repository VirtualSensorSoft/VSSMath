#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <vector>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/DistributionMoments.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr ProbabilityPolicy policy{
    {1e-13, 1e-13, 1000U, 10000U, std::nullopt}, 10000U, 2e-9};

void bernoulliSum() {
  const auto coin = bernoulli(0.5);
  VSS_CHECK(coin);
  if (!coin) {
    return;
  }
  const std::array<Distribution, 2> terms{coin.value(), coin.value()};
  const auto shortLaw = finiteConvolution(terms, policy);
  // Two first-stage and four second-stage atom products.
  const auto exact =
      finiteConvolution(terms, policy, {16U, 64U * sizeof(Scalar), 6U});
  const auto capped =
      finiteConvolution(terms, policy, {16U, 64U * sizeof(Scalar), 5U});
  VSS_CHECK(shortLaw && exact);
  VSS_CHECK(!capped && capped.status().code() == ErrorCode::ResourceLimit);
  if (!shortLaw || !exact) {
    return;
  }
  constexpr std::array<Scalar, 3> masses{0.25, 0.5, 0.25};
  constexpr std::array<Scalar, 3> cdfs{0.25, 0.75, 1.0};
  for (std::size_t i = 0; i < masses.size(); ++i) {
    for (const auto* law : {&shortLaw.value(), &exact.value()}) {
      const auto value = evaluate(*law, static_cast<Scalar>(i), policy);
      VSS_CHECK(value);
      if (value) {
        VSS_CHECK(value.value().density_or_mass == masses.at(i));
        VSS_CHECK(value.value().cdf == cdfs.at(i));
      }
    }
  }
}

void discreteMixture() {
  const auto make = [](Scalar x) {
    const std::array<Scalar, 1> values{x};
    const std::array<Scalar, 1> weights{1.0};
    const auto v = ConstVectorView::create(values, values.size());
    const auto w = ConstVectorView::create(weights, weights.size());
    return empirical(v.value(), w.value(), {4U, 4U * sizeof(Scalar), 10U});
  };
  const auto zero = make(0.0);
  const auto two = make(2.0);
  const auto continuous = normal(0.0, 1.0);
  VSS_CHECK(zero && two && continuous);
  if (!zero || !two || !continuous) {
    return;
  }
  const std::array<WeightedLaw, 3> terms{
      {{zero.value(), 1.0}, {two.value(), 3.0}, {continuous.value(), 0.0}}};
  const auto law = mixture(terms, policy);
  VSS_CHECK(law);
  if (law) {
    for (const Scalar x : {0.0, 2.0}) {
      const auto value = evaluate(law.value(), x, policy);
      VSS_CHECK(value);
      if (value) {
        VSS_CHECK(value.value().density_or_mass == (x == 0.0 ? 0.25 : 0.75));
        VSS_CHECK(value.value().cdf == (x == 0.0 ? 0.25 : 1.0));
      }
    }
  }
  auto incompatible = terms;
  incompatible.back().weight = 1.0;
  const auto invalid = mixture(incompatible, policy);
  VSS_CHECK(!invalid && invalid.status().code() == ErrorCode::InvalidDomain);
  const auto owned = [&]() {
    const std::array<WeightedLaw, 2> local{
        {{zero.value(), 1.0}, {two.value(), 3.0}}};
    return mixture(local, policy);
  }();
  VSS_CHECK(owned);
  if (owned) {
    const auto value = evaluate(owned.value(), 2.0, policy);
    VSS_CHECK(value && value.value().density_or_mass == 0.75);
  }
  constexpr std::size_t bytesPerTerm =
      sizeof(std::shared_ptr<const void>) + sizeof(Scalar);
  const std::array<WeightedLaw, 2> pair{{terms[0], terms[1]}};
  const auto exact = mixture(pair, policy, {2U, 2U * bytesPerTerm, 2U});
  const auto capped = mixture(pair, policy, {2U, 2U * bytesPerTerm - 1U, 2U});
  VSS_CHECK(exact);
  VSS_CHECK(!capped && capped.status().code() == ErrorCode::ResourceLimit);

  // The hard component cap is independent of the caller's larger limits.
  std::vector<WeightedLaw> maximum(1024U, {zero.value(), 1.0});
  const Limits large{1025U, 1025U * bytesPerTerm, 1025U};
  const auto full = mixture(maximum, policy, large);
  maximum.push_back({two.value(), 1.0});
  const auto over = mixture(maximum, policy, large);
  VSS_CHECK(full);
  VSS_CHECK(!over && over.status().code() == ErrorCode::ResourceLimit);
  if (full) {
    const auto atZero = evaluate(full.value(), 0.0, policy);
    VSS_CHECK(atZero &&
              std::abs(atZero.value().density_or_mass - 1.0) <= 1e-12);
  }
}
void quantileAndMomentBoundaries() {
  const auto binomialLaw = binomial(2U, 0.5);
  VSS_CHECK(binomialLaw);
  if (binomialLaw) {
    for (const Scalar boundary : {0.25, 0.75}) {
      const auto below =
          quantile(binomialLaw.value(), std::nextafter(boundary, 0.0), policy);
      const auto at = quantile(binomialLaw.value(), boundary, policy);
      const auto above =
          quantile(binomialLaw.value(), std::nextafter(boundary, 1.0), policy);
      const Scalar atom = boundary == 0.25 ? 0.0 : 1.0;
      VSS_CHECK(below && below.value() == atom);
      VSS_CHECK(at && at.value() == atom);
      VSS_CHECK(above && above.value() == atom + 1.0);
    }
    const auto lower = quantile(binomialLaw.value(), 0.0, policy);
    const auto upper = quantile(binomialLaw.value(), 1.0, policy);
    VSS_CHECK(lower && lower.value() == 0.0);
    VSS_CHECK(upper && upper.value() == 2.0);
  }
  const auto gaussian = normal(2.0, 3.0);
  const auto student = studentT(2.0, 0.0, 1.0);
  const auto logNormal = lognormal(0.0, 40.0);
  VSS_CHECK(gaussian && student && logNormal);
  if (gaussian && student && logNormal) {
    const auto zeroth = rawMoment(gaussian.value(), 0U, policy);
    const auto second = rawMoment(gaussian.value(), 2U, policy);
    const auto absent = rawMoment(student.value(), 2U, policy);
    const auto overflow = rawMoment(logNormal.value(), 2U, policy);
    VSS_CHECK(zeroth && zeroth.value() == 1.0);
    VSS_CHECK(second && std::abs(second.value() - 13.0) <= 1e-12);
    VSS_CHECK(!absent && absent.status().code() == ErrorCode::InvalidDomain);
    VSS_CHECK(!overflow &&
              overflow.status().code() == ErrorCode::NonFiniteResult);
    const auto other = normal(-4.0, 1.0);
    VSS_CHECK(other);
    if (other) {
      const std::array<WeightedLaw, 2> terms{
          {{gaussian.value(), 1.0}, {other.value(), 1.0}}};
      const auto mixed = mixture(terms, policy);
      VSS_CHECK(mixed);
      if (mixed) {
        auto limited = policy;
        limited.iteration.max_evaluations = 1U;
        const auto inverted = quantile(mixed.value(), 0.01, limited);
        VSS_CHECK(!inverted &&
                  inverted.status().code() == ErrorCode::NoConvergence);
      }
    }
  }
}
} // namespace

int main() {
  bernoulliSum();
  discreteMixture();
  quantileAndMomentBoundaries();
}
