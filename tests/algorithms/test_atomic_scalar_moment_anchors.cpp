#include "Test.hpp"

#include <array>
#include <cmath>
#include <optional>
#include <span>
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

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};
constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 100U};

void empiricalPointMoments() {
  constexpr std::array<Scalar, 1> observations{3.0};
  constexpr std::array<Scalar, 1> masses{1.0};
  const auto values =
      ConstVectorView::create(observations, observations.size());
  const auto weights = ConstVectorView::create(masses, masses.size());
  VSS_CHECK(values && weights);
  if (!values || !weights) {
    return;
  }
  const auto law = empirical(values.value(), weights.value(), limits);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  const auto center = mean(law.value(), policy, limits);
  const auto spread = variance(law.value(), policy, limits);
  VSS_CHECK(center && center.value() == 3.0);
  VSS_CHECK(spread && spread.value() == 0.0);
}

void empiricalVariance() {
  constexpr std::array<Scalar, 2> observations{0.0, 2.0};
  constexpr std::array<Scalar, 2> masses{1.0, 3.0};
  const auto values =
      ConstVectorView::create(observations, observations.size());
  const auto weights = ConstVectorView::create(masses, masses.size());
  VSS_CHECK(values && weights);
  if (!values || !weights) {
    return;
  }
  const auto law = empirical(values.value(), weights.value(), limits);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  const auto center = mean(law.value(), policy, limits);
  const auto spread = variance(law.value(), policy, limits);
  VSS_CHECK(center && center.value() == 1.5);
  VSS_CHECK(spread);
  if (spread) {
    // The centered second moment is (1/4)*(3/2)^2 + (3/4)*(1/2)^2.
    VSS_CHECK(std::abs(spread.value() - 0.75) <= 1.0e-14);
  }
}

void mixtureMoments() {
  constexpr std::array<Scalar, 2> observations{0.0, 2.0};
  constexpr std::array<Scalar, 1> unitMass{1.0};
  const auto zero = ConstVectorView::create(
      std::span<const Scalar>{observations}.first(1U), 1U);
  const auto two = ConstVectorView::create(
      std::span<const Scalar>{observations}.last(1U), 1U);
  const auto weight = ConstVectorView::create(unitMass, unitMass.size());
  VSS_CHECK(zero && two && weight);
  if (!zero || !two || !weight) {
    return;
  }
  const auto left = empirical(zero.value(), weight.value(), limits);
  const auto right = empirical(two.value(), weight.value(), limits);
  VSS_CHECK(left && right);
  if (!left || !right) {
    return;
  }
  const std::array<WeightedLaw, 2> components{
      {{.law = left.value(), .weight = 0.25},
       {.law = right.value(), .weight = 0.75}}};
  const auto law = mixture(components, policy, limits);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  const auto center = mean(law.value(), policy, limits);
  const auto spread = variance(law.value(), policy, limits);
  VSS_CHECK(center && spread);
  if (center && spread) {
    VSS_CHECK(std::abs(center.value() - 1.5) <= 1.0e-14);
    VSS_CHECK(std::abs(spread.value() - 0.75) <= 1.0e-14);
  }
}

void pointAndConvolutionMoments() {
  constexpr std::array<Scalar, 1> atom{3.0};
  constexpr std::array<Scalar, 1> mass{1.0};
  const auto value = ConstVectorView::create(atom, atom.size());
  const auto weight = ConstVectorView::create(mass, mass.size());
  VSS_CHECK(value && weight);
  if (value && weight) {
    const auto law = empirical(value.value(), weight.value(), limits);
    VSS_CHECK(law);
    if (law) {
      const auto center = mean(law.value(), policy, limits);
      const auto spread = variance(law.value(), policy, limits);
      VSS_CHECK(center && center.value() == 3.0);
      VSS_CHECK(spread && spread.value() == 0.0);
    }
  }

  const auto normalLaw = normal(0.0, 1.0);
  VSS_CHECK(normalLaw);
  if (normalLaw) {
    const std::array<Distribution, 2> independent{normalLaw.value(),
                                                  normalLaw.value()};
    const auto law = finiteConvolution(independent, policy);
    VSS_CHECK(law);
    if (law) {
      const auto center = mean(law.value(), policy, limits);
      const auto spread = variance(law.value(), policy, limits);
      VSS_CHECK(center && center.value() == 0.0);
      VSS_CHECK(spread && std::abs(spread.value() - 2.0) <= 1.0e-14);
    }
  }

  const auto student = studentT(1.5, 0.0, 1.0);
  VSS_CHECK(student);
  if (student) {
    const auto spread = variance(student.value(), policy, limits);
    VSS_CHECK(!spread && spread.status().code() == ErrorCode::InvalidDomain);
  }
}

} // namespace

int main() {
  empiricalPointMoments();
  empiricalVariance();
  mixtureMoments();
  pointAndConvolutionMoments();
}
