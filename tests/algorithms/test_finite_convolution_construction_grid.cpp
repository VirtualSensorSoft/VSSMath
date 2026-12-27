#include "Test.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/probability/Composite.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1e-13,
                                                 .rel = 1e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2e-9};
constexpr Limits limits{
    .elements = 8192U, .bytes = 1048576U, .evaluations = 100000U};
constexpr std::array<Scalar, 3> scales{0.25, 1.0, 4.0};
constexpr std::array<Scalar, 4> probabilities{0.0, 0.25, 0.5, 1.0};
constexpr std::array<Scalar, 5> shapes{0.25, 1.0, 2.0, 16.0, 64.0};
constexpr std::array<Scalar, 6> rates{0.0, 1.0, 2.0, 8.0, 15.0, 1000.0};

void constructed(const Result<Distribution>& left,
                 const Result<Distribution>& right, Measure measure,
                 Family family = Family::finite_convolution) {
  VSS_CHECK(left && right);
  const std::array<Distribution, 2> terms{left.value(), right.value()};
  const auto sum = finiteConvolution(terms, policy, limits);
  VSS_CHECK(sum && sum.value().measure() == measure &&
            sum.value().family() == family);
  const std::array<Distribution, 2> reverse{right.value(), left.value()};
  const auto reversed = finiteConvolution(reverse, policy, limits);
  VSS_CHECK(reversed && reversed.value().measure() == measure &&
            reversed.value().family() == family);
}

void closuresAndFiniteMasses() {
  for (const Scalar leftMean : {-2.0, 0.0, 3.0}) {
    for (const Scalar rightMean : {-2.0, 0.0, 3.0}) {
      for (const Scalar leftScale : scales) {
        for (const Scalar rightScale : scales) {
          constructed(normal(leftMean, leftScale),
                      normal(rightMean, rightScale), Measure::real_density,
                      Family::normal);
        }
      }
    }
  }
  for (const Scalar p : probabilities) {
    for (const Scalar q : probabilities) {
      constructed(bernoulli(p), bernoulli(q), Measure::atom_mass);
      for (const std::uint64_t trials : {0U, 1U, 2U, 16U, 64U}) {
        for (const std::uint64_t other : {0U, 1U, 2U, 16U, 64U}) {
          constructed(binomial(trials, p), binomial(other, q),
                      p == q ? Measure::integer_mass : Measure::atom_mass,
                      p == q ? Family::binomial : Family::finite_convolution);
        }
      }
    }
  }
  for (const Scalar p : {0.1, 0.25, 0.5, 1.0}) {
    for (const Scalar a : {0.5, 1.0, 2.0, 8.0}) {
      for (const Scalar b : {0.5, 1.0, 2.0, 8.0}) {
        constructed(negativeBinomial(a, p), negativeBinomial(b, p),
                    Measure::integer_mass, Family::negative_binomial);
      }
    }
  }
  for (const Scalar a : rates) {
    for (const Scalar b : rates) {
      constructed(poisson(a), poisson(b), Measure::integer_mass,
                  Family::poisson);
    }
  }
  for (const Scalar scale : scales) {
    for (const Scalar a : shapes) {
      for (const Scalar b : shapes) {
        constructed(gamma(a, scale), gamma(b, scale), Measure::real_density,
                    Family::gamma);
      }
    }
  }
  for (const Scalar a : shapes) {
    for (const Scalar b : shapes) {
      constructed(chiSquare(a), chiSquare(b), Measure::real_density,
                  Family::gamma);
      constructed(chiSquare(a), gamma(b, 2.0), Measure::real_density,
                  Family::gamma);
    }
  }
}

void mixedAndContinuous() {
  for (const Scalar mean : {-2.0, 0.0, 3.0}) {
    for (const Scalar scale : scales) {
      const auto gaussian = normal(mean, scale);
      for (const Scalar p : probabilities) {
        constructed(gaussian, bernoulli(p), Measure::real_density);
        for (const std::uint64_t trials : {0U, 1U, 2U, 16U, 64U}) {
          constructed(gaussian, binomial(trials, p), Measure::real_density);
        }
      }
      for (const Scalar rate : rates) {
        constructed(gaussian, poisson(rate), Measure::real_density);
      }
      for (const Scalar lower : {-2.0, 0.0, 3.0}) {
        for (const Scalar width : scales) {
          constructed(gaussian, uniform(lower, lower + width),
                      Measure::real_density);
        }
      }
    }
  }
  for (const Scalar lower : {-2.0, 0.0, 3.0}) {
    for (const Scalar other : {-2.0, 0.0, 3.0}) {
      for (const Scalar width : scales) {
        for (const Scalar otherWidth : scales) {
          constructed(uniform(lower, lower + width),
                      uniform(other, other + otherWidth),
                      Measure::real_density);
        }
      }
    }
  }
  for (const Scalar a : shapes) {
    for (const Scalar scale : scales) {
      for (const Scalar rate : rates) {
        constructed(gamma(a, scale), poisson(rate), Measure::real_density);
      }
    }
    for (const Scalar b : {0.25, 1.0, 2.0, 16.0}) {
      constructed(beta(1.0, b), gamma(a, 1.0), Measure::real_density);
    }
  }
}

void nestedAndBoundaries() {
  const auto gaussian = normal(0.0, 1.0);
  const auto bounded = uniform(-1.0, 1.0);
  VSS_CHECK(gaussian && bounded);
  const std::array<Distribution, 2> innerTerms{gaussian.value(),
                                               bounded.value()};
  const auto inner = finiteConvolution(innerTerms, policy, limits);
  VSS_CHECK(inner);
  const auto conditioned = truncatedDistribution(inner.value(),
                                                 {.lower = -1.0,
                                                  .upper = 2.0,
                                                  .include_lower = true,
                                                  .include_upper = true},
                                                 policy, limits);
  VSS_CHECK(conditioned);
  constructed(conditioned, gamma(0.75, 1.0), Measure::real_density);
  constructed(conditioned, poisson(1.0), Measure::real_density);

  const std::array<Distribution, 0> none{};
  const auto empty = finiteConvolution(none, policy, limits);
  VSS_CHECK(empty && empty.value().measure() == Measure::atom_mass);
  auto invalidPolicy = policy;
  invalidPolicy.iteration.abs = 0.0;
  const auto badTolerance = finiteConvolution(none, invalidPolicy, limits);
  VSS_CHECK(!badTolerance &&
            badTolerance.status().code() == ErrorCode::InvalidTolerance);
  auto noWork = limits;
  noWork.evaluations = 0U;
  const auto denied = finiteConvolution(innerTerms, policy, noWork);
  VSS_CHECK(!denied && denied.status().code() == ErrorCode::InvalidDomain);
  auto noStorage = limits;
  noStorage.elements = 1U;
  const auto capped = finiteConvolution(innerTerms, policy, noStorage);
  VSS_CHECK(!capped && capped.status().code() == ErrorCode::ResourceLimit);

  const Scalar max = std::numeric_limits<Scalar>::max();
  const auto huge = normal(max, 1.0);
  VSS_CHECK(huge);
  const std::array<Distribution, 2> overflowTerms{huge.value(), huge.value()};
  const auto overflow = finiteConvolution(overflowTerms, policy, limits);
  VSS_CHECK(!overflow &&
            overflow.status().code() == ErrorCode::NonFiniteResult);
  for (const Scalar invalidScale : {0.0, -1.0}) {
    const auto badNormal = normal(0.0, invalidScale);
    const auto badGamma = gamma(1.0, invalidScale);
    VSS_CHECK(!badNormal &&
              badNormal.status().code() == ErrorCode::InvalidDomain);
    VSS_CHECK(!badGamma &&
              badGamma.status().code() == ErrorCode::InvalidDomain);
  }
  const auto reversed = uniform(1.0, -1.0);
  const auto badProbability = bernoulli(1.01);
  VSS_CHECK(!reversed && reversed.status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(!badProbability &&
            badProbability.status().code() == ErrorCode::InvalidDomain);
  for (const Scalar invalidShape : {-1.0, 0.0}) {
    const auto badShape = beta(invalidShape, 1.0);
    const auto badSuccesses = negativeBinomial(invalidShape, 0.5);
    VSS_CHECK(!badShape &&
              badShape.status().code() == ErrorCode::InvalidDomain);
    VSS_CHECK(!badSuccesses &&
              badSuccesses.status().code() == ErrorCode::InvalidDomain);
  }
  const auto negativeRate = poisson(-1.0);
  const auto zeroProbability = negativeBinomial(1.0, 0.0);
  const auto nonfinite = normal(0.0, std::numeric_limits<Scalar>::infinity());
  VSS_CHECK(!negativeRate &&
            negativeRate.status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(!zeroProbability &&
            zeroProbability.status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(!nonfinite &&
            nonfinite.status().code() == ErrorCode::NonFiniteInput);
}
} // namespace

int main() {
  closuresAndFiniteMasses();
  mixedAndContinuous();
  nestedAndBoundaries();
}
