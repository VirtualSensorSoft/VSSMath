#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <utility>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/VectorView.hpp>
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
    .elements = 4096U, .bytes = 1048576U, .evaluations = 10000U};
constexpr std::array<Scalar, 4> weights{0.0, 0.25, 1.0, 4.0};

void near(Scalar actual, Scalar expected) {
  VSS_CHECK(std::abs(actual - expected) <=
            2e-13 + (2e-12 * std::abs(expected)));
}

Scalar normalCdf(Scalar x) { return 0.5 * std::erfc(-x / std::numbers::sqrt2); }

void continuousGrid() {
  for (const Scalar leftMean : {-40.0, 0.0, 40.0}) {
    for (const Scalar rightMean : {-40.0, 0.0, 40.0}) {
      for (const Scalar leftScale : {0.25, 1.0, 4.0}) {
        for (const Scalar rightScale : {0.25, 1.0, 4.0}) {
          const auto left = normal(leftMean, leftScale);
          const auto right = normal(rightMean, rightScale);
          VSS_CHECK(left && right);
          if (!left || !right) {
            continue;
          }
          for (const Scalar a : weights) {
            for (const Scalar b : weights) {
              const std::array<WeightedLaw, 2> terms{
                  {{.law = left.value(), .weight = a},
                   {.law = right.value(), .weight = b}}};
              const auto law = mixture(terms, policy, limits);
              if (a + b == 0.0) {
                VSS_CHECK(!law &&
                          law.status().code() == ErrorCode::InvalidDomain);
                continue;
              }
              VSS_CHECK(law);
              if (!law) {
                continue;
              }
              VSS_CHECK(law.value().family() == Family::mixture);
              VSS_CHECK(law.value().measure() == Measure::real_density);
              const auto value = evaluate(law.value(), leftMean, policy);
              VSS_CHECK(value);
              if (value) {
                const Scalar z = (leftMean - rightMean) / rightScale;
                const Scalar expected = (0.5 * a + b * normalCdf(z)) / (a + b);
                near(value.value().cdf, expected);
                near(value.value().survival, 1.0 - expected);
              }
            }
          }
        }
      }
    }
  }
}

void integerGrid() {
  for (const Scalar p : {0.0, 0.25, 0.5, 0.75, 1.0}) {
    for (const Scalar q : {0.0, 0.25, 0.5, 0.75, 1.0}) {
      const auto left = bernoulli(p);
      const auto right = bernoulli(q);
      VSS_CHECK(left && right);
      if (!left || !right) {
        continue;
      }
      for (const Scalar a : weights) {
        for (const Scalar b : weights) {
          const std::array<WeightedLaw, 2> terms{
              {{.law = left.value(), .weight = a},
               {.law = right.value(), .weight = b}}};
          const auto law = mixture(terms, policy);
          if (a + b == 0.0) {
            VSS_CHECK(!law && law.status().code() == ErrorCode::InvalidDomain);
            continue;
          }
          VSS_CHECK(law);
          if (!law) {
            continue;
          }
          VSS_CHECK(law.value().measure() == Measure::integer_mass);
          const auto value = evaluate(law.value(), 0.0, policy);
          VSS_CHECK(value);
          if (value) {
            near(value.value().density_or_mass,
                 (a * (1.0 - p) + b * (1.0 - q)) / (a + b));
          }
        }
      }
    }
  }
}

void atomicIntervalsAndMeasures() {
  constexpr std::array<Scalar, 4> points{0.0, 0.0, 1.0, 2.0};
  constexpr std::array<Scalar, 4> masses{1.0, 1.0, 2.0, 4.0};
  const auto pointView = ConstVectorView::create(points, points.size());
  const auto massView = ConstVectorView::create(masses, masses.size());
  VSS_CHECK(pointView && massView);
  if (!pointView || !massView) {
    return;
  }
  const auto atoms = empirical(pointView.value(), massView.value(), limits);
  const auto coin = bernoulli(0.5);
  const auto gaussian = normal(0.0, 1.0);
  VSS_CHECK(atoms && coin && gaussian);
  if (!atoms || !coin || !gaussian) {
    return;
  }
  const std::array<Distribution, 3> laws{atoms.value(), coin.value(),
                                         gaussian.value()};
  for (const Distribution& left : laws) {
    for (const Distribution& right : laws) {
      const std::array<WeightedLaw, 2> terms{
          {{.law = left, .weight = 1.0}, {.law = right, .weight = 1.0}}};
      const auto both = mixture(terms, policy);
      if (left.measure() == right.measure()) {
        VSS_CHECK(both);
      } else {
        VSS_CHECK(!both && both.status().code() == ErrorCode::InvalidDomain);
      }
      auto ignored = terms;
      ignored[1].weight = 0.0;
      const auto one = mixture(ignored, policy);
      VSS_CHECK(one && one.value().measure() == left.measure());
      ignored[0].weight = 0.0;
      ignored[1].weight = 1.0;
      const auto other = mixture(ignored, policy);
      VSS_CHECK(other && other.value().measure() == right.measure());
    }
  }
  for (const bool lower : {false, true}) {
    for (const bool upper : {false, true}) {
      const auto truncated = truncatedDistribution(atoms.value(),
                                                   {.lower = 0.0,
                                                    .upper = 2.0,
                                                    .include_lower = lower,
                                                    .include_upper = upper},
                                                   policy, limits);
      VSS_CHECK(truncated);
      if (!truncated) {
        continue;
      }
      const std::array<WeightedLaw, 2> terms{
          {{.law = atoms.value(), .weight = 1.0},
           {.law = truncated.value(), .weight = 3.0}}};
      const auto law = mixture(terms, policy);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      const Scalar retained = (lower ? 2.0 : 0.0) + 2.0 + (upper ? 4.0 : 0.0);
      for (const Scalar x : {0.0, 1.0, 2.0}) {
        const Scalar raw = x == 2.0 ? 4.0 : 2.0;
        const bool included = x == 1.0 || (x == 0.0 ? lower : upper);
        const Scalar expected =
            (0.25 * raw / 8.0) + (included ? (0.75 * raw / retained) : 0.0);
        const auto value = evaluate(law.value(), x, policy);
        VSS_CHECK(value);
        if (value) {
          near(value.value().density_or_mass, expected);
        }
      }
    }
  }
}

void separatedComponents() {
  const auto left = normal(0.0, 1.0);
  const auto right = normal(40.0, 1.0);
  VSS_CHECK(left && right);
  const std::array<WeightedLaw, 2> terms{
      {{.law = left.value(), .weight = 1.0},
       {.law = right.value(), .weight = 1.0e-300}}};
  const auto law = mixture(terms, policy);
  VSS_CHECK(law);
  const auto value = evaluate(law.value(), 40.0, policy);
  VSS_CHECK(value);
  const Scalar expected =
      std::log(1.0e-300) - (0.5 * std::log(2.0 * std::numbers::pi));
  VSS_CHECK(std::abs(value.value().log_density_or_mass - expected) < 1.0e-10);
}

void invalidAndLimits() {
  const auto law = normal(0.0, 1.0);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  const std::array<WeightedLaw, 0> empty{};
  const auto noTerms = mixture(empty, policy);
  VSS_CHECK(!noTerms && noTerms.status().code() == ErrorCode::InvalidExtent);
  for (const Scalar invalid : {-1.0, -std::numeric_limits<Scalar>::infinity(),
                               std::numeric_limits<Scalar>::infinity(),
                               std::numeric_limits<Scalar>::quiet_NaN()}) {
    for (const bool first : {false, true}) {
      std::array<WeightedLaw, 2> terms{{{.law = law.value(), .weight = 1.0},
                                        {.law = law.value(), .weight = 1.0}}};
      if (first) {
        terms[0].weight = invalid;
      } else {
        terms[1].weight = invalid;
      }
      const auto result = mixture(terms, policy);
      VSS_CHECK(!result && result.status().code() == ErrorCode::InvalidDomain);
    }
  }
  std::array<WeightedLaw, 2> pair{{{.law = law.value(), .weight = 1.0},
                                   {.law = law.value(), .weight = 1.0}}};
  constexpr std::size_t bytesPerTerm =
      sizeof(std::shared_ptr<const void>) + sizeof(Scalar);
  const auto exact = mixture(
      pair, policy,
      {.elements = 2U, .bytes = (2U * bytesPerTerm), .evaluations = 2U});
  VSS_CHECK(exact);
  for (const Limits cap :
       {Limits{.elements = 1U, .bytes = (2U * bytesPerTerm), .evaluations = 2U},
        Limits{.elements = 2U,
               .bytes = ((2U * bytesPerTerm) - 1U),
               .evaluations = 2U},
        Limits{
            .elements = 2U, .bytes = (2U * bytesPerTerm), .evaluations = 1U}}) {
    const auto rejected = mixture(pair, policy, cap);
    VSS_CHECK(!rejected &&
              rejected.status().code() == ErrorCode::ResourceLimit);
  }
  const Scalar max = std::numeric_limits<Scalar>::max();
  pair[0].weight = max;
  pair[1].weight = max;
  const auto large = mixture(pair, policy);
  VSS_CHECK(large);
  pair[0].weight = std::numeric_limits<Scalar>::denorm_min();
  const auto underflow = mixture(pair, policy);
  VSS_CHECK(!underflow &&
            underflow.status().code() == ErrorCode::NonFiniteResult);

  const std::array<WeightedLaw, 3> tiny{
      {{.law = law.value(),
        .weight = std::numeric_limits<Scalar>::denorm_min()},
       {.law = law.value(), .weight = 1.0},
       {.law = law.value(), .weight = 1.0}}};
  const auto roundedAway = mixture(tiny, policy);
  VSS_CHECK(!roundedAway &&
            roundedAway.status().code() == ErrorCode::NonFiniteResult);

  auto nested = law;
  for (std::size_t depth = 1; depth < 32; ++depth) {
    const std::array<WeightedLaw, 1> term{
        {{.law = nested.value(), .weight = 1.0}}};
    auto next = mixture(term, policy);
    VSS_CHECK(next);
    if (!next) {
      return;
    }
    nested = std::move(next);
  }
  const std::array<WeightedLaw, 1> term{
      {{.law = nested.value(), .weight = 1.0}}};
  const auto tooDeep = mixture(term, policy);
  VSS_CHECK(!tooDeep && tooDeep.status().code() == ErrorCode::ResourceLimit);
}
} // namespace

int main() {
  continuousGrid();
  integerGrid();
  atomicIntervalsAndMeasures();
  separatedComponents();
  invalidAndLimits();
}
