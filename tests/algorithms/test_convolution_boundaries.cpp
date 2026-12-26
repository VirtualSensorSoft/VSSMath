#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;
constexpr Limits limits{.elements = 4096U,
                        .bytes = std::size_t{1024U} * 1024U,
                        .evaluations = 100000U};
constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};

Scalar cdf(Scalar x) { return 0.5 * std::erfc(-x / std::numbers::sqrt2); }
Scalar survival(Scalar x) { return 0.5 * std::erfc(x / std::numbers::sqrt2); }

void mixedConvolutionLogTails() {
  const auto gaussian = normal(0.0, 1.0);
  const auto coin = bernoulli(0.25);
  VSS_CHECK(gaussian && coin);
  if (!gaussian || !coin) {
    return;
  }
  const std::array<Distribution, 2> terms{gaussian.value(), coin.value()};
  const auto law = finiteConvolution(terms, policy, limits);
  VSS_CHECK(law);
  if (!law) {
    return;
  }

  struct Reference {
    Scalar x;
    Scalar logDensity;
    Scalar logCdf;
    Scalar logSurvival;
  };
  // 100-decimal-digit references from log(3*f(x)/4 + f(x-1)/4),
  // with f the standard normal density, CDF or survival.
  constexpr std::array<Reference, 9> references{{
      {.x = -80.0,
       .logDensity = -3201.206620605656454,
       .logCdf = -3205.588803429342174,
       .logSurvival = 0.0},
      {.x = -40.0,
       .logDensity = -801.2066206056564537,
       .logCdf = -804.8961240862055691,
       .logSurvival = 0.0},
      {.x = -8.0,
       .logDensity = -33.20655278516664487,
       .logCdf = -35.30105876183986595,
       .logSurvival = -4.666002577805327641e-16},
      {.x = -1.0,
       .logDensity = -1.634879907525933348,
       .logCdf = -2.082013057709794023,
       .logSurvival = -0.1331645724091564857},
      {.x = 0.0,
       .logDensity = -1.02248662016172218,
       .logCdf = -0.8802871750431276686,
       .logSurvival = -0.5355689190072658198},
      {.x = 1.0,
       .logDensity = -1.268640708091867149,
       .logCdf = -0.2797025807087531535,
       .logSurvival = -1.41062213443297537},
      {.x = 2.0,
       .logDensity = -2.292774316287244361,
       .logCdf = -0.0583989137649815081,
       .logSurvival = -2.869515348776096974},
      {.x = 8.0,
       .logDensity = -26.80357501625374639,
       .logCdf = -3.204197080145804693e-13,
       .logSurvival = -28.7691446709511018},
      {.x = 40.0,
       .logDensity = -762.8052328943245633,
       .logCdf = 0.0,
       .logSurvival = -766.469450925497435},
  }};
  for (const auto& reference : references) {
    const auto value = evaluate(law.value(), reference.x, policy);
    VSS_CHECK(value);
    if (!value) {
      continue;
    }
    VSS_CHECK(std::abs(value.value().log_density_or_mass -
                       reference.logDensity) < 2e-9);
    VSS_CHECK(std::abs(value.value().log_tails.log_cdf - reference.logCdf) <
              2e-9);
    VSS_CHECK(std::abs(value.value().log_tails.log_survival -
                       reference.logSurvival) < 2e-9);
    const auto matches = [](Scalar actual, Scalar logExpected) {
      const Scalar expected = std::exp(logExpected);
      return std::abs(actual - expected) <=
             (2e-11 * expected) +
                 (8.0 * std::numeric_limits<Scalar>::denorm_min());
    };
    VSS_CHECK(matches(value.value().density_or_mass, reference.logDensity));
    VSS_CHECK(matches(value.value().cdf, reference.logCdf));
    VSS_CHECK(matches(value.value().survival, reference.logSurvival));
  }
}
void emptySum() {
  const std::array<Distribution, 0> terms{};
  const auto law = finiteConvolution(terms, policy, limits);
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  VSS_CHECK(law.value().measure() == Measure::atom_mass);
  for (const Scalar x : {-1.0, 0.0, 1.0}) {
    const auto at = evaluate(law.value(), x, policy);
    VSS_CHECK(at.hasValue());
    if (at) {
      VSS_CHECK(at.value().density_or_mass == (x == 0.0 ? 1.0 : 0.0));
      VSS_CHECK(at.value().cdf == (x < 0.0 ? 0.0 : 1.0));
      VSS_CHECK(at.value().survival == (x < 0.0 ? 1.0 : 0.0));
    }
  }
}
template <std::size_t... I>
auto repeated(const Distribution& law, std::index_sequence<I...> /*indices*/) {
  return std::array<Distribution, sizeof...(I)>{((void)I, law)...};
}
void limitsAndMixedSum() {
  const auto gaussian = normal(0.0, 1.0);
  const auto coin = bernoulli(0.5);
  VSS_CHECK(gaussian.hasValue() && coin.hasValue());
  if (!gaussian || !coin) {
    return;
  }
  const auto maximum =
      repeated(gaussian.value(), std::make_index_sequence<32U>{});
  const auto excessive =
      repeated(gaussian.value(), std::make_index_sequence<33U>{});
  VSS_CHECK(finiteConvolution(maximum, policy, limits).hasValue());
  const auto rejected = finiteConvolution(excessive, policy, limits);
  VSS_CHECK(!rejected.hasValue() &&
            rejected.status().code() == ErrorCode::ResourceLimit);
  const std::array<Distribution, 2> terms{gaussian.value(), coin.value()};
  const auto mixed = finiteConvolution(terms, policy, limits);
  VSS_CHECK(mixed.hasValue());
  if (!mixed) {
    return;
  }
  for (const Scalar x : {-4.0, -1.0, 0.0, 0.5, 1.0, 3.0, 5.0}) {
    const auto at = evaluate(mixed.value(), x, policy);
    VSS_CHECK(at.hasValue());
    if (at) {
      VSS_CHECK(std::abs(at.value().cdf - (0.5 * (cdf(x) + cdf(x - 1.0)))) <
                2.0e-12);
      VSS_CHECK(std::abs(at.value().survival -
                         (0.5 * (survival(x) + survival(x - 1.0)))) < 2.0e-12);
    }
  }
}
} // namespace
int main() {
  emptySum();
  limitsAndMixedSum();
  mixedConvolutionLogTails();
}
